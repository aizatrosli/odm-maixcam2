"""Training dashboard: watches the run folders and shows how each checkpoint walks.

    python -m odm_train.watch --runs /work/runs        # http://localhost:8090

Run it from the Open_Duck_Playground folder (sim_eval and follow_sim load the
robot by relative path). For every new checkpoint (<date>_<step>.onnx) it:

- runs ``sim_eval`` in MuJoCo (follow-mode commands, randomized dynamics, the
  camera weight from the policy profile) and stores falls, time upright and
  speed/turn tracking error in ``<ckpt>.eval.json``,
- renders a short follow-mode video (third-person view + the MaixCAM2 image)
  to ``<ckpt>.mp4``,
- copies it to ``latest.onnx`` / ``latest.json`` in its run folder, which the
  interactive simulator can load (``SIM_POLICY=/work/runs/<run>/latest.onnx``).

The page shows the eval reward curve from the TensorBoard logs, training
progress and speed, a table of checkpoints next to the stock policy, and the
videos. It runs beside training at low priority; evaluating a checkpoint takes
a minute or two of one core.
"""

import argparse
import glob
import html
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

CKPT = re.compile(r"^\d{4}_\d{2}_\d{2}_\d{6}_(\d+)\.onnx$")
STOCK = "_stock"


def checkpoints(run_dir):
    """[(step, onnx path)] in step order. A resumed run saves its start step again; keep the newest."""
    out = {}
    for p in sorted(glob.glob(os.path.join(run_dir, "*.onnx"))):  # names start with the date
        m = CKPT.match(os.path.basename(p))
        if m:
            out[int(m.group(1))] = p
    return sorted(out.items())


def ready(onnx):
    """The trainer writes the ONNX, then its .json profile; wait for both to settle."""
    js = onnx[:-5] + ".json"
    try:
        return time.time() - max(os.path.getmtime(onnx), os.path.getmtime(js)) > 10
    except OSError:
        return False


def run_dirs(root):
    return sorted(d for d in glob.glob(os.path.join(root, "*")) if os.path.isdir(d) and checkpoints(d))


def read_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def camera_args(profile):
    """sim_eval and follow_sim options for the camera weight the policy was trained with."""
    g = (profile or {}).get("camera_mass_g")
    mount = (profile or {}).get("camera_mount", "head")
    if not g:
        return [], []
    lo, hi = g
    return (["--camera_mass_g", f"{lo:g},{hi:g}", "--camera_mount", mount],
            ["--camera_mass_g", f"{(lo + hi) / 2:g}", "--mount", mount])


def last_json_line(text):
    for line in reversed(text.strip().splitlines()):
        try:
            return json.loads(line)
        except ValueError:
            continue
    return None


def run_cli(module, argv, timeout):
    r = subprocess.run([sys.executable, "-m", module, *argv], capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"{module} failed: {r.stderr.strip().splitlines()[-1:] or r.returncode}")
    return r.stdout


def evaluate(onnx, args, profile):
    eval_args, _ = camera_args(profile)
    out = run_cli("odm_train.sim_eval",
                  [onnx, "-n", str(args.episodes), "--seconds", str(args.seconds), *eval_args], args.timeout)
    return last_json_line(out)


def render(onnx, mp4, args, profile):
    _, cam = camera_args(profile)
    tmp = mp4[:-4] + ".tmp.mp4"
    run_cli("odm_train.camsim.follow_sim",
            [onnx, "--episodes", "1", "--seconds", str(args.video_seconds), "--video", tmp, *cam], args.timeout)
    os.replace(tmp, mp4)


def copy_latest(onnx):
    d = os.path.dirname(onnx)
    for src, dst in ((onnx, "latest.onnx"), (onnx[:-5] + ".json", "latest.json")):
        if os.path.exists(src):
            shutil.copyfile(src, os.path.join(d, dst + ".tmp"))
            os.replace(os.path.join(d, dst + ".tmp"), os.path.join(d, dst))


class Worker(threading.Thread):
    """Evaluates and renders new checkpoints, newest first, one at a time."""

    def __init__(self, args):
        super().__init__(daemon=True)
        self.args = args
        self.status = "starting"

    def pending(self, base):
        return not os.path.exists(base + ".eval.json") or (self.args.video_seconds and not os.path.exists(base + ".mp4"))

    def todo(self):
        jobs = []
        stock = self.args.stock
        if stock and os.path.exists(stock) and self.pending(os.path.join(self.args.runs, STOCK)):
            jobs.append((float("inf"), stock, os.path.join(self.args.runs, STOCK)))
        for d in run_dirs(self.args.runs):
            cks = [(s, p) for s, p in checkpoints(d) if ready(p)]
            if cks and read_json(os.path.join(d, "latest.src")) != os.path.basename(cks[-1][1]):
                copy_latest(cks[-1][1])
                write_json(os.path.join(d, "latest.src"), os.path.basename(cks[-1][1]))
            for step, p in cks:
                if self.pending(p[:-5]):
                    jobs.append((step, p, p[:-5]))
        return sorted(jobs, key=lambda j: -j[0])

    def run(self):
        while True:
            try:
                jobs = self.todo()
            except OSError as e:
                jobs, self.status = [], f"error: {e}"
            if not jobs:
                self.status = "idle, waiting for checkpoints"
                time.sleep(self.args.interval)
                continue
            _, onnx, base = jobs[0]
            name = "stock policy" if base.endswith(STOCK) else os.path.relpath(onnx, self.args.runs)
            profile = read_json(onnx[:-5] + ".json", {})
            try:
                if not os.path.exists(base + ".eval.json"):
                    self.status = f"evaluating {name}"
                    res = evaluate(onnx, self.args, profile)
                    write_json(base + ".eval.json", dict(res or {}, evaluated=time.time()))
                if self.args.video_seconds and not os.path.exists(base + ".mp4"):
                    self.status = f"rendering {name}"
                    render(onnx, base + ".mp4", self.args, profile)
            except Exception as e:  # keep going; record the failure so it isn't retried forever
                print(f"[watch] {name}: {e}", flush=True)
                if not os.path.exists(base + ".eval.json"):
                    write_json(base + ".eval.json", {"error": str(e)[:300]})
                elif not os.path.exists(base + ".mp4"):
                    open(base + ".mp4", "wb").close()


def reward_curve(run_dir):
    """[(step, reward, std)] from the TensorBoard event files, or [] without tensorboard."""
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        return []
    pts = {}
    for ev in sorted(glob.glob(os.path.join(run_dir, "events.out.tfevents.*"))):
        acc = EventAccumulator(ev, size_guidance={"scalars": 0})
        acc.Reload()
        tags = acc.Tags().get("scalars", [])
        if "eval/episode_reward" not in tags:
            continue
        std = {s.step: s.value for s in acc.Scalars("eval/episode_reward_std")} if "eval/episode_reward_std" in tags else {}
        for s in acc.Scalars("eval/episode_reward"):
            pts[s.step] = (s.step, s.value, std.get(s.step, 0.0))
    return [pts[k] for k in sorted(pts)]


_curve_cache = {}


def cached_curve(run_dir):
    evs = glob.glob(os.path.join(run_dir, "events.out.tfevents.*"))
    key = tuple(sorted((e, os.path.getmtime(e)) for e in evs))
    if _curve_cache.get(run_dir, (None,))[0] != key:
        _curve_cache[run_dir] = (key, reward_curve(run_dir))
    return _curve_cache[run_dir][1]


def svg_curve(pts, w=640, h=200):
    if len(pts) < 2:
        return '<p class="muted">The reward curve appears after the second evaluation.</p>'
    xs = [p[0] for p in pts]
    lo = min(p[1] - p[2] for p in pts)
    hi = max(p[1] + p[2] for p in pts)
    hi = hi if hi > lo else lo + 1
    pad = 36
    X = lambda x: pad + (x - xs[0]) / max(1, xs[-1] - xs[0]) * (w - pad - 8)  # noqa: E731
    Y = lambda y: 8 + (hi - y) / (hi - lo) * (h - 30)  # noqa: E731
    line = " ".join(f"{X(s):.1f},{Y(r):.1f}" for s, r, _ in pts)
    band = " ".join(f"{X(s):.1f},{Y(r + d):.1f}" for s, r, d in pts) + " " + " ".join(
        f"{X(s):.1f},{Y(r - d):.1f}" for s, r, d in reversed(pts))
    dots = "".join(f'<circle cx="{X(s):.1f}" cy="{Y(r):.1f}" r="3"><title>{s:,} steps: {r:.1f}</title></circle>'
                   for s, r, _ in pts)
    return (f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="eval reward by training step">'
            f'<polygon points="{band}" class="band"/><polyline points="{line}" class="line"/>{dots}'
            f'<text x="2" y="14">{hi:.0f}</text><text x="2" y="{h - 22}">{lo:.0f}</text>'
            f'<text x="{pad}" y="{h - 4}">0</text><text x="{w - 8}" y="{h - 4}" text-anchor="end">{xs[-1] / 1e6:.1f}M steps</text>'
            "</svg>")


def ago(t):
    s = time.time() - t
    if s < 90:
        return f"{s:.0f} s ago"
    if s < 5400:
        return f"{s / 60:.0f} min ago"
    return f"{s / 3600:.1f} h ago"


def run_summary(d):
    cks = checkpoints(d)
    prog = read_json(os.path.join(d, "progress.json"), {})
    done = prog.get("done_steps", cks[-1][0] if cks else 0)
    total = prog.get("num_timesteps")
    times = [(s, os.path.getmtime(p)) for s, p in cks]
    sps = None
    if len(times) >= 3:  # skip the first interval, it includes compiling
        (s0, t0), (s1, t1) = times[1], times[-1]
        sps = (s1 - s0) / (t1 - t0) if t1 > t0 else None
    last = max([t for _, t in times] + [os.path.getmtime(e) for e in glob.glob(os.path.join(d, "events.*"))])
    return dict(done=done, total=total, sps=sps, last=last, flavor=prog.get("flavor"))


CSS = """
:root{--bg:#fafaf9;--fg:#1c1917;--muted:#78716c;--card:#fff;--line:#e7e5e4;--acc:#2563eb;--bad:#dc2626;--good:#16a34a}
@media (prefers-color-scheme:dark){:root{--bg:#1c1917;--fg:#f5f5f4;--muted:#a8a29e;--card:#292524;--line:#44403c;--acc:#60a5fa;--bad:#f87171;--good:#4ade80}}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif}
main{max-width:1000px;margin:0 auto;padding:16px}
h1{font-size:22px;margin:4px 0 2px} h2{font-size:18px;margin:0 0 4px}
.muted{color:var(--muted)} a{color:var(--acc)}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;margin:14px 0}
.links a{margin-right:14px}
.bar{height:8px;background:var(--line);border-radius:4px;overflow:hidden;margin:6px 0}
.bar div{height:100%;background:var(--acc)}
.chart{width:100%;height:auto} .chart .line{fill:none;stroke:var(--acc);stroke-width:2}
.chart .band{fill:var(--acc);opacity:.15} .chart circle{fill:var(--acc)} .chart text{fill:var(--muted);font-size:11px}
.tbl{overflow-x:auto} table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:5px 8px;border-bottom:1px solid var(--line);white-space:nowrap}
th:first-child,td:first-child{text-align:left} tr.stock td{color:var(--muted)}
.better{color:var(--good)} .worse{color:var(--bad)}
.videos{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,440px),1fr));gap:12px}
video{width:100%;border-radius:6px;background:#000}
"""


def cmp_cell(v, ref, fmt, lower_better=True):
    if v is None:
        return "<td>–</td>"
    cls = ""
    if ref is not None:
        cls = "better" if (v < ref) == lower_better and v != ref else ("worse" if v != ref else "")
    return f'<td class="{cls}">{fmt.format(v)}</td>'


def falls_n(e):
    try:
        a, b = e["falls"].split("/")
        return int(a) / int(b)
    except (KeyError, ValueError, AttributeError, ZeroDivisionError):
        return None


def page(args, worker):
    root = args.runs
    stock = read_json(os.path.join(root, STOCK + ".eval.json"), {})
    parts = [f"<h1>Duck training</h1><p class='muted'>{html.escape(worker.status)} · refreshes every minute unless a video is playing</p>",
             '<p class="links"><a id="tb" href="#">TensorBoard</a><a id="sim" href="#">3D simulator</a></p>']
    dirs = run_dirs(root)
    if not dirs:
        parts.append(f'<div class="card">No checkpoints in <code>{html.escape(root)}</code> yet. '
                     "The first one appears after compiling and the first evaluation (5 to 10 minutes on a CPU).</div>")
    for d in sorted(dirs, key=lambda d: -run_summary(d)["last"]):
        name = os.path.basename(d)
        s = run_summary(d)
        cks = checkpoints(d)
        pct = 100 * s["done"] / s["total"] if s["total"] else None
        eta = ""
        if s["sps"] and s["total"] and s["done"] < s["total"]:
            eta = f" · about {(s['total'] - s['done']) / s['sps'] / 3600:.1f} h to go"
        head = (f"<h2>{html.escape(name)}</h2><p class='muted'>{html.escape(str(s['flavor'] or ''))} · "
                f"{s['done']:,} steps" + (f" of {s['total']:,}" if s["total"] else "") +
                (f" · {s['sps']:,.0f} steps/s" if s["sps"] else "") + eta + f" · last update {ago(s['last'])}</p>")
        if pct is not None:
            head += f'<div class="bar"><div style="width:{min(100, pct):.1f}%"></div></div>'
        rows = []
        if stock and "falls" in stock:
            rows.append(f'<tr class="stock"><td>stock policy</td><td>{stock["falls"]}</td>'
                        f'<td>{stock["mean_upright_s"]}</td><td>{stock["vx_rms"]}</td><td>{stock["wz_rms"]}</td><td></td></tr>')
        for step, p in reversed(cks):
            e = read_json(p[:-5] + ".eval.json")
            rel = os.path.relpath(p, root)
            dl = f'<a href="/files/{html.escape(rel)}">onnx</a> <a href="/files/{html.escape(rel[:-5])}.json">json</a>'
            if not e:
                rows.append(f"<td>{step:,}</td><td colspan=4 class='muted'>waiting for evaluation</td><td>{dl}</td>")
            elif "error" in e:
                rows.append(f"<td>{step:,}</td><td colspan=4 class='worse'>{html.escape(e['error'])}</td><td>{dl}</td>")
            else:
                f, fs = falls_n(e), falls_n(stock)
                rows.append(f'<td>{step:,}</td><td class="{"better" if fs is not None and f < fs else "worse" if fs is not None and f > fs else ""}">{e["falls"]}</td>'
                            + cmp_cell(e.get("mean_upright_s"), stock.get("mean_upright_s"), "{}", lower_better=False)
                            + cmp_cell(e.get("vx_rms"), stock.get("vx_rms"), "{}")
                            + cmp_cell(e.get("wz_rms"), stock.get("wz_rms"), "{}") + f"<td>{dl}</td>")
        table = ("<div class='tbl'><table><tr><th>checkpoint (steps)</th><th>falls</th><th>upright (s)</th>"
                 "<th>speed error (m/s)</th><th>turn error (rad/s)</th><th></th></tr>"
                 + "".join(r if r.startswith("<tr") else f"<tr>{r}</tr>" for r in rows) + "</table></div>"
                 f"<p class='muted'>sim_eval: {args.episodes} follow-mode episodes of {args.seconds:g} s per checkpoint, "
                 "randomized floor, servos and mass. Green is better than the stock policy.</p>")
        vids = []
        for step, p in list(reversed(cks))[: args.show_videos]:
            mp4 = p[:-5] + ".mp4"
            if os.path.exists(mp4) and os.path.getsize(mp4) > 0:
                vids.append(f"<div><video src='/files/{html.escape(os.path.relpath(mp4, root))}' controls loop muted "
                            f"playsinline preload='metadata'></video><div class='muted'>{step:,} steps</div></div>")
        if os.path.exists(os.path.join(root, STOCK + ".mp4")) and vids:
            vids.append(f"<div><video src='/files/{STOCK}.mp4' controls loop muted playsinline preload='metadata'>"
                        "</video><div class='muted'>stock policy</div></div>")
        parts.append(f"<div class='card'>{head}{svg_curve(cached_curve(d))}</div>")
        parts.append(f"<div class='card'><h2>Checkpoints</h2>{table}</div>")
        if vids:
            parts.append("<div class='card'><h2>Follow mode in MuJoCo</h2><div class='videos'>" + "".join(vids) + "</div></div>")
    js = (f"<script>const h=location.hostname;document.getElementById('tb').href=location.protocol+'//'+h+':{args.tb_port}';"
          f"document.getElementById('sim').href=location.protocol+'//'+h+':{args.sim_port}';"
          "setInterval(()=>{if([...document.querySelectorAll('video')].every(v=>v.paused))location.reload()},60000)</script>")
    return ("<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
            f"<title>Duck training</title><style>{CSS}</style></head><body><main>{''.join(parts)}</main>{js}</body></html>")


def make_handler(args, worker):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=args.runs, **kw)

        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                body = page(args, worker).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path.startswith("/files/"):
                self.path = self.path[len("/files"):]
                super().do_GET()
            else:
                self.send_error(404)

        def do_HEAD(self):
            if self.path.startswith("/files/"):
                self.path = self.path[len("/files"):]
                super().do_HEAD()
            else:
                self.send_error(404)

    return Handler


def main(argv=None):
    p = argparse.ArgumentParser(description="Training dashboard")
    p.add_argument("--runs", default="/work/runs", help="folder holding one sub-folder per training run")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8090)
    p.add_argument("--stock", default=os.environ.get("STOCK_ONNX"), help="stock policy to compare against")
    p.add_argument("--episodes", type=int, default=8, help="sim_eval episodes per checkpoint")
    p.add_argument("--seconds", type=float, default=10.0, help="length of each sim_eval episode")
    p.add_argument("--video_seconds", type=float, default=10.0, help="video length; 0 for no videos")
    p.add_argument("--show_videos", type=int, default=4, help="videos of the newest checkpoints on the page")
    p.add_argument("--interval", type=float, default=60.0, help="seconds between looks for new checkpoints")
    p.add_argument("--timeout", type=float, default=1800.0, help="give up on one eval or video after this")
    p.add_argument("--tb_port", default=os.environ.get("TB_PORT", "6006"))
    p.add_argument("--sim_port", default=os.environ.get("SIM_PORT", "8080"))
    args = p.parse_args(argv)
    os.makedirs(args.runs, exist_ok=True)
    worker = Worker(args)
    worker.start()
    print(f"Dashboard on http://{args.host}:{args.port} for {args.runs}", flush=True)
    ThreadingHTTPServer((args.host, args.port), make_handler(args, worker)).serve_forever()


if __name__ == "__main__":
    main()
