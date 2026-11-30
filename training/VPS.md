# Training on a VPS with Docker

This runs the walking-policy training on a rented Linux server with no GPU, and lets you watch it from your browser:

| Service | What | Port |
|---|---|---|
| `train` | `train_cpu.sh` on every core. It resumes by itself after a crash, a `docker compose restart` or a server reboot | |
| `dashboard` | progress, speed and time left, the reward curve, a MuJoCo test of every checkpoint against the stock policy, and a follow-mode video of each | 8090 |
| `tensorboard` | every training metric | 6006 |
| `sim` (optional) | the interactive 3D simulator running the newest checkpoint: push the duck, drive it with a gamepad, watch it follow | 8080, 8081 |

## Server

- **CPU:** as many cores as you can get. Training speed grows roughly with physical cores. On 4 vCPUs it runs at about 1,000 steps/s, so 150M steps take about 2 days. On 16 to 32 dedicated cores, expect several times faster (estimated, not measured). Dedicated or "CPU-optimized" plans are worth it, because shared vCPUs are often throttled under constant load.
- **RAM:** 16 GB is enough at any core count. Training uses about 3.5 GB on 4 cores (512 envs), 4 GB at 4,096 envs on 4 JAX devices, and 6 GB at 4,096 envs split over 64 devices (what `train_cpu.sh` picks on a 64-core server). The dashboard, TensorBoard and the simulator need about 2 to 3 GB more. Use 8 GB only for small servers.
- **Disk:** 25 GB (the image takes about 10 GB once unpacked; checkpoints are 1 MB each).
- Ubuntu 24.04 or Debian 12, x86_64.

## Setup (once)

```bash
# Docker
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker $USER && newgrp docker

# The repo and settings
git clone https://github.com/aizatrosli/odm-maixcam2 && cd odm-maixcam2
cp docker/.env.example .env
sed -i "s/^UID=.*/UID=$(id -u)/; s/^GID=.*/GID=$(id -g)/; s/^# JAX=jax==0.8.0/JAX=jax==0.8.0/" .env
mkdir -p work
docker compose build          # 10 to 20 minutes
```

Edit the `TRAIN_*` lines in `.env` if you want a different flavor, length, run name or camera weight. `TRAIN_FLAVOR=follow_noisy` trains with more sensor noise, latency, pushes and wider randomization ([what changes](README.md#more-noise-follow_noisy)); give it about 1.5 times the steps. The defaults are `follow_flat_backlash`, 150M steps, the camera's 60 to 200 g on the head, saved under `work/runs/follow_cpu`.

## Start

```bash
docker compose --profile train up -d train dashboard tensorboard
docker compose logs -f train        # Ctrl-C stops following the log, not the training
```

The first checkpoint appears after 5 to 10 minutes, because compiling comes first. The dashboard then evaluates and films each checkpoint at low priority. Each one takes a minute or two of one core.

Training keeps going when you log out. To stop it, run `docker compose stop train`. To continue, run `docker compose --profile train up -d train`. A finished run stays idle. Start a new one with a new `TRAIN_RUN` name.

## Watch it from your computer

The ports listen only on the server's localhost, so nothing is exposed to the internet. Pick one of these:

**SSH tunnel (nothing to install).** Run this on your computer and leave it open:

```bash
ssh -N -L 8090:localhost:8090 -L 6006:localhost:6006 -L 8080:localhost:8080 -L 8081:localhost:8081 you@your-vps
```

Then open http://localhost:8090. The dashboard's TensorBoard and 3D simulator links go through the same tunnel.

**Tailscale (works from a phone too).** Install [Tailscale](https://tailscale.com) on the server and on your devices. Put `BIND=<the server's tailscale ip -4>` in `.env` and run `docker compose --profile train up -d` again. Then open `http://<that ip>:8090` from any of your devices.

Don't set `BIND=0.0.0.0` on a VPS. The dashboard and simulator have no password, and the dashboard lets anyone download your checkpoints.

## The 3D simulator on the newest checkpoint

The dashboard keeps a copy of each run's newest checkpoint as `work/runs/<run>/latest.onnx`. Put this line in `.env`:

```
SIM_POLICY=/work/runs/follow_cpu/latest.onnx
```

Then run `docker compose up -d sim`. Open http://localhost:8080 for the 3D view and http://localhost:8081 for the gamepad page. The simulator loads the policy when it starts, so run `docker compose restart sim` to pick up a newer checkpoint. It needs a core of its own, so it slows training down a little while it runs.

## Get the result

The dashboard has an `onnx` and a `json` link next to every checkpoint. You can also copy files with scp:

```bash
scp you@your-vps:odm-maixcam2/work/runs/follow_cpu/latest.{onnx,json} .
```

Choose the checkpoint with fewer falls and lower turn error than the stock row in the dashboard table. Then follow [Deploy](README.md#deploy): use it on the duck's CPU as it is, or convert it for the NPU with `tools/convert/convert_policy.sh`.

## If something is wrong

- **`train` keeps restarting:** run `docker compose logs train`. When the log shows `Killed`, or the container exits with code 137, it ran out of memory. Use fewer envs: put `TRAIN_ARGS=--num_envs 512` in `.env`.
- **Training is slower than expected:** run `docker stats`. The `train` container should use about 100% per core. If it uses less, your plan's vCPUs are probably shared.
- **The dashboard shows an error for a checkpoint:** run `docker compose logs dashboard`. A failed evaluation isn't retried. Delete its `.eval.json` to try again.
