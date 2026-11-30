"""Named training recipes ("flavors") for the Open Duck Mini v2 policies.

Each flavor picks an env, a scene and a randomization level. ``train.py
--flavor <name>`` and ``training/colab_train.ipynb`` both read this table.
No JAX imports here, so the notebook can list flavors before installing JAX.
"""

FLAVORS = {
    # Recommended. Follow-mode commands, head moves, leg backlash, strong randomization.
    "follow_flat_backlash": dict(env="follow", task="flat_terrain_backlash", randomization="strong"),
    # Same, on rough ground (heightfield). Slower to learn, sturdier on carpet and tiles.
    "follow_rough_backlash": dict(env="follow", task="rough_terrain_backlash", randomization="strong"),
    # Same as follow_flat_backlash with more sensor noise, latency, pushes and wider randomization
    # (NOISE["extra"], randomize.RANGES_EXTRA). Learns slower; meant to transfer better to the real duck.
    "follow_noisy": dict(env="follow", task="flat_terrain_backlash", randomization="extra", noise="extra"),
    "follow_rough_noisy": dict(env="follow", task="rough_terrain_backlash", randomization="extra", noise="extra"),
    # Follow mode without backlash joints (closest to how the stock policy was trained).
    "follow_flat": dict(env="follow", task="flat_terrain", randomization="strong"),
    # Upstream Joystick task, retrained as-is: a baseline to compare the follow flavors against.
    "stock_flat": dict(env="joystick", task="flat_terrain", randomization="stock"),
    "stock_flat_backlash": dict(env="joystick", task="flat_terrain_backlash", randomization="stock"),
    "stock_rough_backlash": dict(env="joystick", task="rough_terrain_backlash", randomization="stock"),
    # Upstream standing/balance task. Its observation has 85 values, not 101,
    # so scripts/walk.py cannot run it yet. Experimental.
    "standing_flat": dict(env="standing", task="flat_terrain", randomization="stock"),
}

# Observation noise, latency and push presets, applied to the env config (train.py --noise).
# "stock" keeps Open_Duck_Playground's values: uniform noise on gyro 0.1, accelerometer 0.05,
# gravity 0.1, joint angles 0.03-0.08 rad, joint speeds 2.5 rad/s; 0-2 steps of action and IMU delay.
NOISE = {
    "stock": {},
    "extra": dict(
        level=1.5,  # every sensor noise scale x1.5
        action_max_delay=4,  # 0-3 control steps (20 ms each) between policy and servos
        imu_max_delay=4,  # 0-3 steps of IMU lag
        push_interval=[3.0, 8.0],  # s between pushes (stock 5-10)
        push_magnitude=[0.1, 2.0],  # m/s (stock 0.1-1.0, follow flavors 0.1-1.5)
    ),
}

DEPLOYABLE = [name for name, f in FLAVORS.items() if f["env"] != "standing"]
