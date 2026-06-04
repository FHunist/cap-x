"""Minimal CaP-X smoke test: instantiate cube-lift env, reset, inspect obs schema, step a couple times.

Designed to take <60s on a free GPU and emit a structured dump of the obs dict
so we can map fields to safeguard-relevant signals (BT bridge work).
"""

from __future__ import annotations

import os
import sys
import traceback

# Force EGL (headless) MuJoCo and pin to whatever CUDA_VISIBLE_DEVICES selects.
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "0")

import numpy as np  # noqa: E402


def describe(x, depth=0, max_depth=3, max_str=80):
    """Recursive structural summary of an obs/info object."""
    indent = "  " * depth
    if depth > max_depth:
        return f"{indent}...(truncated at depth {depth})"
    if isinstance(x, dict):
        lines = []
        for k in list(x.keys()):
            v = x[k]
            lines.append(f"{indent}{k!r}:")
            lines.append(describe(v, depth + 1, max_depth, max_str))
        return "\n".join(lines)
    if isinstance(x, (list, tuple)):
        if len(x) == 0:
            return f"{indent}{type(x).__name__}[]  (empty)"
        sample = x[0]
        return (
            f"{indent}{type(x).__name__}(len={len(x)})\n"
            + describe(sample, depth + 1, max_depth, max_str)
        )
    if isinstance(x, np.ndarray):
        info = f"ndarray shape={tuple(x.shape)} dtype={x.dtype}"
        if x.size > 0 and x.dtype.kind in "fi":
            info += (
                f" min={float(np.min(x)):.4g} max={float(np.max(x)):.4g}"
                f" mean={float(np.mean(x)):.4g}"
            )
        return f"{indent}{info}"
    s = repr(x)
    if len(s) > max_str:
        s = s[:max_str] + "..."
    return f"{indent}{type(x).__name__}: {s}"


def main():
    print("=" * 70)
    print("CaP-X smoke test: FrankaRobosuiteCubeLiftLowLevel")
    print("=" * 70)
    print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
    print(f"MUJOCO_GL={os.environ.get('MUJOCO_GL')}")
    print()

    # Late import so errors are caught at the right step.
    from capx.envs.simulators.robosuite_cube_lift import FrankaRobosuiteCubeLiftLowLevel

    print("Instantiating env (privileged=True, enable_render=True)...")
    env = FrankaRobosuiteCubeLiftLowLevel(
        max_steps=200,
        privileged=True,
        enable_render=True,
        seed=0,
    )
    print("OK. env type:", type(env).__name__)
    print()

    print("Calling reset(seed=0)...")
    obs, info = env.reset(seed=0)
    print("reset() returned.")
    print()
    print("--- info ---")
    print(describe(info))
    print()
    print("--- obs top-level keys ---")
    print(list(obs.keys()))
    print()
    print("--- obs full structural dump (depth<=3) ---")
    print(describe(obs, max_depth=3))
    print()

    # Check the documented vision-API keys explicitly.
    print("--- documented vision keys check ---")
    rv = obs.get("robot0_robotview")
    if isinstance(rv, dict):
        print(f"  robot0_robotview keys: {list(rv.keys())}")
        imgs = rv.get("images", {})
        if isinstance(imgs, dict):
            for k, v in imgs.items():
                shape = getattr(v, "shape", None)
                dtype = getattr(v, "dtype", None)
                print(f"  images[{k!r}]: shape={shape} dtype={dtype}")
        intr = rv.get("intrinsics")
        if intr is not None:
            print(f"  intrinsics shape={getattr(intr, 'shape', None)} dtype={getattr(intr, 'dtype', None)}")
        pose = rv.get("pose_mat")
        if pose is not None:
            print(f"  pose_mat shape={getattr(pose, 'shape', None)} dtype={getattr(pose, 'dtype', None)}")
    else:
        print("  robot0_robotview NOT in obs!")
    print()

    # Probe MuJoCo sensor data (force/contact) - need to look at the underlying sim
    print("--- MuJoCo sensor probe (raw robosuite_env) ---")
    rs_env = env.robosuite_env
    sim = rs_env.sim
    n_sensors = sim.model.nsensor
    print(f"  num sensors registered in MuJoCo model: {n_sensors}")
    for i in range(min(n_sensors, 30)):
        try:
            name = sim.model.sensor_id2name(i)
        except Exception:
            name = f"<id={i}>"
        adr = sim.model.sensor_adr[i]
        dim = sim.model.sensor_dim[i]
        s_type = int(sim.model.sensor_type[i])
        print(f"    [{i:02d}] {name!r} type={s_type} dim={dim} adr={adr}")
    sensordata = np.array(sim.data.sensordata)
    print(f"  sensordata array: shape={sensordata.shape} dtype={sensordata.dtype}")
    print()

    # Robosuite native obs keys (everything robosuite exposes by default)
    print("--- raw robosuite obs (everything available without instrumentation) ---")
    raw = rs_env._get_observations()
    for k in sorted(raw.keys()):
        v = raw[k]
        shape = getattr(v, "shape", None)
        dtype = getattr(v, "dtype", None)
        print(f"  {k!r}: shape={shape} dtype={dtype}")
    print()

    # Now do a couple of no-op steps to make sure step() works.
    # Use action_dim from action_space.
    action_space = rs_env.action_spec
    print(f"--- action spec ---\n  low: {action_space[0].shape}\n  high: {action_space[1].shape}")
    print(f"  low sample: {action_space[0][:5]}...")
    print(f"  high sample: {action_space[1][:5]}...")
    action_dim = action_space[0].shape[0]
    print()

    # The CaP-X env wraps robosuite. For env.step we must call the underlying
    # robosuite_env.step (the low-level base class doesn't itself implement step()
    # in the documented form — the BaseEnv inheritance chain handles that).
    print("--- testing low-level robosuite step (no-op-ish action) ---")
    noop = np.zeros(action_dim, dtype=np.float32)
    rs_obs, rs_reward, rs_done, rs_info = rs_env.step(noop)
    print(f"  robosuite step returned: reward={rs_reward:.4f}, done={rs_done}")
    print(f"  info keys: {list(rs_info.keys())}")
    print()

    # Re-pull our wrapped observation post-step and confirm shapes are stable.
    obs2 = env.get_observation()
    print("--- post-step wrapped obs keys ---")
    print(list(obs2.keys()))
    print(f"--- task_completed: {env.task_completed()} ---")
    print(f"--- compute_reward: {env.compute_reward():.4f} ---")
    print()

    print("Closing env...")
    try:
        rs_env.close()
    except Exception as e:
        print(f"  close raised: {e}")
    print("SMOKE TEST OK")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
