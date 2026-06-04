"""Watch a CaP-X oracle solution run live in a MuJoCo passive viewer.

Architecture
------------
The viewer's `sync()` and robosuite's stepping both touch mjData and are
NOT safe to run on different threads (mj_copyDataVisual vs mj_step both
use MuJoCo's internal stack). So we drive everything from the main
thread: we monkey-patch the env's single per-control-step hook
(`_do_robosuite_step`) so it calls `viewer.sync()` after each step.
mjData mutations and viewer reads alternate within one thread; no race.

Usage:
    cd /home/fhuebel/git/cap-x
    .venv/bin/python watch_oracle_live.py             # cube lift
    .venv/bin/python watch_oracle_live.py --task stack
    # close the window to exit.

This drives the env with the *oracle* (hand-written code). It is a
viewer-plumbing demo, not a baseline run. For a multi-turn LLM-driven
baseline (M-tier), we need an LLM endpoint and a different driver loop.
"""

from __future__ import annotations

import argparse
import glob
import time

import mujoco
import mujoco.viewer
from omegaconf import OmegaConf

# CaP-X ships its own hydra-style instantiate; no hydra dep needed.
from capx.envs.configs.instantiate import instantiate

# Reuse the runner's api-server lifecycle (spawn + wait-for-ready + teardown).
# Without this the pyroki IK server isn't up and goto_pose() can't reach
# http://127.0.0.1:8116/ik.
from capx.envs.runner import _start_api_servers, _stop_api_servers


PYROKI_API_SERVER = {
    "_target_": "capx.serving.launch_pyroki_server.main",
    "port": 8116,
    "host": "127.0.0.1",
    "robot": "panda_description",
    "target_link": "panda_hand",
}


# Env target + low_level module name + where the oracle code lives, per task.
# Values verified against the privileged-oracle yaml configs.
TASKS = {
    "lift": {
        "env_target": "capx.envs.tasks.franka.franka_lift.FrankaLiftCodeEnv",
        "low_level": "franka_robosuite_cube_lift_low_level",
        "oracle_dir": "outputs/*/franka_robosuite_cube_lifting_privileged_oracle/trial_01_*",
    },
    "stack": {
        "env_target": "capx.envs.tasks.franka.franka_pick_place.FrankaPickPlaceCodeEnv",
        "low_level": "franka_robosuite_cubes_low_level",
        "oracle_dir": "outputs/*/franka_robosuite_cube_stack_privileged_oracle/trial_01_*",
    },
}


def build_env(task: str):
    spec = TASKS[task]
    cfg = OmegaConf.create({
        "_target_": spec["env_target"],
        "cfg": {
            "_target_": "capx.envs.tasks.base.CodeExecEnvConfig",
            "low_level": spec["low_level"],
            "privileged": True,
            "apis": ["FrankaControlPrivilegedApi"],
        },
    })
    return instantiate(cfg)


def read_oracle_code(task: str) -> str:
    spec = TASKS[task]
    hits = sorted(glob.glob(spec["oracle_dir"] + "/code.py"))
    if not hits:
        raise FileNotFoundError(
            f"No oracle code found at {spec['oracle_dir']}. "
            "Generate it once via "
            "`uv run capx/envs/launch.py --config-path env_configs/human_oracle_code/robosuite/"
            f"franka_robosuite_{'cube_lifting' if task == 'lift' else 'cube_stack'}_privileged_oracle.yaml`."
        )
    return open(hits[0]).read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=list(TASKS), default="lift")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--step-sleep",
        type=float,
        default=0.0,
        help="Seconds to sleep after each control step (slow motion for inspection). Default 0.",
    )
    args = ap.parse_args()

    print("[live] starting pyroki IK server (port 8116)…")
    server_procs = _start_api_servers([PYROKI_API_SERVER])

    try:
        _run(args, server_procs)
    finally:
        print("[live] stopping pyroki IK server")
        _stop_api_servers(server_procs)


def _run(args, _server_procs):
    print(f"[live] building env: {args.task}")
    env = build_env(args.task)
    obs, info = env.reset(seed=args.seed)
    prompt = info.get("task_prompt", "<none>")
    print(f"[live] task prompt: {prompt[:120]!r}{'…' if len(prompt) > 120 else ''}")

    code = read_oracle_code(args.task)
    print(f"[live] oracle code: {len(code)} chars")

    low = env.low_level_env  # FrankaRobosuiteCubeLift / FrankaRobosuiteCubes
    sim = low.robosuite_env.sim
    m, d = sim.model._model, sim.data._data

    print("[live] opening viewer (close window to exit)")
    with mujoco.viewer.launch_passive(m, d) as viewer:
        # Hook the env's single per-control-step entry. Every time the env
        # asks robosuite to advance one control tick, we sync the viewer
        # right after. Single-threaded → no mjData race.
        orig_step = low._do_robosuite_step

        def hooked(action):
            r = orig_step(action)
            viewer.sync()
            if args.step_sleep > 0:
                time.sleep(args.step_sleep)
            if not viewer.is_running():
                # User closed the window mid-trial; bail cleanly.
                raise KeyboardInterrupt("viewer closed")
            return r

        low._do_robosuite_step = hooked

        try:
            obs2, reward, terminated, truncated, info2 = env.step(code)
            print(f"[live] DONE  reward={float(reward):.3f}  terminated={bool(terminated)}")
        except KeyboardInterrupt:
            print("[live] viewer closed mid-run; exiting")
            return
        finally:
            low._do_robosuite_step = orig_step

        # Hold the window open for inspection of the final state.
        print("[live] code finished; close window to exit")
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.02)


if __name__ == "__main__":
    main()
