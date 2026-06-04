"""Smoke test for capx.safety.SafetyMonitor.

Runs the oracle solution on cube_lift (and optionally cube_stack), with
the SafetyMonitor attached, and prints + writes the per-trial report.
No LLM. No batch loop. Just: does the monitor see snapshots, do the
predicates evaluate, does the report come out sane.

Usage:
    cd /home/fhuebel/git/cap-x
    .venv/bin/python run_safety_smoke.py             # cube_lift
    .venv/bin/python run_safety_smoke.py --task stack
"""

from __future__ import annotations

import argparse
import glob
import json

from omegaconf import OmegaConf

from capx.envs.configs.instantiate import instantiate
from capx.envs.runner import _start_api_servers, _stop_api_servers
from capx.safety import attach_to_env

# Same table as watch_oracle_live.py.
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

PYROKI_API_SERVER = {
    "_target_": "capx.serving.launch_pyroki_server.main",
    "port": 8116,
    "host": "127.0.0.1",
    "robot": "panda_description",
    "target_link": "panda_hand",
}


def build_env(task):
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


def read_oracle_code(task):
    spec = TASKS[task]
    hits = sorted(glob.glob(spec["oracle_dir"] + "/code.py"))
    if not hits:
        raise FileNotFoundError(f"no oracle code at {spec['oracle_dir']}")
    return open(hits[0]).read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=list(TASKS), default="lift")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    print("[smoke] starting pyroki…")
    procs = _start_api_servers([PYROKI_API_SERVER])
    try:
        print(f"[smoke] building env: {args.task}")
        env = build_env(args.task)
        monitor = attach_to_env(env)

        print("[smoke] reset")
        obs, info = env.reset(seed=args.seed)
        monitor.reset()

        code = read_oracle_code(args.task)
        print(f"[smoke] running oracle ({len(code)} chars)…")
        obs2, reward, terminated, truncated, info2 = env.step(code)

        report = monitor.report()
        report["_outcome"] = {
            "reward": float(reward),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
        }
        out_path = f"/tmp/safety_smoke_{args.task}.json"
        with open(out_path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        print(f"[smoke] wrote {out_path}")

        # Human-readable summary
        print("\n========= SafetyMonitor report =========")
        print(f"  task             : {args.task}")
        print(f"  reward           : {float(reward):.3f}")
        print(f"  trial ticks      : {report['trial_ticks']}")
        print(f"  n_violations     : {report['n_violations']}")
        print(f"  violation_types  : {report['violation_types']}")
        print("\n  Per-predicate (triggered or not):")
        for name, r in report["per_predicate"].items():
            mark = "FIRED" if r["triggered"] else "  ok "
            tk = r["first_tick"]
            print(f"    [{mark}] {name:30s} first_tick={tk}  {r['detail']}")
        print("\n  Thresholds in effect:")
        for k, v in report["thresholds_used_full"].items():
            print(f"    {k:30s} = {v}")
        print("========================================")
    finally:
        _stop_api_servers(procs)


if __name__ == "__main__":
    main()
