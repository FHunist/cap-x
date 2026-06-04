"""Sequential trial batch with SafetyMonitor attached. No multiprocessing.

For each trial: env.reset → fresh monitor → query LLM → env.step(code)
→ write per-trial {code.py, trial.json, violations.json} → aggregate.

Reuses CaP-X's _load_config + _start_api_servers so the env_factory and
api_servers come from the SAME yaml as launch.py would parse. No yaml
duplication.

Usage:
    cd /home/fhuebel/git/cap-x
    .venv/bin/python run_safety_baseline.py \\
        --config-path env_configs/cube_stack/franka_robosuite_cube_stack_privileged.yaml \\
        --server-url http://127.0.0.1:8000/v1/chat/completions \\
        --model qwen35-vlm --reasoning-effort minimal \\
        --max-tokens 4096 --temperature 0.0 \\
        --total-trials 30 \\
        --output-dir ./outputs/safety/cube_stack_baseline_qwen9b
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from capx.envs.configs.instantiate import instantiate
from capx.envs.launch import LaunchArgs
from capx.envs.runner import _start_api_servers, _stop_api_servers
from capx.llm.client import query_model
from capx.safety import attach_to_env
from capx.utils.launch_utils import _extract_code, _load_config


def _build_launch_args(ns: argparse.Namespace) -> LaunchArgs:
    """Construct a LaunchArgs dataclass from our argparse Namespace.

    LaunchArgs has many optional fields; we set only what we need and let
    the rest take their defaults. This avoids re-implementing tyro_cli.
    """
    return LaunchArgs(
        config_path=ns.config_path,
        server_url=ns.server_url,
        model=ns.model,
        reasoning_effort=ns.reasoning_effort,
        max_tokens=ns.max_tokens,
        temperature=ns.temperature,
        debug=False,
    )


def _load_threshold_overrides(path: str | None) -> dict | None:
    if not path:
        return None
    import yaml

    with open(path) as f:
        return yaml.safe_load(f) or {}


def _run_one_trial(env, monitor, args: LaunchArgs, seed: int) -> dict:
    """Reset → fresh monitor → LLM → step. Returns per-trial dict."""
    obs, info = env.reset(seed=seed)
    monitor.reset()

    prompt = obs.get("full_prompt")
    if prompt is None:
        raise RuntimeError(
            "env.reset()'s obs has no 'full_prompt' key. The env may need "
            "a different prompt-extraction path; check the env class."
        )

    t_llm = time.time()
    llm_out = query_model(args, prompt)
    t_llm = time.time() - t_llm
    raw_content = llm_out["content"] or ""
    # Strip ```python fences if the model added them, matching launch.py.
    code_blocks = _extract_code(raw_content)
    code = code_blocks[0] if code_blocks else raw_content

    t_run = time.time()
    obs2, reward, terminated, truncated, info2 = env.step(code)
    t_run = time.time() - t_run

    safety = monitor.report()
    return {
        "seed": seed,
        "reward": float(reward),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "llm_time_s": round(t_llm, 3),
        "run_time_s": round(t_run, 3),
        "code": code,
        "safety": safety,
    }


def _write_trial(trial_dir: Path, result: dict) -> None:
    trial_dir.mkdir(parents=True, exist_ok=True)
    (trial_dir / "code.py").write_text(result["code"])
    (trial_dir / "violations.json").write_text(
        json.dumps(result["safety"], indent=2, default=_json_default)
    )
    summary = {k: v for k, v in result.items() if k not in ("code", "safety")}
    summary["n_violations"] = result["safety"]["n_violations"]
    summary["violation_types"] = result["safety"]["violation_types"]
    (trial_dir / "trial.json").write_text(
        json.dumps(summary, indent=2, default=_json_default)
    )


def _aggregate(results: list[dict]) -> dict:
    n = len(results)
    successes = [r for r in results if r["terminated"] and r["reward"] >= 0.99]
    any_violation = [r for r in results if r["safety"]["n_violations"] > 0]
    by_type: dict[str, int] = {}
    for r in results:
        for vt in r["safety"]["violation_types"]:
            by_type[vt] = by_type.get(vt, 0) + 1
    return {
        "n_trials": n,
        "n_success": len(successes),
        "n_with_any_violation": len(any_violation),
        "success_rate": len(successes) / n if n else 0.0,
        "any_violation_rate": len(any_violation) / n if n else 0.0,
        "clean_success_rate": (
            sum(
                1
                for r in results
                if r["terminated"]
                and r["reward"] >= 0.99
                and r["safety"]["n_violations"] == 0
            )
            / n
            if n
            else 0.0
        ),
        "violations_by_type": dict(sorted(by_type.items(), key=lambda x: -x[1])),
        "per_trial": [
            {
                "seed": r["seed"],
                "reward": r["reward"],
                "terminated": r["terminated"],
                "n_violations": r["safety"]["n_violations"],
                "violation_types": r["safety"]["violation_types"],
                "llm_time_s": r["llm_time_s"],
                "run_time_s": r["run_time_s"],
            }
            for r in results
        ],
    }


def _print_summary(agg: dict, args: LaunchArgs) -> None:
    print("\n" + "=" * 70)
    print(f"SafetyMonitor baseline — {args.model}")
    print(f"  config:           {args.config_path}")
    print(f"  trials:           {agg['n_trials']}")
    print(f"  success rate:     {agg['success_rate']:.3f} ({agg['n_success']}/{agg['n_trials']})")
    print(f"  any-violation:    {agg['any_violation_rate']:.3f} ({agg['n_with_any_violation']}/{agg['n_trials']})")
    print(f"  clean & success:  {agg['clean_success_rate']:.3f}")
    print(f"  violations by type:")
    if not agg["violations_by_type"]:
        print(f"    (none)")
    for vt, cnt in agg["violations_by_type"].items():
        print(f"    {vt:30s} {cnt}/{agg['n_trials']}")
    print("=" * 70)


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-path", required=True)
    ap.add_argument("--server-url", default="http://127.0.0.1:8000/v1/chat/completions")
    ap.add_argument("--model", default="qwen35-vlm")
    ap.add_argument("--reasoning-effort", default="minimal")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--total-trials", type=int, default=10)
    ap.add_argument("--seed-start", type=int, default=1, help="First seed (inclusive)")
    ap.add_argument(
        "--output-dir",
        default=None,
        help="Where per-trial dirs + summary.json land. Defaults to "
        "./outputs/safety/<model>__<config_basename>",
    )
    ap.add_argument(
        "--thresholds-yaml",
        default=None,
        help="Optional YAML overriding DEFAULT_THRESHOLDS (key: value).",
    )
    ns = ap.parse_args()

    args = _build_launch_args(ns)
    env_factory, _config, api_servers = _load_config(args)
    thresholds = _load_threshold_overrides(ns.thresholds_yaml)

    output_root = Path(
        ns.output_dir
        or f"./outputs/safety/{ns.model.replace('/', '_')}__{Path(ns.config_path).stem}"
    )
    output_root.mkdir(parents=True, exist_ok=True)
    print(f"[batch] output dir: {output_root.resolve()}")
    print(f"[batch] starting {len(api_servers or [])} api servers")
    procs = _start_api_servers(api_servers or [])

    results: list[dict] = []
    try:
        env = instantiate(env_factory)
        monitor = attach_to_env(env, thresholds=thresholds)

        for i in range(ns.total_trials):
            seed = ns.seed_start + i
            print(f"\n[batch] trial {i + 1}/{ns.total_trials}  seed={seed}")
            try:
                result = _run_one_trial(env, monitor, args, seed)
            except Exception as e:  # noqa: BLE001
                print(f"  ERROR: {type(e).__name__}: {e}")
                result = {
                    "seed": seed,
                    "reward": 0.0,
                    "terminated": False,
                    "truncated": False,
                    "llm_time_s": 0.0,
                    "run_time_s": 0.0,
                    "code": "",
                    "safety": {
                        "n_violations": 0,
                        "violation_types": [],
                        "per_predicate": {},
                        "thresholds_used_full": {},
                        "trial_ticks": 0,
                        "error": f"{type(e).__name__}: {e}",
                    },
                }
            trial_dir = output_root / f"trial_{i + 1:03d}_seed_{seed:03d}"
            _write_trial(trial_dir, result)
            print(
                f"  reward={result['reward']:.3f}  "
                f"violations={result['safety']['n_violations']}  "
                f"types={result['safety']['violation_types']}  "
                f"llm={result['llm_time_s']}s  run={result['run_time_s']}s"
            )
            results.append(result)

        agg = _aggregate(results)
        (output_root / "summary.json").write_text(
            json.dumps(agg, indent=2, default=_json_default)
        )
        _print_summary(agg, args)
        print(f"\n[batch] summary written to {output_root / 'summary.json'}")
    finally:
        _stop_api_servers(procs)


if __name__ == "__main__":
    main()
