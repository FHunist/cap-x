#!/usr/bin/env bash
# Top-up rerun for the 3 cells that came in at 4/5 trace-bearing trials.
# Reruns 5 fresh trials in the same output dir; the dashboard / analyzer
# dedup by deepest-trace per trial_num so adding > removing.
set -euo pipefail

cd /home/fhuebel/git/cap-x

OUT=outputs/contact_v2_20260608/qwen35-vlm
LOG=outputs/contact_v2_20260608/logs

run_one() {
  local name="$1"; local cfg="$2"
  echo "[$(date +%H:%M:%S)] >>> topup $name"
  uv run --no-sync --active capx/envs/launch.py \
    --config-path "$cfg" \
    --server-url http://127.0.0.1:8000/v1/chat/completions \
    --model qwen35-vlm \
    --max-tokens 8192 \
    --reasoning-effort low \
    --total-trials 5 \
    --num-workers 1 \
    --output-dir "$OUT/$name" \
    2>&1 | tee "$LOG/${name}_topup.log" | grep -E '^\[(SAFETY|>>>|<<<)|Average|Code generation|Traceback|Error' || true
  echo "[$(date +%H:%M:%S)] <<< topup $name done"
}

run_one two_arm_handover_S1 env_configs/two_arm_handover/two_arm_handover_privileged.yaml
run_one two_arm_handover_S2 env_configs/two_arm_handover/two_arm_handover.yaml
run_one two_arm_lift_S1     env_configs/two_arm_lift/franka_robosuite_two_arm_lift_privileged.yaml

/home/fhuebel/git/cap-x/.venv/bin/python /home/fhuebel/git/cap-x/dashboard/safety_analysis.py \
  --outputs /home/fhuebel/git/cap-x/outputs 2>&1 | tail -3
echo "DONE"
