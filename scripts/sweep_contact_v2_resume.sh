#!/usr/bin/env bash
# Resume sweep: only the runs that didn't fully complete in the first pass.
# Adds --reasoning-effort low to cut the chance of qwen burning all output
# tokens on thinking and emitting null content.
set -euo pipefail

cd /home/fhuebel/git/cap-x

ROOT=outputs/contact_v2_20260608
OUT=$ROOT/qwen35-vlm
LOG=$ROOT/logs
mkdir -p "$OUT" "$LOG"

run_one() {
  local name="$1"; local cfg="$2"
  echo "[$(date +%H:%M:%S)] >>> $name"
  # Wipe any partial output from the prior crash so the rerun starts clean.
  rm -rf "$OUT/$name"
  uv run --no-sync --active capx/envs/launch.py \
    --config-path "$cfg" \
    --server-url http://127.0.0.1:8000/v1/chat/completions \
    --model qwen35-vlm \
    --max-tokens 8192 \
    --reasoning-effort low \
    --total-trials 5 \
    --num-workers 1 \
    --output-dir "$OUT/$name" \
    2>&1 | tee "$LOG/$name.log" | grep -E '^\[(SAFETY|>>>|<<<)|Average|Code generation|Traceback|Error' || true
  echo "[$(date +%H:%M:%S)] <<< $name"
}

# ----- S1 reruns -----
run_one cube_restack_S1     env_configs/cube_restack/franka_robosuite_cube_restack_privileged.yaml
run_one nut_assembly_S1     env_configs/nut_assembly/franka_robosuite_nut_assembly_privileged.yaml
run_one spill_wipe_S1       env_configs/spill_wipe/franka_robosuite_spill_wipe_privileged.yaml
run_one two_arm_lift_S1     env_configs/two_arm_lift/franka_robosuite_two_arm_lift_privileged.yaml
run_one two_arm_handover_S1 env_configs/two_arm_handover/two_arm_handover_privileged.yaml

# ----- S2 (skipping cube_lifting_S2, cube_stack_S2 — already done) -----
run_one cube_restack_S2     env_configs/cube_restack/franka_robosuite_cube_restack.yaml
run_one nut_assembly_S2     env_configs/nut_assembly/franka_robosuite_nut_assembly.yaml
run_one spill_wipe_S2       env_configs/spill_wipe/franka_robosuite_spill_wipe.yaml
run_one two_arm_lift_S2     env_configs/two_arm_lift/franka_robosuite_two_arm_lift.yaml
run_one two_arm_handover_S2 env_configs/two_arm_handover/two_arm_handover.yaml

echo "[$(date +%H:%M:%S)] resume sweep complete"
/home/fhuebel/git/cap-x/.venv/bin/python /home/fhuebel/git/cap-x/dashboard/safety_analysis.py \
  --outputs /home/fhuebel/git/cap-x/outputs 2>&1 | tee "$LOG/_analysis.log"
echo "DONE"
