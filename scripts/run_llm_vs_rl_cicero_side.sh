#!/usr/bin/env bash
# ────────────────────────────────────────────────────────────────────────────
# run_llm_vs_rl_cicero_side.sh — Interactive Terminal A for LLM vs RL evaluation
#
# Run directly on a GPU node. Equivalent to sbatch_llm_vs_rl.sh but runs
# interactively with tee logging.
#
# Start this script first (Terminal A), then launch
# run_llm_vs_rl_llm_side.sh in a second terminal (Terminal B).
# For Scenario C (RL vs plain Cicero) no Terminal B is needed.
#
# Usage:
#   bash scripts/run_llm_vs_rl_cicero_side.sh
#
#   # Scenario A — 1 RL vs 6 LLMs (default):
#   RL_POWERS="FRANCE" bash scripts/run_llm_vs_rl_cicero_side.sh
#
#   # Scenario B — 1 LLM vs 6 RLs:
#   LLM_POWERS="FRANCE" bash scripts/run_llm_vs_rl_cicero_side.sh
#
#   # Scenario C — 1 RL vs 6 plain Ciceros:
#   CICERO_ONLY=1 bash scripts/run_llm_vs_rl_cicero_side.sh
#
# See sbatch_llm_vs_rl.sh for the full environment variable reference.
# ────────────────────────────────────────────────────────────────────────────

CICERO_REPO=${CICERO_REPO:-/path/to/diplomacy_cicero}
WORK=${WORK:-/path/to/working_dir}
SIF=${SIF:-$CICERO_REPO/diplomacy_cicero_latest.sif}
DATA_DIR=${DATA_DIR:-/path/to/meta_diplomacy_dataset/data}

export CUDA_VISIBLE_DEVICES=0,1

# ── Paths ──────────────────────────────────────────────────────────────────
OUT_DIR="$WORK/friction_cicero/fairdiplomacy_external/out"
IPC_DIR="${IPC_DIR:-$WORK/friction_cicero/llm_eval_ipc}"
LOG_DIR="$WORK/friction_cicero/logs"

mkdir -p "$OUT_DIR" "$IPC_DIR" "$LOG_DIR"
NOW=$(date -u +'%Y_%m_%d_%H_%M_%S')
LOG_FILE="$LOG_DIR/${NOW}_llm_vs_rl_cicero.txt"

# ── Game settings ──────────────────────────────────────────────────────────
RL_POWERS="${RL_POWERS:-FRANCE}"
LLM_POWERS="${LLM_POWERS:-}"
CICERO_ONLY="${CICERO_ONLY:-}"
CHECKPOINT="${CHECKPOINT:-$OUT_DIR/stance_train/fullexp5-press-v5_convokit_no_AMR.pt}"
V5_PIPELINE="${V5_PIPELINE:-$OUT_DIR/stance_train/v5_pipeline.pkl}"
MAX_PHASES="${MAX_PHASES:-30}"
TIMEOUT="${TIMEOUT:-60}"
TOP_K="${TOP_K:-8}"
D1_MODE="${D1_MODE:-rollout}"
ROLLOUT_HORIZON="${ROLLOUT_HORIZON:-1}"
GOAL_INTERVAL="${GOAL_INTERVAL:-2}"

# ── Build command ──────────────────────────────────────────────────────────
RL_POWERS_ARGS=""
[ -n "$RL_POWERS" ]   && RL_POWERS_ARGS="--rl-powers $RL_POWERS"

LLM_POWERS_ARGS=""
[ -n "$LLM_POWERS" ]  && LLM_POWERS_ARGS="--llm-powers $LLM_POWERS"

CICERO_ONLY_ARG=""
[ -n "$CICERO_ONLY" ] && CICERO_ONLY_ARG="--cicero-only"

V5_PIPELINE_ARG=""
[ -n "$V5_PIPELINE" ] && V5_PIPELINE_ARG="--v5-pipeline-path $V5_PIPELINE"

GAME_COMMAND="python fairdiplomacy_external/run_cicero_side.py \
    $RL_POWERS_ARGS \
    $LLM_POWERS_ARGS \
    $CICERO_ONLY_ARG \
    --checkpoint $CHECKPOINT \
    $V5_PIPELINE_ARG \
    --shared-dir /diplomacy_cicero/llm_eval_ipc \
    --log-dir /diplomacy_cicero/logs \
    --max-phases $MAX_PHASES \
    --timeout $TIMEOUT \
    --top-k $TOP_K \
    --d1-mode $D1_MODE \
    --rollout-horizon $ROLLOUT_HORIZON \
    --goal-interval $GOAL_INTERVAL \
    --small-cicero"

echo "=== LLM vs RL Eval — Cicero Side Starting ===" | tee "$LOG_FILE"
echo "RL powers    : $RL_POWERS"                      | tee -a "$LOG_FILE"
echo "LLM powers   : ${LLM_POWERS:-<all others>}"     | tee -a "$LOG_FILE"
echo "Cicero-only  : ${CICERO_ONLY:-no}"              | tee -a "$LOG_FILE"
echo "Checkpoint   : $CHECKPOINT"                      | tee -a "$LOG_FILE"
echo "V5 pipeline  : ${V5_PIPELINE:-<none>}"          | tee -a "$LOG_FILE"
echo "IPC dir      : $IPC_DIR"                        | tee -a "$LOG_FILE"
echo "Log          : $LOG_FILE"                        | tee -a "$LOG_FILE"
echo ""                                                | tee -a "$LOG_FILE"

cd "$CICERO_REPO"

apptainer run --nv \
  --bind "$DATA_DIR":/data \
  --bind "$WORK/friction_cicero/fairdiplomacy_external":/diplomacy_cicero/fairdiplomacy_external \
  --bind "$WORK/friction_cicero/fairdiplomacy/agents":/diplomacy_cicero/fairdiplomacy/agents \
  --bind "$LOG_DIR":/diplomacy_cicero/logs \
  --bind "$CICERO_REPO/agents":/diplomacy_cicero/conf/common/agents \
  --bind "$CICERO_REPO/gpt2":/usr/local/lib/python3.7/site-packages/data/gpt2 \
  --bind "$CICERO_REPO/models":/diplomacy_cicero/models \
  --bind "$OUT_DIR":/diplomacy_cicero/fairdiplomacy_external/out \
  --bind "$IPC_DIR":/diplomacy_cicero/llm_eval_ipc \
  --pwd /diplomacy_cicero \
  "$SIF" \
  bash -c "$GAME_COMMAND" 2>&1 | tee -a "$LOG_FILE"
