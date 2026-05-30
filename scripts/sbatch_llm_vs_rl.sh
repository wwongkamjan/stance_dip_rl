#!/bin/bash
# ────────────────────────────────────────────────────────────────────────────
# sbatch_llm_vs_rl.sh — SLURM launcher for LLM vs RL live game evaluation
#
# Terminal A: runs the Cicero/dipcc game loop inside the apptainer container.
# Run this first, then start run_llm_vs_rl_llm_side.sh in a second terminal.
# For Scenario C (RL vs plain Cicero) no second terminal is needed.
#
# Usage:
#   sbatch scripts/sbatch_llm_vs_rl.sh
#
#   # Scenario A — 1 RL vs 6 LLMs (default):
#   RL_POWERS="FRANCE" sbatch scripts/sbatch_llm_vs_rl.sh
#
#   # Scenario B — 1 LLM vs 6 RLs:
#   LLM_POWERS="FRANCE" sbatch scripts/sbatch_llm_vs_rl.sh
#
#   # Scenario C — 1 RL vs 6 plain Ciceros (no Terminal B needed):
#   CICERO_ONLY=1 sbatch scripts/sbatch_llm_vs_rl.sh
#
# Environment variables
#   RL_POWERS        [FRANCE]         Space-separated powers using the RL agent
#   LLM_POWERS       []               Space-separated powers using the LLM agent
#                                     (takes precedence over RL_POWERS when set)
#   CICERO_ONLY      []               If non-empty, all non-RL powers use plain Cicero
#   CHECKPOINT       [see below]      Path to trained RL checkpoint (.pt)
#   V5_PIPELINE      [see below]      Path to ConvokitPipeline .pkl (v5 models only)
#   MAX_PHASES       [30]             Max game phases
#   TIMEOUT          [60]             Seconds to wait for LLM orders before fallback
#   TOP_K            [8]              Cicero candidates exported for cicero_filter mode
#   D1_MODE          [rollout]        proxy (fast) | rollout (accurate)
#   ROLLOUT_HORIZON  [1]              Phases to roll out for D1 reward estimation
#   GOAL_INTERVAL    [2]              Phases between stance-goal updates
#   IPC_DIR          [see below]      Host path to IPC directory (shared with Terminal B)
#
# Paths to configure:
#   CICERO_REPO, WORK, SIF, DATA_DIR  — see sbatch_stance_train.sh header
# ────────────────────────────────────────────────────────────────────────────
#SBATCH --job-name=llm_vs_rl
#SBATCH --output=logs/llm_vs_rl_out.%j
#SBATCH --error=logs/llm_vs_rl_err.%j
#SBATCH --time=8:00:00
#SBATCH --mem=80GB
#SBATCH --gres=gpu:rtxa5000:2
#SBATCH --qos=scavenger
#SBATCH --partition=scavenger
#SBATCH --account=scavenger

# ── Cluster-specific paths ─────────────────────────────────────────────────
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

echo "=== LLM vs RL Eval — Cicero Side ==="
echo "RL powers    : $RL_POWERS"
echo "LLM powers   : ${LLM_POWERS:-<all others>}"
echo "Cicero-only  : ${CICERO_ONLY:-no}"
echo "Checkpoint   : $CHECKPOINT"
echo "V5 pipeline  : ${V5_PIPELINE:-<none>}"
echo "IPC dir      : $IPC_DIR"
echo ""

cd "$CICERO_REPO"

apptainer run --nv \
  --bind "$DATA_DIR":/data \
  --bind "$WORK/friction_cicero/fairdiplomacy_external":/diplomacy_cicero/fairdiplomacy_external \
  --bind "$WORK/friction_cicero/fairdiplomacy/agents":/diplomacy_cicero/fairdiplomacy/agents \
  --bind "$WORK/friction_cicero/logs":/diplomacy_cicero/logs \
  --bind "$CICERO_REPO/agents":/diplomacy_cicero/conf/common/agents \
  --bind "$CICERO_REPO/gpt2":/usr/local/lib/python3.7/site-packages/data/gpt2 \
  --bind "$CICERO_REPO/models":/diplomacy_cicero/models \
  --bind "$OUT_DIR":/diplomacy_cicero/fairdiplomacy_external/out \
  --bind "$IPC_DIR":/diplomacy_cicero/llm_eval_ipc \
  --pwd /diplomacy_cicero \
  "$SIF" \
  bash -c "$GAME_COMMAND"
