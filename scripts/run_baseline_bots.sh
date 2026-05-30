#!/usr/bin/env bash
# ────────────────────────────────────────────────────────────────────────────
# run_baseline_bots.sh — Interactive bot evaluation launcher (no SLURM)
#
# Run directly on a GPU node. All arguments are forwarded to run_bots.py.
# Equivalent to sbatch_baseline_bots.sh but runs interactively with tee logging.
#
# Usage:
#   bash scripts/run_baseline_bots.sh \
#     --run-type group \
#     --focal lstm_lora \
#     --focal-power FRANCE \
#     --n-games 10 \
#     --max-phases 15 \
#     --output /diplomacy_cicero/fairdiplomacy_external/out/group_eval_lstm_lora.json
#
# See sbatch_baseline_bots.sh header for full argument reference.
# ────────────────────────────────────────────────────────────────────────────

CICERO_REPO=${CICERO_REPO:-/path/to/diplomacy_cicero}
WORK=${WORK:-/path/to/working_dir}
SIF=${SIF:-$CICERO_REPO/diplomacy_cicero_latest.sif}
DATA_DIR=${DATA_DIR:-/path/to/meta_diplomacy_dataset/data}

export CUDA_VISIBLE_DEVICES=0,1,2,3

LOG_DIR="$WORK/friction_cicero/logs"
mkdir -p "$LOG_DIR"
NOW=$(date -u +'%Y_%m_%d_%H_%M_%S')

# Build a short tag from the first meaningful arg
TAG="bots"
for arg in "$@"; do
    case "$arg" in
        h2h|group) TAG="$arg"; break ;;
        --focal) : ;;
        *) [[ "$arg" != --* ]] && TAG="$arg" && break ;;
    esac
done
LOG_FILE="$LOG_DIR/${NOW}_${TAG}_eval.txt"

echo "=== Baseline Eval Starting ===" | tee "$LOG_FILE"
echo "Args: $*"                        | tee -a "$LOG_FILE"
echo "Log:  $LOG_FILE"                 | tee -a "$LOG_FILE"
echo ""                                | tee -a "$LOG_FILE"

cd "$CICERO_REPO"

apptainer run --nv \
  --bind "$DATA_DIR":/data \
  --bind "$WORK/friction_cicero/fairdiplomacy_external":/diplomacy_cicero/fairdiplomacy_external \
  --bind "$WORK/friction_cicero/logs":/diplomacy_cicero/logs \
  --bind "$WORK/friction_cicero/fairdiplomacy/agents":/diplomacy_cicero/fairdiplomacy/agents \
  --bind "$CICERO_REPO/agents":/diplomacy_cicero/conf/common/agents \
  --bind "$CICERO_REPO/gpt2":/usr/local/lib/python3.7/site-packages/data/gpt2 \
  --bind "$CICERO_REPO/models":/diplomacy_cicero/models \
  --pwd /diplomacy_cicero \
  "$SIF" \
  python fairdiplomacy_external/run_bots.py "$@" 2>&1 | tee -a "$LOG_FILE"
