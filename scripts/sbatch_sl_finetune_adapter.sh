#!/bin/bash
# ────────────────────────────────────────────────────────────────────────────
# sbatch_sl_finetune_adapter.sh — SLURM launcher for LSTM adapter SL fine-tuning
#
# Trains a stance adapter for Cicero's LSTM decoder on offline game data
# using finetune_lstm_adapter.py. Cicero stays frozen; only the adapter trains.
#
# Usage:
#   # Default: CiceroFullTuner (~2M params, LSTM unfrozen):
#   sbatch scripts/sbatch_sl_finetune_adapter.sh
#
#   # CiceroLSTMTuner (~6K params):
#   ADAPTER_TYPE=tuner OUT_PATH=fairdiplomacy_external/out/stance_train/lstm_tuner.pt \
#     sbatch scripts/sbatch_sl_finetune_adapter.sh
#
#   # StanceLSTMAdapter (~300 params):
#   ADAPTER_TYPE=adapter OUT_PATH=fairdiplomacy_external/out/stance_train/lstm_adapter.pt \
#     sbatch scripts/sbatch_sl_finetune_adapter.sh
#
# Environment variables
#   ADAPTER_TYPE  [full_tuner]  Which adapter to train:
#                                 full_tuner  → CiceroFullTuner (~2M params, --ft_lstm)
#                                 tuner       → CiceroLSTMTuner (~6K params, --use_tuner)
#                                 adapter     → StanceLSTMAdapter (~300 params, default)
#   OUT_PATH      [see below]   Output .pt path
#   N_GAMES       [100]         Number of games to use
#   N_EPOCHS      [20]          Training epochs
#   LR            [1e-4]        Learning rate
#   ACCUM_STEPS   [16]          Gradient accumulation steps
#   GAME_DIR      [/data/new_games_2/all_games]  Game directory (inside container)
#
# Outputs (default paths):
#   ADAPTER_TYPE=full_tuner → out/stance_train/lstm_full_tuner.pt
#   ADAPTER_TYPE=tuner      → out/stance_train/lstm_tuner.pt
#   ADAPTER_TYPE=adapter    → out/stance_train/lstm_adapter.pt
#
# Paths to configure:
#   CICERO_REPO, WORK, SIF, DATA_DIR  — see sbatch_stance_train.sh header
# ────────────────────────────────────────────────────────────────────────────
#SBATCH --job-name=stance_sl_lstm
#SBATCH --output=logs/stance_sl_lstm_out.%j
#SBATCH --error=logs/stance_sl_lstm_err.%j
#SBATCH --time=24:00:00
#SBATCH --mem=30GB
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --qos=scavenger
#SBATCH --partition=scavenger
#SBATCH --account=scavenger

# ── Cluster-specific paths ─────────────────────────────────────────────────
CICERO_REPO=${CICERO_REPO:-/path/to/diplomacy_cicero}
WORK=${WORK:-/path/to/working_dir}
SIF=${SIF:-$CICERO_REPO/diplomacy_cicero_latest.sif}
DATA_DIR=${DATA_DIR:-/path/to/meta_diplomacy_dataset/data}

export CUDA_VISIBLE_DEVICES=0
export CUDA_LAUNCH_BLOCKING=1

# ── Adapter settings ───────────────────────────────────────────────────────
ADAPTER_TYPE=${ADAPTER_TYPE:-full_tuner}   # full_tuner | tuner | adapter
N_GAMES=${N_GAMES:-100}
N_EPOCHS=${N_EPOCHS:-20}
LR=${LR:-1e-4}
ACCUM_STEPS=${ACCUM_STEPS:-16}
GAME_DIR=${GAME_DIR:-/data/new_games_2/all_games}

# Default output path based on adapter type
case "$ADAPTER_TYPE" in
    full_tuner) DEFAULT_OUT="fairdiplomacy_external/out/stance_train/lstm_full_tuner.pt" ;;
    tuner)      DEFAULT_OUT="fairdiplomacy_external/out/stance_train/lstm_tuner.pt" ;;
    adapter)    DEFAULT_OUT="fairdiplomacy_external/out/stance_train/lstm_adapter.pt" ;;
    *) echo "Unknown ADAPTER_TYPE=$ADAPTER_TYPE. Use: full_tuner | tuner | adapter" && exit 1 ;;
esac
OUT_PATH=${OUT_PATH:-$DEFAULT_OUT}

# Translate ADAPTER_TYPE to finetune_lstm_adapter.py flags
case "$ADAPTER_TYPE" in
    full_tuner) ADAPTER_FLAG="--ft_lstm" ;;
    tuner)      ADAPTER_FLAG="--use_tuner" ;;
    adapter)    ADAPTER_FLAG="" ;;
esac

# ── Build command ──────────────────────────────────────────────────────────
GAME_COMMAND="python fairdiplomacy_external/finetune_lstm_adapter.py \
    --game_dir $GAME_DIR \
    --n_games $N_GAMES \
    --out_path $OUT_PATH \
    --n_epochs $N_EPOCHS \
    --lr $LR \
    --accum_steps $ACCUM_STEPS \
    $ADAPTER_FLAG"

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
  bash -c "$GAME_COMMAND"
