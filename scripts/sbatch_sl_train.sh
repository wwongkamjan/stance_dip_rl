#!/bin/bash
# ────────────────────────────────────────────────────────────────────────────
# sbatch_sl_train.sh — SLURM launcher for supervised learning pre-training
#
# Trains μ^hi (high-level policy) and/or μ^lo (LowerLevelPolicy reranker)
# from human-annotated game data using run_bots_with_SL_training.py.
#
# Usage:
#   # Train μ^hi only (default):
#   MODEL_VERSION=v5_convokit_no_AMR sbatch scripts/sbatch_sl_train.sh
#
#   # Train μ^lo reranker only (skip μ^hi):
#   MODEL_VERSION=v5_convokit_no_AMR NO_TRAIN_HI=1 TRAIN_LO=1 sbatch scripts/sbatch_sl_train.sh
#
#   # Train both μ^hi and μ^lo:
#   MODEL_VERSION=v1 TRAIN_LO=1 sbatch scripts/sbatch_sl_train.sh
#
# Environment variables
#   MODEL_VERSION    [v1]   Policy net variant (see README for full list)
#   NO_TRAIN_HI      []     Set to "1" to skip μ^hi training (only run μ^lo)
#   TRAIN_LO         []     Set to "1" to also train μ^lo reranker
#   LO_N_POOL        [8]    Cicero BP pool size for μ^lo examples
#   LO_EPOCHS        [19]   Epochs for μ^lo SFT
#   NUM_EPOCHS       [5]    Epochs for μ^hi
#   LR               [1e-4] Learning rate
#   GAME_DIR         []     Old-format annotated game directory (optional)
#   NEW_GAME_DIR     []     New-format game directory (optional)
#   NEW_GAME_LIMIT   [100]  Max new-format games to load
#   NEW_CHUNK_SIZE   [10]   Chunk size for new-format cache building
#
# Outputs:
#   out/stance_train/SL/<MODEL_VERSION>/sl_policy.pt      (μ^hi, if trained)
#   out/stance_train/SL/lo/lo_reranker.pt                 (μ^lo, if --train_lo)
#
# Paths to configure:
#   CICERO_REPO, WORK, SIF, DATA_DIR  — see sbatch_stance_train.sh header
# ────────────────────────────────────────────────────────────────────────────
#SBATCH --job-name=stance_sl
#SBATCH --output=logs/stance_sl_out.%j
#SBATCH --error=logs/stance_sl_err.%j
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
PHOLUS_DIR=${PHOLUS_DIR:-}   # set to host path of annotated games dir (mounted at /pholus)

export CUDA_VISIBLE_DEVICES=0

# ── Training settings ──────────────────────────────────────────────────────
MODEL_VERSION=${MODEL_VERSION:-v1}
NO_TRAIN_HI=${NO_TRAIN_HI:-}       # set to "1" to skip μ^hi
TRAIN_LO=${TRAIN_LO:-}             # set to "1" to train μ^lo reranker
LO_N_POOL=${LO_N_POOL:-8}
LO_EPOCHS=${LO_EPOCHS:-19}
NUM_EPOCHS=${NUM_EPOCHS:-5}
LR=${LR:-1e-4}
GAME_DIR=${GAME_DIR:-}             # old-format annotated games (may be empty)
NEW_GAME_DIR=${NEW_GAME_DIR:-/data/new_games_2/all_games}
NEW_GAME_LIMIT=${NEW_GAME_LIMIT:-100}
NEW_CHUNK_SIZE=${NEW_CHUNK_SIZE:-10}

# ── Build command ──────────────────────────────────────────────────────────
GAME_COMMAND="python fairdiplomacy_external/run_bots_with_SL_training.py \
  --model_version $MODEL_VERSION \
  --out_dir fairdiplomacy_external/out/stance_train \
  --num_epochs $NUM_EPOCHS \
  --all_phases \
  --dropout 0.3 \
  --weight_decay 1e-3 \
  --lr $LR \
  ${GAME_DIR:+--game_dir $GAME_DIR} \
  ${NEW_GAME_DIR:+--new_game_dir $NEW_GAME_DIR} \
  --new_game_limit $NEW_GAME_LIMIT \
  --new_chunk_size $NEW_CHUNK_SIZE \
  ${NO_TRAIN_HI:+--no_train_hi} \
  ${TRAIN_LO:+--train_lo --lo_n_pool $LO_N_POOL --lo_epochs $LO_EPOCHS}"

# ── Apptainer binds ────────────────────────────────────────────────────────
cd "$CICERO_REPO"

PHOLUS_BIND=""
if [ -n "$PHOLUS_DIR" ]; then
    PHOLUS_BIND="--bind $PHOLUS_DIR:/pholus"
fi

apptainer run --nv \
  --bind "$DATA_DIR":/data \
  --bind "$WORK/friction_cicero/fairdiplomacy_external":/diplomacy_cicero/fairdiplomacy_external \
  --bind "$WORK/friction_cicero/logs":/diplomacy_cicero/logs \
  --bind "$WORK/friction_cicero/fairdiplomacy/agents":/diplomacy_cicero/fairdiplomacy/agents \
  --bind "$CICERO_REPO/agents":/diplomacy_cicero/conf/common/agents \
  --bind "$CICERO_REPO/gpt2":/usr/local/lib/python3.7/site-packages/data/gpt2 \
  --bind "$CICERO_REPO/models":/diplomacy_cicero/models \
  $PHOLUS_BIND \
  --pwd /diplomacy_cicero \
  "$SIF" \
  bash -c "$GAME_COMMAND"
