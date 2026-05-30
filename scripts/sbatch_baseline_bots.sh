#!/bin/bash
# ────────────────────────────────────────────────────────────────────────────
# sbatch_baseline_bots.sh — SLURM launcher for bot evaluation (run_bots.py)
#
# All arguments after the script name are forwarded verbatim to run_bots.py.
#
# Usage examples:
#
#   Head-to-head SoS matrix (all agent pairs):
#     sbatch scripts/sbatch_baseline_bots.sh \
#       --run-type h2h \
#       --n-games 10 \
#       --max-phases 15 \
#       --output /diplomacy_cicero/fairdiplomacy_external/out/sos_matrix.json
#
#   Group eval — focal agent vs weak/med/str populations:
#     sbatch scripts/sbatch_baseline_bots.sh \
#       --run-type group \
#       --focal lstm_lora \
#       --focal-power FRANCE \
#       --n-games 10 \
#       --max-phases 15 \
#       --output /diplomacy_cicero/fairdiplomacy_external/out/group_eval_lstm_lora.json \
#       --intermediate-dir /diplomacy_cicero/fairdiplomacy_external/out/group_eval_lstm_lora_intermediate
#
# Focal agent kinds (--focal):
#   random, searchbot, diplodocus_high, cicero_nopress,
#   static_ally, stance_penalty,
#   lstm_lora, lstm_ft, cd2, full_tuner
#
# Paths to configure (edit to match your cluster layout):
#   CICERO_REPO   — path to cloned diplomacy_cicero repo
#   WORK          — parent of your friction_cicero working directory
#   SIF           — path to the Cicero apptainer .sif image
#   DATA_DIR      — host path to mount at /data (meta_diplomacy_dataset)
# ────────────────────────────────────────────────────────────────────────────
#SBATCH --job-name=stance_baseline
#SBATCH --output=logs/baseline_bots_out.%j
#SBATCH --error=logs/baseline_bots_err.%j
#SBATCH --time=24:00:00
#SBATCH --mem=160GB
#SBATCH --gres=gpu:rtxa5000:4
# Edit partition/account/qos for your cluster:
#SBATCH --qos=scavenger
#SBATCH --partition=scavenger
#SBATCH --account=scavenger

# ── Cluster-specific paths ─────────────────────────────────────────────────
CICERO_REPO=${CICERO_REPO:-/path/to/diplomacy_cicero}
WORK=${WORK:-/path/to/working_dir}
SIF=${SIF:-$CICERO_REPO/diplomacy_cicero_latest.sif}
DATA_DIR=${DATA_DIR:-/path/to/meta_diplomacy_dataset/data}

export CUDA_VISIBLE_DEVICES=0,1,2,3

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
  python fairdiplomacy_external/run_bots.py "$@"
