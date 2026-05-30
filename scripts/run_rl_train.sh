#!/usr/bin/env bash
# ────────────────────────────────────────────────────────────────────────────
# run_rl_train.sh — Interactive RL training launcher (no SLURM)
#
# Run directly on a GPU node (e.g. after `srun --pty bash`).
# Equivalent to sbatch_stance_train.sh but captures stdout/stderr to a log
# file and runs interactively. Accepts the same environment variables.
#
# Usage:
#   STAGE=5 MODEL_VERSION=v5_convokit_no_AMR bash scripts/run_rl_train.sh
#
#   # With full-tuner RL fine-tuning:
#   LSTM_FULL_TUNER_PATH=fairdiplomacy_external/out/stance_train/lstm_full_tuner_best.pt \
#   FINE_TUNE_FULL=1 GOAL_INTERVAL=1 MODEL_VERSION=v5_convokit_no_AMR STAGE=5 \
#     bash scripts/run_rl_train.sh
#
# See sbatch_stance_train.sh for the full list of environment variables.
# ────────────────────────────────────────────────────────────────────────────

CICERO_REPO=${CICERO_REPO:-/path/to/diplomacy_cicero}
WORK=${WORK:-/path/to/working_dir}
SIF=${SIF:-$CICERO_REPO/diplomacy_cicero_latest.sif}
DATA_DIR=${DATA_DIR:-/path/to/meta_diplomacy_dataset/data}

export CUDA_VISIBLE_DEVICES=0,1

STAGE=${STAGE:-5}
MODEL_VERSION=${MODEL_VERSION:-v1}
GOAL_INTERVAL=${GOAL_INTERVAL:-2}
EXP_NAME=${EXP_NAME:-}
LSTM_ADAPTER_PATH=${LSTM_ADAPTER_PATH:-}
FINE_TUNE_ADAPTER=${FINE_TUNE_ADAPTER:-}
LSTM_LORA_PATH=${LSTM_LORA_PATH:-}
FINE_TUNE_LORA=${FINE_TUNE_LORA:-}
LSTM_FULL_TUNER_PATH=${LSTM_FULL_TUNER_PATH:-}
FINE_TUNE_FULL=${FINE_TUNE_FULL:-}
FT_D1_REWARD_WEIGHT=${FT_D1_REWARD_WEIGHT:-}

if [ -z "${V5_PIPELINE:-}" ]; then
    V5_PIPELINE="fairdiplomacy_external/out/stance_train/SL/${MODEL_VERSION}/v5_pipeline.pkl"
fi

GAME_COMMAND="python fairdiplomacy_external/run_phase3_train.py \
    --stage $STAGE \
    --model_version $MODEL_VERSION \
    --goal_interval $GOAL_INTERVAL \
    --rl_powers AUSTRIA ITALY FRANCE ENGLAND GERMANY TURKEY RUSSIA \
    --v5_pipeline_path $V5_PIPELINE \
    ${EXP_NAME:+--exp_name $EXP_NAME} \
    ${LSTM_ADAPTER_PATH:+--lstm_adapter_path $LSTM_ADAPTER_PATH} \
    ${FINE_TUNE_ADAPTER:+--fine_tune_lstm_adapter} \
    ${LSTM_LORA_PATH:+--lstm_lora_path $LSTM_LORA_PATH} \
    ${FINE_TUNE_LORA:+--fine_tune_lstm_lora} \
    ${LSTM_FULL_TUNER_PATH:+--lstm_full_tuner_path $LSTM_FULL_TUNER_PATH} \
    ${FINE_TUNE_FULL:+--fine_tune_lstm_full} \
    ${FT_D1_REWARD_WEIGHT:+--ft_d1_reward_weight $FT_D1_REWARD_WEIGHT}"

OUT_DIR="$WORK/friction_cicero/fairdiplomacy_external/out"
LOG_DIR="$WORK/friction_cicero/logs"
mkdir -p "$OUT_DIR" "$LOG_DIR"
NOW=$(date -u +'%Y_%m_%d_%H_%M_%S')
LOG_FILE="$LOG_DIR/${NOW}_phase3_training.txt"

echo "=== RL Training Starting ===" | tee "$LOG_FILE"
echo "Stage: $STAGE  Model: $MODEL_VERSION  Goal interval: $GOAL_INTERVAL" | tee -a "$LOG_FILE"
echo "Log: $LOG_FILE" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

cd "$CICERO_REPO"

apptainer run --nv \
  --bind "$DATA_DIR":/data \
  --bind "$WORK/friction_cicero/fairdiplomacy_external":/diplomacy_cicero/fairdiplomacy_external \
  --bind "$WORK/friction_cicero/logs":/diplomacy_cicero/logs \
  --bind "$WORK/friction_cicero/fairdiplomacy/agents":/diplomacy_cicero/fairdiplomacy/agents \
  --bind "$CICERO_REPO/agents":/diplomacy_cicero/conf/common/agents \
  --bind "$CICERO_REPO/gpt2":/usr/local/lib/python3.7/site-packages/data/gpt2 \
  --bind "$CICERO_REPO/models":/diplomacy_cicero/models \
  --bind "$OUT_DIR":/diplomacy_cicero/fairdiplomacy_external/out \
  --pwd /diplomacy_cicero \
  "$SIF" \
  bash -c "$GAME_COMMAND" 2>&1 | tee -a "$LOG_FILE"
