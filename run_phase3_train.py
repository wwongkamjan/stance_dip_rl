import sys
import json
import argparse

sys.path.insert(0, "fairdiplomacy_external")
from run_bots_with_stance_training import train_hierarchical_stance_agent, POWERS

# Stage 1: fullexp1  mu^hi only vs pushover
# Stage 2: fullexp2  mu^hi + mu^lo vs pushover,   load stage-1 weights
# Stage 3: fullexp3  mu^hi + mu^lo vs self (self-play), load stage-2 weights for both rl and opponents
# Stage 4: fullexp4  mu^hi + mu^lo + language (press Cicero opponents), load stage-3 weights
_parser = argparse.ArgumentParser()
_parser.add_argument("--stage",               type=int,  default=5,     help="Training stage (1-6)")
_parser.add_argument("--model_version",       type=str,  default="v1",  help="Policy net version (v1, v2_mlp, v3_text, v5_convokit, ...)")
_parser.add_argument("--fine_tune_lo",        action="store_true", default=False,
                     help="Whether to fine-tune the low-level model (instead of just the high-level model)")
_parser.add_argument("--v5_pipeline_path",    type=str,  default=None,
                     help="Path to fitted ConvokitPipeline .pkl (required when model_version=v5_convokit). "
                          "Saved to <out_dir>/SL/v5_convokit_no_AMR/v5_pipeline.pkl after SL training.")
_parser.add_argument("--constrained_decoding", action="store_true", default=False,
                     help="Use ConstrainedDecoder.decode_with_resampling (cd1) for a* instead of argmin proxy (requires fine_tune_lo=False)")
_parser.add_argument("--constrained_decoding2", action="store_true", default=False,
                     help="Use BP-pool hard filter (cd2) for a* instead of LSTM re-decode (requires fine_tune_lo=False, mutually exclusive with --constrained_decoding)")
_parser.add_argument("--lstm_adapter_path", type=str, default=None,
                     help="Path to a SL-trained StanceLSTMAdapter .pt (from finetune_lstm_adapter.py). "
                          "If set, uses the adapter to pick a* during RL self-play. "
                          "Mutually exclusive with --constrained_decoding/--constrained_decoding2.")
_parser.add_argument("--fine_tune_lstm_adapter", action="store_true", default=False,
                     help="RL-fine-tune the adapter during self-play via REINFORCE (requires --lstm_adapter_path). "
                          "Uses stochastic decode; fine-tuned adapter saved as <ckpt>_adapter.pt each episode.")
_parser.add_argument("--lstm_adapter_lr", type=float, default=1e-4,
                     help="Learning rate for adapter REINFORCE fine-tuning (default: 1e-4)")
_parser.add_argument("--lstm_lora_path", type=str, default=None,
                     help="Path to a SL-trained CiceroLSTMLoRA .pt (from finetune_lstm_adapter with LoRA). "
                          "Mutually exclusive with --lstm_adapter_path.")
_parser.add_argument("--fine_tune_lstm_lora", action="store_true", default=False,
                     help="RL-fine-tune the LoRA adapter via REINFORCE (requires --lstm_lora_path). "
                          "Saved as <ckpt>_lora.pt each save_every episode.")
_parser.add_argument("--lstm_lora_lr", type=float, default=1e-4,
                     help="Learning rate for LSTM tuner PPO fine-tuning (default: 1e-4)")
_parser.add_argument("--lstm_lora_ppo_epochs", type=int, default=4,
                     help="PPO update epochs per episode for LSTM tuner (default: 4)")
_parser.add_argument("--lstm_lora_ppo_clip", type=float, default=0.2,
                     help="PPO clip epsilon for LSTM tuner (default: 0.2)")
_parser.add_argument("--lstm_full_tuner_path", type=str, default=None,
                     help="Path to a SL-trained CiceroFullTuner .pt (from finetune_lstm_adapter.py). "
                          "Mutually exclusive with --lstm_lora_path.")
_parser.add_argument("--fine_tune_lstm_full", action="store_true", default=False,
                     help="RL-fine-tune the full tuner via PPO (requires --lstm_full_tuner_path). "
                          "Saved as <ckpt>_full_tuner.pt each save_every episode.")
_parser.add_argument("--lstm_full_tuner_lr", type=float, default=1e-5,
                     help="Learning rate for full-tuner PPO (default: 1e-5)")
_parser.add_argument("--lstm_full_tuner_ppo_epochs", type=int, default=2,
                     help="PPO update epochs per episode for full tuner (default: 2)")
_parser.add_argument("--lstm_full_tuner_ppo_clip", type=float, default=0.2,
                     help="PPO clip epsilon for full tuner (default: 0.2)")
_parser.add_argument("--ft_d1_reward_weight", type=float, default=0.0,
                     help="Option B: weight of -d1 added to r_env in the FullTuner PPO reward. "
                          "0.0 disables (default). E.g. 1.0 sets r = r_env - d1.")
_parser.add_argument("--lo_reranker_sl_path", type=str, default=None,
                     help="Path to an SL checkpoint to initialise lo_reranker (takes priority over the RL checkpoint)")
_parser.add_argument("--rl_powers", nargs="+", default=["FRANCE"],
                     help="Powers trained with the shared policy (default: FRANCE). "
                          "Pass multiple to train all at once, e.g. --rl_powers FRANCE ENGLAND GERMANY. "
                          "Pass 'ALL' to train all 7 powers.")
_parser.add_argument("--goal_interval", type=int, default=2,
                     help="Number of phases between μ^hi goal updates (default: 2)")
_parser.add_argument("--exp_name", type=str, default=None,
                     help="Override the auto-generated experiment name for checkpoint/log naming")
_args, _ = _parser.parse_known_args()

MODEL_VERSION        = _args.model_version
STAGE                = _args.stage
V5_PIPELINE_PATH     = _args.v5_pipeline_path
CONSTRAINED_DECODING  = _args.constrained_decoding
CONSTRAINED_DECODING2 = _args.constrained_decoding2
LSTM_ADAPTER_PATH     = _args.lstm_adapter_path
OUT_DIR = "fairdiplomacy_external/out/stance_train"

# Resolve "ALL" shorthand
RL_POWERS = list(POWERS) if _args.rl_powers == ["ALL"] else _args.rl_powers

fine_tune_flag     = '-fine_tune_lo' if _args.fine_tune_lo              else ''
cd2_flag           = '-cd2'          if _args.constrained_decoding2     else ''
lstm_ft_flag       = '-lstm_ft'      if _args.lstm_adapter_path          else ''
ft_adapter_flag    = '-ft_adapter'   if _args.fine_tune_lstm_adapter     else ''
lora_flag          = '-lora'         if _args.lstm_lora_path             else ''
ft_lora_flag       = '-ft_lora'      if _args.fine_tune_lstm_lora        else ''
full_flag          = '-full'         if _args.lstm_full_tuner_path       else ''
ft_full_flag       = '-ft_full'      if _args.fine_tune_lstm_full        else ''
ft_d1_rw_flag      = f'-d1rw{_args.ft_d1_reward_weight}' if _args.ft_d1_reward_weight > 0.0 else ''
multipow_flag      = f'-{len(RL_POWERS)}p' if len(RL_POWERS) > 1    else ''
goal_interval_flag = f'_c{_args.goal_interval}' if _args.goal_interval != 2 else ''

# lo_variant groups all μ^lo flags so exp_names and load_from stay consistent.
# Old runs (no new flags) → lo_variant='', names unchanged.
lo_variant = f"{fine_tune_flag}{cd2_flag}{lstm_ft_flag}{ft_adapter_flag}{lora_flag}{ft_lora_flag}{full_flag}{ft_full_flag}{ft_d1_rw_flag}"

# Convenience: stage-5 base name is reused as stage-6's load_from.
_exp5_base = f"fullexp5-press-{MODEL_VERSION}{lo_variant}{multipow_flag}{goal_interval_flag}"

STAGE_CFG = {
    1: dict(exp_name=f"fullexp1-gae{multipow_flag}",
            fine_tune_lo=_args.fine_tune_lo,
            load_from=None,
            opponent_from=None,
            model_version=MODEL_VERSION, num_episodes=3, max_phases=10),
    4: dict(exp_name=f"fullexp4-press-{MODEL_VERSION}{lo_variant}{multipow_flag}{goal_interval_flag}",
            fine_tune_lo=_args.fine_tune_lo,
            load_from=f"{OUT_DIR}/SL/{MODEL_VERSION}/sl_policy.pt",
            opponent_from=None,
            model_version=MODEL_VERSION, num_episodes=3, max_phases=30),
    5: dict(exp_name=_exp5_base,
            fine_tune_lo=_args.fine_tune_lo,
            load_from=f"{OUT_DIR}/SL/{MODEL_VERSION}/sl_policy.pt",
            opponent_from=None,
            model_version=MODEL_VERSION, num_episodes=50, max_phases=30),
    6: dict(exp_name=f"fullexp6-selfplay-{MODEL_VERSION}{lo_variant}{multipow_flag}{goal_interval_flag}",
            fine_tune_lo=_args.fine_tune_lo,
            load_from=f"{OUT_DIR}/RL_{MODEL_VERSION}/{_exp5_base}.pt",
            opponent_from=f"{OUT_DIR}/RL_{MODEL_VERSION}/{_exp5_base}.pt",
            model_version=MODEL_VERSION, num_episodes=10, max_phases=30),
}

if _args.exp_name:
    STAGE_CFG[STAGE]["exp_name"] = _args.exp_name

# Fixed-bot opponents: all powers not in RL_POWERS
_non_rl = [p for p in POWERS if p not in RL_POWERS]
OPPONENT_KIND = {
    1: {p: "pushover"   for p in _non_rl},
    4: {p: ("base_press" if p in ("GERMANY", "ENGLAND") else "pushover") for p in _non_rl},
    5: {p: "base_press" for p in _non_rl},
    6: {p: "self_play"  for p in _non_rl},
}

cfg      = STAGE_CFG[STAGE]
EXP_NAME = cfg["exp_name"]
CKPT_PATH = f"{OUT_DIR}/RL_{MODEL_VERSION}/{EXP_NAME}.pt"
LOG_PATH  = f"{OUT_DIR}/{EXP_NAME}.json"

if __name__ == "__main__":
    import os
    os.makedirs(os.path.dirname(CKPT_PATH), exist_ok=True)
    result = train_hierarchical_stance_agent(
        checkpoint_path=CKPT_PATH,
        load_checkpoint_path=cfg["load_from"],
        opponent_checkpoint_path=cfg["opponent_from"],
        model_version=cfg.get("model_version", "v1"),
        rl_powers=RL_POWERS,
        opponent_power_to_kind=OPPONENT_KIND[STAGE],
        num_episodes=cfg["num_episodes"],
        max_phases=cfg["max_phases"],
        learning_rate=1e-4,
        value_lr=3e-3,
        lo_lr=1e-4,
        lambda1=0.9,
        lambda2=1.0,
        entropy_coef=1e-3,
        gamma=0.99,
        goal_interval=_args.goal_interval,
        n_action_samples=10,
        rollout_horizon=2,
        tau_temp=1.0,
        fine_tune_lo=cfg["fine_tune_lo"],
        constrained_decoding=CONSTRAINED_DECODING,
        constrained_decoding2=CONSTRAINED_DECODING2,
        lstm_adapter_path=LSTM_ADAPTER_PATH,
        fine_tune_lstm_adapter=_args.fine_tune_lstm_adapter,
        lstm_adapter_lr=_args.lstm_adapter_lr,
        lstm_lora_path=_args.lstm_lora_path,
        fine_tune_lstm_lora=_args.fine_tune_lstm_lora,
        lstm_lora_lr=_args.lstm_lora_lr,
        lstm_lora_ppo_epochs=_args.lstm_lora_ppo_epochs,
        lstm_lora_ppo_clip=_args.lstm_lora_ppo_clip,
        lstm_full_tuner_path=_args.lstm_full_tuner_path,
        fine_tune_lstm_full=_args.fine_tune_lstm_full,
        lstm_full_tuner_lr=_args.lstm_full_tuner_lr,
        lstm_full_tuner_ppo_epochs=_args.lstm_full_tuner_ppo_epochs,
        lstm_full_tuner_ppo_clip=_args.lstm_full_tuner_ppo_clip,
        ft_d1_reward_weight=_args.ft_d1_reward_weight,
        save_every=1,
        verbose=True,
        use_press=(STAGE >= 4),
        msg_rounds=5,
        value_epochs=5,
        policy_epochs=4,
        lo_epochs=2,
        v5_pipeline_path=V5_PIPELINE_PATH,
        lo_reranker_sl_path=_args.lo_reranker_sl_path,
    )

    result["name"] = EXP_NAME

    with open(LOG_PATH, "w") as f:
        json.dump(result, f, indent=2)
    print("Done. Logs saved to", LOG_PATH)
