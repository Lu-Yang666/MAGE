#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/../common.sh"

run_mage tictactoe_mage_gigpo_qwen3_4b \
    agent_norm=True \
    data.max_response_length=3072 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.1 \
    +actor_rollout_ref.actor.use_length_penalty=True \
    +actor_rollout_ref.actor.length_penalty_coef=2.0 \
    +actor_rollout_ref.rollout.val_kwargs.seed=20 \
    env.env_name=TicTacToeSingle \
    env.max_turns=8 \
    env.tictactoe.play_mode=mixed \
    +env.multipolicy=True \
    trainer.val_before_train=False \
    "$@"
