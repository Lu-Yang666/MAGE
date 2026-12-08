#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/../common.sh"

run_mage sokoban_mage_qwen3_4b \
    data.max_response_length=4096 \
    +actor_rollout_ref.actor.use_length_penalty=True \
    +actor_rollout_ref.actor.length_penalty_coef=1.0 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.rollout.max_num_batched_tokens=32768 \
    +actor_rollout_ref.rollout.val_kwargs.seed=20 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=32 \
    ++algorithm.traj_gamma=0.9 \
    env.env_name=Sokoban \
    env.seed=4608 \
    +env.use_old_prompt=False \
    env.max_sol_steps=21 \
    env.num_actions_per_turn=3 \
    env.max_turns=7 \
    trainer.total_epochs=300 \
    trainer.val_before_train=False \
    "$@"
