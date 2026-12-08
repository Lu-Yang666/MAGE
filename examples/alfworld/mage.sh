#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/../common.sh"

run_mage alfworld_MAGE_gigpo_qwen3_4b \
    data.train_batch_size=8 \
    data.max_response_length=1024 \
    +actor_rollout_ref.rollout.val_kwargs.seed=20 \
    env.env_name=alfworld/AlfredTWEnv \
    env.max_turns=10 \
    env.alfworld.eval_dataset=eval_in_distribution \
    "$@"
