#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/../common.sh"

run_mage webshop_mage_qwen3_4b \
    data.train_batch_size=8 \
    data.max_prompt_length=8192 \
    data.max_response_length=1024 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.rollout.max_num_batched_tokens=32768 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=32 \
    env.env_name=Webshop \
    env.max_steps=40 \
    env.max_turns=12 \
    "$@"
