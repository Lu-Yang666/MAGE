# Shared launcher for the five MAGE environments.
set -euo pipefail

engine=vllm
if [[ $# -gt 0 && $1 != *=* && $1 != -* ]]; then
    engine=$1
    shift
fi

run_mage() {
    local experiment=$1
    shift

    cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
    mkdir -p logs

    python -m verl.trainer.main_ppo \
        algorithm.adv_estimator=gigpo \
        +algorithm.step_gamma=0.95 \
        +algorithm.traj_gamma=0.6 \
        "data.train_files=${TRAIN_DATA:-data/mage/train.parquet}" \
        "data.val_files=${VAL_DATA:-data/mage/val.parquet}" \
        data.train_batch_size=16 \
        data.val_batch_size=128 \
        data.max_prompt_length=4096 \
        data.filter_overlong_prompts=True \
        data.return_raw_chat=True \
        "actor_rollout_ref.model.path=${MODEL_PATH:-Qwen/Qwen3-4B}" \
        +actor_rollout_ref.model.enable_thinking=True \
        actor_rollout_ref.model.use_remove_padding=True \
        actor_rollout_ref.actor.ppo_mini_batch_size=64 \
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
        actor_rollout_ref.actor.fsdp_config.param_offload=True \
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
        actor_rollout_ref.actor.invalid_action_penalty_coef=0.5 \
        "actor_rollout_ref.rollout.name=$engine" \
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
        actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
        actor_rollout_ref.rollout.gpu_memory_utilization=0.9 \
        actor_rollout_ref.rollout.enable_chunked_prefill=False \
        actor_rollout_ref.rollout.enforce_eager=False \
        actor_rollout_ref.rollout.free_cache_engine=False \
        actor_rollout_ref.rollout.max_num_batched_tokens=16384 \
        actor_rollout_ref.rollout.val_kwargs.temperature=0.7 \
        actor_rollout_ref.rollout.val_kwargs.top_p=0.8 \
        actor_rollout_ref.rollout.val_kwargs.top_k=20 \
        actor_rollout_ref.rollout.val_kwargs.do_sample=True \
        actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16 \
        actor_rollout_ref.ref.fsdp_config.param_offload=True \
        algorithm.gamma=0.95 \
        reward_model.reward_manager=episode \
        env.rollout.n=8 \
        env.num_attempts=3 \
        +env.reflection_type=reflection_only \
        trainer.project_name=mage \
        "trainer.experiment_name=$experiment" \
        "trainer.n_gpus_per_node=${N_GPUS:-8}" \
        trainer.save_freq=10 \
        trainer.test_freq=5 \
        trainer.total_epochs=150 \
        trainer.log_val_generations=1 \
        trainer.max_actor_ckpt_to_keep=1 \
        trainer.max_critic_ckpt_to_keep=1 \
        "$@" 2>&1 | tee -a "logs/$experiment.log"
}
