<h1 align="center">MAGE</h1>

<p align="center"><strong>Meta-Reinforcement Learning for Language Agents toward Strategic Exploration and Exploitation</strong></p>

<p align="center">
  <a href="https://arxiv.org/abs/2603.03680"><img alt="Read the paper on arXiv" src="https://img.shields.io/badge/arXiv-2603.03680-b31b1b?logo=arxiv"></a>
  <a href="LICENSE"><img alt="Apache 2.0 license" src="https://img.shields.io/badge/License-Apache%202.0-blue"></a>
</p>

<p align="center"><strong>🎉 MAGE has been accepted to AAAI 2027!</strong></p>

<p align="center">
  <a href="#quick-start">🚀 Quick Start</a> · <a href="#environments">🎮 Environments</a> · <a href="#citation">📚 Citation</a>
</p>

Large language model (LLM) agents often struggle to adapt in changing environments or against unfamiliar opponents. **MAGE** is a meta-reinforcement learning framework that trains agents to gather information in early episodes and use their interaction histories and reflections to make better strategic decisions in later play. MAGE uses a differential meta-reward to optimize improvement across episodes and combines training against diverse opponents with agent-specific advantage normalization.

## Framework and Evaluation

<p align="center">
  <img src="assets/overview.png" width="820" alt="MAGE framework showing opponent sampling, successive episodes, self-reflection, contextual memory, and policy updates">
  <br><em>Overview of multi-episode training in MAGE.</em>
</p>

<p align="center">
  <img src="assets/mage-results-radar.png" width="760" alt="Radar charts comparing MAGE with baselines on in-domain and out-of-domain single-agent and multi-agent tasks">
  <br><em>In-domain and out-of-domain evaluation across single-agent and multi-agent tasks.</em>
</p>

## Quick Start

Use Python 3.11 on a CUDA machine. From the repository root, install the training dependencies and create starter batches.

```bash
python -m pip install -r requirements.txt
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
python examples/prepare_data.py
bash examples/kuhnpoker/mage.sh
```

The launcher defaults to Qwen3-4B, vLLM and eight GPUs. Set `MODEL_PATH` to use another model or a local checkpoint, and `N_GPUS` to set the GPU count. Training logs and checkpoints go to `logs/` and `checkpoints/`.

The starter Parquet files supply batch rows. The environments generate the actual observations and rewards. Pass `--train-rows` or `--val-rows` to change the split sizes. For existing Parquet files with `prompt` and `data_source` columns, set `TRAIN_DATA` and `VAL_DATA`.

## Environments

Run `bash examples/<environment>/mage.sh` with one of the launcher directories below.

| Environment | Launcher | Additional setup |
| --- | --- | --- |
| Kuhn Poker | [`kuhnpoker`](examples/kuhnpoker/mage.sh) | |
| Tic-Tac-Toe | [`tictactoe`](examples/tictactoe/mage.sh) | |
| Sokoban | [`sokoban`](examples/sokoban/mage.sh) | |
| ALFWorld | [`alfworld`](examples/alfworld/mage.sh) | Install `alfworld==0.4.2` and `gymnasium`, then run `alfworld-download`. [ALFWorld](https://github.com/alfworld/alfworld) |
| WebShop | [`webshop`](examples/webshop/mage.sh) | Install the text environment dependencies and build its search index. [WebShop setup](agent_system/environments/webshop/webshop/README.md) |

### Game and reward settings

- The Tic-Tac-Toe and Kuhn Poker examples enable `agent_norm=True`. GiGPO uses the opponent policy as part of the step-level anchor. Set `agent_norm=False` to group steps by state alone, or set `env.tictactoe.mixed_group=True` or `env.kuhnpoker.mixed_group=True` to mix opponents within rollout groups.
- Kuhn Poker computes its CFR policy on demand. To precompute it locally, run `python -m agent_system.environments.kuhnpoker.build_cfr --iterations 1000`. To use a model opponent, set `env.kuhnpoker.opponent_policy=model` and `env.kuhnpoker.opponent_model=<model-id>`. Configure the OpenAI-compatible endpoint with `OPENAI_BASE_URL` and its key with `OPENAI_API_KEY`.
- `algorithm.episode_signal=diff` uses differences between attempt rewards. `algorithm.episode_signal=terminal` uses the last played attempt's reward. For GRPO, pass `algorithm.adv_estimator=grpo algorithm.grpo_reward_source=step_returns` to use the propagated return at each step.
- `trainer.fixed_validation_seed=True` reuses game seeds across evaluations. Pass `hf` as the first launcher argument to use Hugging Face generation.

## Citation

```bibtex
@misc{yang2026magemetareinforcementlearninglanguage,
  title = {MAGE: Meta-Reinforcement Learning for Language Agents toward Strategic Exploration and Exploitation},
  author = {Lu Yang and Zelai Xu and Minyang Xie and Jiaxuan Gao and Zhao Shok and Yu Wang and Yi Wu},
  year = {2026},
  eprint = {2603.03680},
  archivePrefix = {arXiv},
  primaryClass = {cs.AI},
  url = {https://arxiv.org/abs/2603.03680}
}
```

## Acknowledgements

MAGE builds on [LaMer](https://github.com/mlbio-epfl/LaMer), [veRL](https://github.com/volcengine/verl), [verl-agent](https://github.com/langfengQ/verl-agent), [Reflexion](https://github.com/noahshinn/reflexion), and [RAGEN](https://github.com/mll-lab-nu/RAGEN). We thank the authors and contributors of these projects for sharing their valuable work.
