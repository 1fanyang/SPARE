# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**REAP (Router-weighted Expert Activation Pruning)** — a research codebase for compressing Sparsely-activated Mixture-of-Experts (SMoE) LLMs via expert pruning and merging. The paper: [REAP the Experts: Why Pruning Prevails for One-Shot MoE compression](https://arxiv.org/abs/2510.13999).

## Setup

```bash
# Install with uv (recommended)
bash scripts/build.sh

# Or with Docker
docker compose up --build -d
docker compose exec app bash
```

`build.sh` initializes git submodules, creates a `.venv` with Python 3.12, and installs the package in editable mode. Third-party eval frameworks (`evalplus`, `LiveCodeBench`, `helm`, `evalscope`) are local editable installs under `third-party/`.

Copy `.env.template` to `.env` and populate environment variables before running.

## Running Experiments

**Expert Pruning:**
```bash
bash experiments/pruning-cli.sh <CUDA_DEVICES> [MODEL_NAME] [PRUNING_METHOD] [SEED] [COMPRESSION_RATIO] [DATASET_NAME] [RUN_LM_EVAL] [RUN_EVALPLUS] [RUN_LIVE_CODE_BENCH] [RUN_MATH] [RUN_WILDBENCH] [SINGLETON_SUPER_EXPERTS] [SINGLETON_OUTLIER_EXPERTS]
# Example:
bash experiments/pruning-cli.sh 0 Qwen/Qwen3-30B-A3B reap 42 0.25 theblackcat102/evol-codealpaca-v1 true true true false false
```

**Expert Merging:**
```bash
bash experiments/merging-cli.sh <CUDA_DEVICES> [MODEL_NAME] [MERGE_METHOD] [SEED] [COMPRESSION_RATIO] [DATASET_NAME] ...
# Example:
bash experiments/merging-cli.sh 0 Qwen/Qwen3-30B-A3B hc_smoe 42 0.25 theblackcat102/evol-codealpaca-v1 true true true false false
```

`PRUNING_METHOD` choices: `reap`, `reap_l2`, `frequency`, `ean_sum`, `ean_mean`, `weighted_ean_sum`, `weighted_ean_sum_l2`, `ean_ca`, `max_activations`
`MERGE_METHOD` choices: `hc_smoe`, `m_smoe`, `submoe` (and others defined in `MergeArgs`)

## Running Tests

```bash
uv run pytest tests/
# Run a single test file:
uv run pytest tests/test_observer.py
# Run a single test:
uv run pytest tests/test_observer.py::test_name
```

## Architecture

### Two Main Entry Points

1. **`src/spare/prune.py`** (`python -m spare.prune` or via pruning-cli.sh) — Expert pruning pipeline:
   - Load model → collect activations via Observer → select experts to prune by saliency score → remove experts + router weights → save pruned model → optionally evaluate

2. **`src/spare/main.py`** (`python -m spare.main` or via merging-cli.sh) — Expert merging pipeline:
   - Load model → collect activations → cluster experts → merge experts within each cluster → save merged model → optionally evaluate

Both pipelines use `HfArgumentParser` with dataclasses from `args.py`. All config is passed via CLI flags.

### Core Pipeline Flow

```
Model + Tokenizer
       ↓
  observer.py: MoETransformerObserver
  (forward hooks on MoE layers collect per-expert statistics:
   frequency, EAN, characteristic activation, router logits, REAP scores)
       ↓
  observer_data: dict[layer_idx → dict[metric → Tensor]]
       ↓
  [Pruning] prune.py: select bottom-k experts by saliency, delete from ModuleList + router weights
  [Merging] cluster.py: hierarchical/kmeans clustering → merge.py: weighted average / TIES / etc.
       ↓
  Compressed model saved via save_pretrained()
       ↓
  eval.py: vLLM server + lm-eval / evalplus / livecodebench / WildBench
```

### Key Modules

| File | Purpose |
|------|---------|
| `args.py` | All experiment config dataclasses (`ReapArgs`, `ModelArgs`, `DatasetArgs`, `ObserverArgs`, `ClusterArgs`, `PruneArgs`, `MergeArgs`, `EvalArgs`) |
| `observer.py` | Forward hooks that record per-expert statistics during calibration pass |
| `model_util.py` | `MODEL_ATTRS` dict mapping model class names to MoE attribute names; `get_moe()`, `patched_model_map()` |
| `prune.py` | Pruning logic: saliency-based expert selection, weight deletion, layerwise allocation |
| `main.py` | Merging pipeline + shared utilities (`record_activations`, `smoke_test`, `create_results_directory`) |
| `cluster.py` | Clustering algorithms (hierarchical, k-means, MC-SMoE, dynamic frequency-penalized) |
| `merge.py` | Expert merging methods (`MoEExpertMerger`, `MergeMethod` enum) |
| `data.py` | `DATASET_REGISTRY` mapping dataset names to processor classes |
| `eval.py` | Evaluation runner (launches vLLM server, runs eval suites) |
| `metrics.py` | Distance/similarity functions and online statistics tracker |
| `models/` | Patched model definitions for architectures that don't return `router_logits` (GLM, ERNIE) |

### Adding a New Model

Register the model in `MODEL_ATTRS` in `src/spare/model_util.py`, keyed by `model.__class__.__name__`. Required fields: `moe_block`, `gate_proj`, `up_proj`, `down_proj`, `experts`, `fused`, `router`, `num_experts`, `num_experts_per_tok`.

If the model's MoE forward method doesn't return `router_logits` in its output, add a patched model definition under `src/spare/models/` and register it via `patched_model_map()` in `model_util.py`.

### Output Structure

Results are saved under `./artifacts/<model_name>/<dataset_name>/`:
- `<category>/observations_*.pt` — serialized observer data per calibration category
- `pruned_models/<method>-<params>/` — pruned model checkpoints
- `merged_models/<method>/<cluster_desc>/` — merged model checkpoints
- Each checkpoint includes `reap_args.yaml` with the full experiment config

### Supported Models

Qwen3-MoE variants, Llama-4, Mixtral, DeepSeek-V2/V3, ERNIE-4.5, GLM-4.5/GLM-4.5-Air, MiniMax-M2, Kimi-Linear, and others registered in `MODEL_ATTRS`.
