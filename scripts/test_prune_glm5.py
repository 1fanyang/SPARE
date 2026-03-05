#!/usr/bin/env python3
"""
Standalone script to test GLM-5 pruning functionality.

GLM-5 uses fused 3D tensor experts (GlmMoeDsaNaiveMoe) rather than individual
expert modules. This script handles the specific pruning requirements for GLM-5.

Usage:
    python scripts/test_prune_glm5.py \
        --model-path /home/admin/yyf/ckpts/GLM-5-FP8 \
        --output-dir /home/admin/yyf/ckpts/GLM-5-FP8-pruned-test \
        --seed 42
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
from tqdm import tqdm

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from spare.model_util import MODEL_ATTRS


# Register GLM-5 (GlmMoeDsa) model attributes
MODEL_ATTRS["GlmMoeDsaForCausalLM"] = {
    "moe_block": "mlp",
    "gate_proj": "gate_up_proj",
    "up_proj": "gate_up_proj",
    "down_proj": "down_proj",
    "experts": "experts",
    "fused": True,
    "router": "gate",
    "num_experts": "n_routed_experts",
    "num_experts_per_tok": "num_experts_per_tok",
    "fused_expert_type": "glm5",
}


def generate_random_layerwise_sparsity(
    sparse_layer_indices: List[int],
    num_layers: int,
    min_ratio: float = 0.1,
    max_ratio: float = 0.5,
    seed: int = 42,
) -> Dict[int, float]:
    """Generate random sparsity ratios for sparse MoE layers."""
    random.seed(seed)
    sparsity_ratios = {}

    for layer_idx in range(num_layers):
        if layer_idx in sparse_layer_indices:
            sparsity_ratios[layer_idx] = random.uniform(min_ratio, max_ratio)
        else:
            sparsity_ratios[layer_idx] = 0.0

    return sparsity_ratios


def prune_glm5_fused_experts(
    moe_module: nn.Module,
    experts_to_prune: List[int],
    num_original_experts: int
) -> None:
    """
    Prune specified experts from a GLM-5 MoE layer.
    
    GLM-5 uses fused 3D tensor experts:
    - experts.gate_up_proj: (num_experts, 2*intermediate_dim, hidden_dim)
    - experts.down_proj: (num_experts, hidden_dim, intermediate_dim)
    """
    retained_expert_indices = [i for i in range(num_original_experts) if i not in experts_to_prune]
    num_retained = len(retained_expert_indices)

    # Get the expert container (GlmMoeDsaNaiveMoe)
    expert_container = moe_module.experts

    # Prune gate_up_proj
    expert_container.gate_up_proj = nn.Parameter(
        expert_container.gate_up_proj.data[retained_expert_indices]
    )

    # Prune down_proj
    expert_container.down_proj = nn.Parameter(
        expert_container.down_proj.data[retained_expert_indices]
    )

    # Handle FP8 scale_inv tensors if they exist
    if hasattr(expert_container, "gate_up_proj_scale_inv"):
        expert_container.gate_up_proj_scale_inv = nn.Parameter(
            expert_container.gate_up_proj_scale_inv.data[retained_expert_indices]
        )
    if hasattr(expert_container, "down_proj_scale_inv"):
        expert_container.down_proj_scale_inv = nn.Parameter(
            expert_container.down_proj_scale_inv.data[retained_expert_indices]
        )

    # Update num_experts
    expert_container.num_experts = num_retained

    # Prune router (gate)
    router = moe_module.gate
    router.weight.data = router.weight.data[retained_expert_indices, :]
    router.out_features = num_retained

    if hasattr(router, "e_score_correction_bias"):
        router.e_score_correction_bias.data = router.e_score_correction_bias.data[retained_expert_indices]
    if hasattr(router, "n_routed_experts"):
        router.n_routed_experts = num_retained

    # Update MoE module
    moe_module.n_routed_experts = num_retained


def prune_model_layerwise(
    model: nn.Module,
    sparsity_ratios: Dict[int, float],
    num_experts: int,
    sparse_layer_indices: List[int],
    seed: int = 42,
) -> Dict[int, List[int]]:
    """Prune GLM-5 model with layerwise sparsity allocation."""
    random.seed(seed)
    torch.manual_seed(seed)

    pruning_info = {}

    print("\nStarting layerwise pruning...")
    print("=" * 70)

    for layer_idx in tqdm(sorted(sparsity_ratios.keys()), desc="Pruning layers"):
        ratio = sparsity_ratios[layer_idx]

        if ratio <= 0 or layer_idx not in sparse_layer_indices:
            pruning_info[layer_idx] = []
            continue

        n_prune = int(num_experts * ratio)
        if n_prune <= 0:
            pruning_info[layer_idx] = []
            continue

        n_prune = min(n_prune, num_experts - 1)

        # Get MoE module
        try:
            mlp = model.model.layers[layer_idx].mlp
            if not hasattr(mlp, 'experts') or not hasattr(mlp, 'gate'):
                pruning_info[layer_idx] = []
                continue
        except (AttributeError, IndexError):
            pruning_info[layer_idx] = []
            continue

        # Generate random experts to prune
        all_expert_indices = list(range(num_experts))
        experts_to_prune = random.sample(all_expert_indices, n_prune)
        experts_to_prune.sort()

        # Prune
        prune_glm5_fused_experts(mlp, experts_to_prune, num_experts)
        pruning_info[layer_idx] = experts_to_prune

    print("=" * 70)
    print("Pruning complete!")

    return pruning_info


def main():
    parser = argparse.ArgumentParser(description="Test GLM-5 pruning functionality")
    parser.add_argument("--model-path", type=str, default="/home/admin/yyf/ckpts/GLM-5-FP8",
                        help="Path to GLM-5 checkpoint")
    parser.add_argument("--output-dir", type=str, default="/home/admin/yyf/ckpts/GLM-5-FP8-pruned-test",
                        help="Output directory for pruned model")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--min-ratio", type=float, default=0.1, help="Minimum compression ratio")
    parser.add_argument("--max-ratio", type=float, default=0.5, help="Maximum compression ratio")
    parser.add_argument("--test-only", action="store_true", help="Only test, don't save")
    args = parser.parse_args()

    print("=" * 70)
    print("GLM-5 Layerwise Pruning Test")
    print("=" * 70)
    print(f"Model path: {args.model_path}")
    print(f"Output dir: {args.output_dir}")
    print(f"Seed: {args.seed}")

    # Load config
    print("\nLoading model config...")
    config = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)

    num_layers = config.num_hidden_layers
    num_experts = config.n_routed_experts

    # Determine sparse layers
    if hasattr(config, 'mlp_layer_types'):
        sparse_layer_indices = [i for i, t in enumerate(config.mlp_layer_types) if t == 'sparse']
    else:
        first_k_dense = getattr(config, 'first_k_dense_replace', 0)
        sparse_layer_indices = list(range(first_k_dense, num_layers))

    print(f"Num layers: {num_layers}")
    print(f"Num experts per layer: {num_experts}")
    print(f"Sparse (MoE) layers: {len(sparse_layer_indices)}")

    # Generate sparsity ratios
    print("\nGenerating layerwise sparsity ratios...")
    sparsity_ratios = generate_random_layerwise_sparsity(
        sparse_layer_indices=sparse_layer_indices,
        num_layers=num_layers,
        min_ratio=args.min_ratio,
        max_ratio=args.max_ratio,
        seed=args.seed,
    )

    # Load model
    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

    print("\nLoading model (this may take a few minutes)...")
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            local_files_only=True,
        )
    except Exception:
        print("Trying with float16...")
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            device_map="auto",
            torch_dtype=torch.float16,
            trust_remote_code=True,
            local_files_only=True,
        )
    print(f"Model loaded: {model.__class__.__name__}")

    # Apply pruning
    pruning_info = prune_model_layerwise(
        model=model,
        sparsity_ratios=sparsity_ratios,
        num_experts=num_experts,
        sparse_layer_indices=sparse_layer_indices,
        seed=args.seed,
    )

    # Test forward pass
    print("\nTesting forward pass...")
    test_prompt = "Hello, how are you today?"
    inputs = tokenizer(test_prompt, return_tensors="pt")
    if hasattr(model, 'hf_device_map'):
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        print(f"Forward pass successful! Output shape: {outputs.logits.shape}")

    if not args.test_only:
        # Save model
        print(f"\nSaving pruned model to {args.output_dir}...")
        os.makedirs(args.output_dir, exist_ok=True)

        # Save pruning info
        pruning_info_serializable = {
            "model_type": "GLM-5 (GlmMoeDsa)",
            "original_num_experts": num_experts,
            "sparse_layer_indices": sparse_layer_indices,
            "num_layers": num_layers,
            "seed": args.seed,
            "sparsity_ratios": {str(k): round(v, 4) for k, v in sparsity_ratios.items()},
            "pruning_info": {str(k): v for k, v in pruning_info.items()},
        }
        with open(os.path.join(args.output_dir, "pruning_info.json"), "w") as f:
            json.dump(pruning_info_serializable, f, indent=2)

        tokenizer.save_pretrained(args.output_dir)
        model.save_pretrained(args.output_dir, safe_serialization=True)

        # Copy modeling file if exists
        modeling_file = Path(args.model_path) / "modeling_glm_moe_dsa.py"
        if modeling_file.exists():
            import shutil
            shutil.copy2(modeling_file, Path(args.output_dir) / "modeling_glm_moe_dsa.py")

        print("Model saved!")

    # Summary
    print("\n" + "=" * 70)
    print("PRUNING SUMMARY")
    print("=" * 70)
    total_possible = len(sparse_layer_indices) * num_experts
    total_pruned = sum(len(pruning_info.get(i, [])) for i in sparse_layer_indices)
    print(f"Model: GLM-5 (GlmMoeDsa)")
    print(f"Sparse layers: {len(sparse_layer_indices)}")
    print(f"Experts per layer: {num_experts}")
    print(f"Total experts: {total_possible:,}")
    print(f"Pruned: {total_pruned:,}")
    print(f"Retained: {total_possible - total_pruned:,}")
    print(f"Compression: {total_pruned / total_possible:.2%}")
    print("=" * 70)


if __name__ == "__main__":
    main()
