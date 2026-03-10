from __future__ import annotations
import time
import logging
import dataclasses
import pathlib
import time
from typing import Any
import gc
import yaml
import json
import math

import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, HfArgumentParser

from accelerate.utils import set_seed
from accelerate.hooks import remove_hook_from_module


from spare.main import record_activations, smoke_test, create_results_directory
from spare.args import (
    ReapArgs,
    ModelArgs,
    EvalArgs,
    PruneArgs,
    ObserverArgs,
    DatasetArgs,
    ClusterArgs,
)
from spare.data import DATASET_REGISTRY
from spare.cluster import (
    get_penalty_vector,
    hierarchical_clustering,
    dynamic_frequency_penalized_clustering,
)
from spare.model_util import get_moe, assert_merge, MODEL_ATTRS, patched_model_map, get_super_expert_indices
from spare.eval import run_evaluate
import shutil

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def compute_layer_importance(
    observer_data: dict,
    allocation_method: str,
) -> dict[int, float]:
    """
    Compute layer importance scores based on observer data.
    Higher score = more important layer = fewer experts should be pruned.
    
    Returns a dict mapping layer_idx -> importance_score (normalized 0-1).
    """
    layer_importance = {}
    
    for layer_idx, layer_data in observer_data.items():
        if allocation_method == "entropy":
            # Use expert probability distribution entropy
            # Higher entropy = more uniform usage = more important
            expert_proba = layer_data.get("expert_proba")
            if expert_proba is None:
                expert_proba = layer_data["expert_frequency"] / layer_data["total_tokens"]
            # Compute entropy: -sum(p * log(p))
            # Add small epsilon to avoid log(0)
            epsilon = 1e-10
            entropy = -torch.sum(expert_proba * torch.log(expert_proba + epsilon)).item()
            # Normalize by max entropy (uniform distribution)
            num_experts = len(expert_proba)
            max_entropy = math.log(num_experts)
            layer_importance[layer_idx] = entropy / max_entropy if max_entropy > 0 else 0.0
            
        elif allocation_method == "frequency_variance":
            # Lower variance = more uniform = more important
            expert_proba = layer_data.get("expert_proba")
            if expert_proba is None:
                expert_proba = layer_data["expert_frequency"] / layer_data["total_tokens"]
            variance = torch.var(expert_proba).item()
            # Invert and normalize (lower variance = higher importance)
            max_var = 1.0 / len(expert_proba)  # Approx max variance for normalized distribution
            layer_importance[layer_idx] = 1.0 - (variance / max_var if max_var > 0 else 0.0)
            
        elif allocation_method == "activation_magnitude":
            # Use sum of expert activation norms (EAN) as proxy for layer activity
            ean_sum = layer_data.get("ean_sum")
            if ean_sum is not None:
                layer_importance[layer_idx] = ean_sum.sum().item()
            else:
                # Fallback to frequency-based
                layer_importance[layer_idx] = layer_data["expert_frequency"].sum().item()
                
        elif allocation_method == "manual":
            # Will be handled separately
            layer_importance[layer_idx] = 0.5  # Placeholder
            
        else:
            raise ValueError(f"Unknown layerwise allocation method: {allocation_method}")
    
    # Normalize importance scores to [0, 1]
    if allocation_method != "manual":
        values = list(layer_importance.values())
        min_val, max_val = min(values), max(values)
        if max_val > min_val:
            for layer_idx in layer_importance:
                layer_importance[layer_idx] = (layer_importance[layer_idx] - min_val) / (max_val - min_val)
        else:
            # All layers have same importance
            for layer_idx in layer_importance:
                layer_importance[layer_idx] = 0.5
    
    return layer_importance


def compute_layerwise_compression_ratios(
    observer_data: dict,
    global_compression_ratio: float,
    allocation_method: str,
    min_compression: float,
    max_compression: float,
    manual_allocation_file: str | None = None,
) -> dict[int, int]:
    """
    Compute per-layer number of experts to prune.
    
    Args:
        observer_data: Dictionary containing observer data per layer
        global_compression_ratio: Target overall compression ratio
        allocation_method: Method to determine layer importance
        min_compression: Minimum compression ratio for any layer
        max_compression: Maximum compression ratio for any layer
        manual_allocation_file: Path to JSON file with manual allocation
        
    Returns:
        Dict mapping layer_idx -> number of experts to prune in that layer
    """
    num_layers = len(observer_data)
    first_layer = next(iter(observer_data))
    total_experts_per_layer = len(observer_data[first_layer]["expert_frequency"])
    total_experts = num_layers * total_experts_per_layer
    target_total_pruned = int(total_experts * global_compression_ratio)
    
    logger.info(f"Computing layerwise sparsity allocation for {num_layers} layers")
    logger.info(f"Total experts: {total_experts}, target to prune: {target_total_pruned}")
    
    if allocation_method == "manual":
        # Load manual allocation from file
        if manual_allocation_file is None:
            raise ValueError("manual_allocation_file must be provided when using 'manual' allocation method")
        with open(manual_allocation_file, 'r') as f:
            manual_ratios = json.load(f)
        layer_compression_ratios = {int(k): v for k, v in manual_ratios.items()}
    else:
        # Compute layer importance
        layer_importance = compute_layer_importance(observer_data, allocation_method)
        
        # Map importance to compression ratios
        # Higher importance -> lower compression ratio (keep more experts)
        # Lower importance -> higher compression ratio (prune more experts)
        layer_compression_ratios = {}
        for layer_idx, importance in layer_importance.items():
            # Invert importance: high importance -> low compression
            # Linear interpolation between max_compression (low importance) and min_compression (high importance)
            compression = max_compression - importance * (max_compression - min_compression)
            layer_compression_ratios[layer_idx] = compression
    
    # Compute experts to prune per layer
    layerwise_n_prune = {}
    total_pruned = 0
    for layer_idx in sorted(layer_compression_ratios.keys()):
        n_prune = int(total_experts_per_layer * layer_compression_ratios[layer_idx])
        # Ensure we don't prune all experts
        n_prune = min(n_prune, total_experts_per_layer - 1)
        n_prune = max(n_prune, 0)  # Ensure non-negative
        layerwise_n_prune[layer_idx] = n_prune
        total_pruned += n_prune
    
    # Adjust to match target total if needed (due to rounding)
    diff = target_total_pruned - total_pruned
    if diff != 0:
        # Sort layers by current compression ratio
        sorted_layers = sorted(
            layerwise_n_prune.keys(),
            key=lambda x: layerwise_n_prune[x] / total_experts_per_layer,
            reverse=(diff > 0)  # If we need more pruning, sort descending
        )
        # Distribute the difference
        for layer_idx in sorted_layers:
            if diff == 0:
                break
            if diff > 0 and layerwise_n_prune[layer_idx] < total_experts_per_layer - 1:
                layerwise_n_prune[layer_idx] += 1
                diff -= 1
            elif diff < 0 and layerwise_n_prune[layer_idx] > 0:
                layerwise_n_prune[layer_idx] -= 1
                diff += 1
    
    # Log the allocation
    logger.info("Layerwise sparsity allocation:")
    for layer_idx in sorted(layerwise_n_prune.keys()):
        n_prune = layerwise_n_prune[layer_idx]
        compression = n_prune / total_experts_per_layer
        logger.info(f"  Layer {layer_idx}: prune {n_prune}/{total_experts_per_layer} experts ({compression:.2%})")
    
    actual_total_pruned = sum(layerwise_n_prune.values())
    actual_compression = actual_total_pruned / total_experts
    logger.info(f"Actual total pruned: {actual_total_pruned}/{total_experts} ({actual_compression:.2%})")
    
    return layerwise_n_prune


def dump_args_to_yaml(
    pruned_model_dir: pathlib.Path,
    reap_args: ReapArgs,
    ds_args: DatasetArgs,
    obs_args: ObserverArgs,
    model_args: ModelArgs,
    eval_args: EvalArgs,
    prune_args: PruneArgs,
    cluster_args: ClusterArgs,
):
    """Dump all arguments to a YAML file."""
    all_args = {
        "reap_args": dataclasses.asdict(reap_args),
        "ds_args": dataclasses.asdict(ds_args),
        "obs_args": dataclasses.asdict(obs_args),
        "model_args": dataclasses.asdict(model_args),
        "eval_args": dataclasses.asdict(eval_args),
        "prune_args": dataclasses.asdict(prune_args),
        "cluster_args": dataclasses.asdict(cluster_args),
    }

    def convert_paths_to_str(data):
        if isinstance(data, dict):
            return {k: convert_paths_to_str(v) for k, v in data.items()}
        elif isinstance(data, list):
            return [convert_paths_to_str(i) for i in data]
        elif isinstance(data, pathlib.Path):
            return str(data)
        else:
            return data

    serializable_args = convert_paths_to_str(all_args)

    output_path = pruned_model_dir / "reap_args.yaml"
    with open(output_path, "w") as f:
        yaml.dump(serializable_args, f, default_flow_style=False)
    logger.info(f"All arguments saved to {output_path}")


def prune(
    observer_data,
    model,
    tokenizer,
    reap_args,
    prune_args,
    n_experts_to_prune,
    pruned_model_dir,
    layerwise_n_prune: dict[int, int] | None = None,
):
    """
    Prune the model based on the observer data and clustering.
    
    Args:
        observer_data: Dictionary containing observer data per layer
        model: The model to prune
        tokenizer: Tokenizer for the model
        reap_args: REAP arguments
        prune_args: Prune arguments
        n_experts_to_prune: Global number of experts to prune (used if layerwise_n_prune is None)
        pruned_model_dir: Directory to save pruned model
        layerwise_n_prune: Optional dict mapping layer_idx -> number of experts to prune for that layer
    """
    model_attrs = MODEL_ATTRS[model.__class__.__name__]

    for layer in observer_data:
        if "expert_proba" not in observer_data[layer]:
            # Calculate expert probabilities if not already present
            observer_data[layer]["expert_proba"] = (
                observer_data[layer]["expert_frequency"]
                / observer_data[layer]["total_tokens"]
            )

    if prune_args.perserve_super_experts or prune_args.perserve_outliers:
        super_expert_idx = get_super_expert_indices(observer_data, include_last_layers=prune_args.perserve_outliers)
        metrics = [
            "expert_proba",
            "ean_sum",
            "ean_mean",
            "weighted_expert_frequency_sum",
            "weighted_ean_sum",
            "reap",
            "reap_l2",
            "weighted_ean_sum_l2",
        ]
        for layer in observer_data:
            super_experts_in_layer = super_expert_idx[super_expert_idx[:, 0] == layer][:, 1]
            if len(super_experts_in_layer) > 0:
                for metric in metrics:
                    if metric in observer_data[layer]:
                        observer_data[layer][metric][super_experts_in_layer] = float("inf")

    for layer in tqdm(observer_data, "Pruning layers..."):
        num_experts = observer_data[layer]["expert_frequency"].shape[0]
        
        # Determine number of experts to prune for this layer
        if layerwise_n_prune is not None:
            layer_n_prune = layerwise_n_prune.get(layer, n_experts_to_prune)
        else:
            layer_n_prune = n_experts_to_prune
        
        # Skip if no experts to prune for this layer
        if layer_n_prune <= 0:
            logger.info(f"Layer {layer}: skipping pruning (keeping all {num_experts} experts)")
            continue
        
        # Ensure we don't prune more experts than available
        layer_n_prune = min(layer_n_prune, num_experts - 1)
        
        if prune_args.prune_method == "ean_ca":
            ean = torch.zeros(num_experts, device=model.device, dtype=torch.float32)
            for i in range(num_experts):
                ean[i] = torch.linalg.norm(
                    observer_data[layer]["routed_characteristic_activation"][i], dim=-1
                ).sum()
            _, experts_to_prune = torch.topk(ean, layer_n_prune, largest=False)
        else:
            prune_method = prune_args.prune_method
            if prune_method == "frequency":
                prune_method = "expert_frequency"
            saliency_data = observer_data[layer].get(prune_method)
            if saliency_data is None:
                raise ValueError(
                    f"Prune method {prune_args.prune_method} not found in observer data for layer {layer}. "
                    f"Available keys: {list(observer_data[layer].keys())}"
                )
            _, experts_to_prune = torch.topk(
                saliency_data, layer_n_prune, largest=False
            )

        retained_expert_indicies = [
            i for i in range(num_experts) if i not in experts_to_prune
        ]
        # prune experts
        moe = get_moe(model, layer)
        if not model_attrs["fused"]:
            all_experts = getattr(moe, model_attrs["experts"])
            retained_experts = [all_experts[i] for i in retained_expert_indicies]
            retained_experts = torch.nn.ModuleList(retained_experts)
            setattr(moe, model_attrs["experts"], retained_experts)
            if model.__class__.__name__.lower() == "Ernie4_5_MoEForCausalLM".lower():
                # transformers version >=4.54
                # prune expert score correction bias too
                moe.moe_statics.e_score_correction_bias.data = (
                    moe.moe_statics.e_score_correction_bias.data[
                        :, retained_expert_indicies
                    ]
                )

            # prune router
            router = getattr(moe, model_attrs["router"])
            router.weight.data = router.weight.data[retained_expert_indicies, :]
            if getattr(router, "bias", None):
                router.bias.data = router.bias.data[retained_expert_indicies]
            router.out_features = len(retained_expert_indicies)
            if hasattr(router, "e_score_correction_bias"):
                router.e_score_correction_bias.data = (
                    router.e_score_correction_bias.data[retained_expert_indicies]
                )
            setattr(moe, model_attrs["router"], router)
        else:
            # Handle fused experts (Llama-4, GLM-5, etc.)
            is_glm5 = model_attrs.get("fused_expert_type") == "glm5"
            
            if is_glm5:
                # GLM-5 (GlmMoeDsa) specific pruning
                # experts container has gate_up_proj and down_proj as 3D tensors
                # Shape: gate_up_proj (num_experts, 2*intermediate_dim, hidden_dim)
                #        down_proj (num_experts, hidden_dim, intermediate_dim)
                expert_container = getattr(moe, model_attrs["experts"])
                
                # Prune the 3D expert tensors
                expert_container.gate_up_proj.data = expert_container.gate_up_proj.data[
                    retained_expert_indicies
                ]
                expert_container.down_proj.data = expert_container.down_proj.data[
                    retained_expert_indicies
                ]
                
                # Update num_experts in the container
                expert_container.num_experts = len(retained_expert_indicies)
                
                # Also handle scale_inv tensors if they exist (for FP8)
                if hasattr(expert_container, "gate_up_proj_scale_inv"):
                    expert_container.gate_up_proj_scale_inv = expert_container.gate_up_proj_scale_inv[
                        retained_expert_indicies
                    ]
                if hasattr(expert_container, "down_proj_scale_inv"):
                    expert_container.down_proj_scale_inv = expert_container.down_proj_scale_inv[
                        retained_expert_indicies
                    ]
                
                # Update MoE config attributes
                moe.n_routed_experts = len(retained_expert_indicies)
                
                # Prune router (GLM-5 uses moe.gate, not moe.router)
                router = getattr(moe, model_attrs["router"])
                router.weight.data = router.weight.data[retained_expert_indicies, :]
                router.out_features = len(retained_expert_indicies)
                if hasattr(router, "e_score_correction_bias"):
                    router.e_score_correction_bias.data = (
                        router.e_score_correction_bias.data[retained_expert_indicies]
                    )
                if hasattr(router, "n_routed_experts"):
                    router.n_routed_experts = len(retained_expert_indicies)
            else:
                # Standard fused experts (Llama-4 style)
                moe.experts.gate_up_proj.data = moe.experts.gate_up_proj[
                    retained_expert_indicies
                ]
                moe.experts.down_proj.data = moe.experts.down_proj[retained_expert_indicies]
                moe.num_experts = len(retained_expert_indicies)
                moe.router.weight.data = moe.router.weight.data[retained_expert_indicies]
                moe.router.out_features = len(retained_expert_indicies)
                if hasattr(moe.router, "num_experts"):  # transformers >= 4.54+
                    moe.router.num_experts = len(retained_expert_indicies)

    # patch config and dump
    logger.info("Saving pruned model...")
    retained_experts = len(retained_expert_indicies)
    setattr(model.config, model_attrs["num_experts"], retained_experts)
    if model.__class__.__name__ == "Ernie4_5_MoeForCausalLM":  # remote-code verson
        model.config.moe_capacity = [
            retained_experts,
            retained_experts,
            retained_experts,
        ]

    pruned_model_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()
    model.save_pretrained(pruned_model_dir)
    end = time.time()
    logger.info(
        f"Pruned model saved to {pruned_model_dir} in {end - start:.2f} seconds"
    )
    return pruned_model_dir


def get_pruned_model_dir(
    results_dir,
    n_experts_to_prune: str,
    total_experts: int,
    prune_args,
    seed: int,
    renorm: bool,
    layerwise: bool = False,
) -> pathlib.Path:
    compression_ratio_str = f"{(n_experts_to_prune / total_experts):.2f}"
    pruned_model_name = f"{prune_args.prune_method}"
    if prune_args.perserve_super_experts:
        pruned_model_name += "-perserve_super"
    elif prune_args.perserve_outliers:
        pruned_model_name += "-perserve_outlier"
    if renorm:
        pruned_model_name += f"-renorm_{str(renorm).lower()}"
    if layerwise:
        pruned_model_name += f"-layerwise_{prune_args.layerwise_allocation_method}"
    pruned_model_name += f"-seed_{seed}"
    pruned_model_name += f"-{compression_ratio_str}"
    pruned_model_dir = results_dir / "pruned_models" / pruned_model_name
    logger.info(f"Using seed {seed}, pruned model dir: {pruned_model_dir}")
    return pruned_model_dir


def save_layerwise_allocation(
    pruned_model_dir: pathlib.Path,
    layerwise_n_prune: dict[int, int],
    observer_data: dict,
):
    """Save layerwise allocation info to a JSON file."""
    first_layer = next(iter(observer_data))
    total_experts_per_layer = len(observer_data[first_layer]["expert_frequency"])
    
    allocation_info = {
        "layerwise_n_prune": {str(k): v for k, v in layerwise_n_prune.items()},
        "layerwise_compression_ratio": {
            str(k): v / total_experts_per_layer 
            for k, v in layerwise_n_prune.items()
        },
        "total_experts_per_layer": total_experts_per_layer,
    }
    
    output_path = pruned_model_dir / "layerwise_allocation.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(allocation_info, f, indent=2)
    logger.info(f"Layerwise allocation saved to {output_path}")


def _patch_glm5_moe_forward():
    """Patch GlmMoeDsaMoE.forward to return (hidden_states, router_logits) tuple.
    Required for the observer hook which expects len(output) >= 2.
    """
    try:
        from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import GlmMoeDsaMoE
    except ImportError:
        return  # model not installed, skip

    def patched_forward(self, hidden_states):
        residuals = hidden_states
        orig_shape = hidden_states.shape
        router_logits = self.gate(hidden_states)
        topk_indices, topk_weights = self.route_tokens_to_experts(router_logits)
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        hidden_states = self.experts(hidden_states, topk_indices, topk_weights).view(*orig_shape)
        hidden_states = hidden_states + self.shared_experts(residuals)
        return hidden_states, router_logits  # tuple for observer hook

    GlmMoeDsaMoE.forward = patched_forward
    logger.info("Patched GlmMoeDsaMoE.forward to return (hidden_states, router_logits) tuple.")


def main():
    parser = HfArgumentParser(
        (
            ReapArgs,
            DatasetArgs,
            ObserverArgs,
            ModelArgs,
            EvalArgs,
            PruneArgs,
            ClusterArgs,
        )
    )
    reap_args, ds_args, obs_args, model_args, eval_args, prune_args, cluster_args = (
        parser.parse_args_into_dataclasses()
    )
    if prune_args.perserve_super_experts and prune_args.perserve_outliers:
        raise ValueError("Only one of perserve_super_experts or perserve_outliers can be set to True.")
    set_seed(reap_args.seed)
    results_dir = create_results_directory(model_args.model_name, ds_args.dataset_name)

    # patch GLM-5 MoE forward if applicable
    _patch_glm5_moe_forward()

    # get local patched model if req'd
    model_name = patched_model_map(model_args.model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    # load model
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        torch_dtype="auto",
        trust_remote_code=True,
        local_files_only=True,
    )
    # record activations or load previously recorded activations
    logger.info(
        f"Running observer to collect activation data for model {model_args.model_name} on dataset {ds_args.dataset_name}."
    )
    observer_data = record_activations(
        model,
        tokenizer,
        reap_args,
        model_args,
        ds_args,
        obs_args,
        results_dir,
    )
    if reap_args.run_observer_only:
        logger.info(
            "Observer run completed. Exiting after collecting activation data since "
            "`run_observer_only` is set to True."
        )
        return

    # pruning
    logger.info("Start of pruning")
    
    # Calculate total experts info
    num_layers = len(observer_data)
    first_layer = next(iter(observer_data))
    experts_per_layer = len(observer_data[first_layer]["expert_frequency"])
    total_experts = num_layers * experts_per_layer
    
    # Determine layerwise pruning allocation
    layerwise_n_prune = None
    
    if prune_args.use_layerwise_sparsity:
        # Use layerwise sparsity allocation
        if cluster_args.compression_ratio is None:
            raise ValueError(
                "compression_ratio must be set when using layerwise sparsity allocation."
            )
        logger.info(f"Using layerwise sparsity allocation with method: {prune_args.layerwise_allocation_method}")
        layerwise_n_prune = compute_layerwise_compression_ratios(
            observer_data=observer_data,
            global_compression_ratio=cluster_args.compression_ratio,
            allocation_method=prune_args.layerwise_allocation_method,
            min_compression=prune_args.min_layer_compression,
            max_compression=prune_args.max_layer_compression,
            manual_allocation_file=prune_args.layerwise_sparsity_file,
        )
        # For model directory naming, use average compression
        avg_n_prune = sum(layerwise_n_prune.values()) // num_layers
        n_experts_to_prune = avg_n_prune
    else:
        # Use uniform sparsity (original behavior)
        n_experts_to_prune = prune_args.n_experts_to_prune
        if n_experts_to_prune is None:
            if cluster_args.compression_ratio is None:
                raise ValueError(
                    "Either n_experts_to_prune or compression_ratio must be set for pruning."
                )
            else:
                # Calculate n_experts_to_prune from compression_ratio
                n_experts_to_prune = int(experts_per_layer * cluster_args.compression_ratio)
                logger.info(
                    f"Calculated n_experts to prune: {n_experts_to_prune} from compression_ratio: {cluster_args.compression_ratio}"
                )

    pruned_model_dir = get_pruned_model_dir(
        results_dir, n_experts_to_prune, experts_per_layer, prune_args, reap_args.seed, 
        obs_args.renormalize_router_weights, layerwise=prune_args.use_layerwise_sparsity
    )
    
    if (
        pruned_model_dir.exists()
        and list(pruned_model_dir.glob("*.safetensors"))
        and not prune_args.overwrite_pruned_model
    ):
        logger.info(
            f"Pruned model directory {pruned_model_dir} already exists and contains pruned model files. "
            "Skipping pruning step."
        )
    else:
        if prune_args.use_layerwise_sparsity:
            logger.info(f"Pruning model with layerwise sparsity allocation...")
        else:
            logger.info(f"Pruning model to {experts_per_layer - n_experts_to_prune} experts per layer...")
        prune(
            observer_data,
            model,
            tokenizer,
            reap_args,
            prune_args,
            n_experts_to_prune,
            pruned_model_dir,
            layerwise_n_prune=layerwise_n_prune,
        )
        logger.info("pruning completed.")
        
        # Save layerwise allocation info
        if prune_args.use_layerwise_sparsity and layerwise_n_prune is not None:
            save_layerwise_allocation(pruned_model_dir, layerwise_n_prune, observer_data)

        # smoke test
        if reap_args.smoke_test:
            logger.info("Running smoke test on the merged model...")
            try:
                smoke_test(model, tokenizer)
            except Exception as e:
                logger.error(f"Smoke test failed: {e}")
                pass

        tokenizer.save_pretrained(pruned_model_dir)
        if model_name == "artifacts/models/GLM-4.5-Air":
            # move modelling file
            source_file = pathlib.Path(model_name) / "modeling_glm4_moe.py"
            target_file = pruned_model_dir / "modeling_glm4_moe.py"
            if source_file.exists():
                shutil.copy2(source_file, target_file)
                logger.info(f"Copied modeling_glm4_moe.py to {pruned_model_dir}")
            else:
                raise RuntimeError(
                    f"Source file {source_file} does not exist. Cannot copy to {target_file}."
                )

        logger.info("Pruning completed.")

        dump_args_to_yaml(
            pruned_model_dir,
            reap_args,
            ds_args,
            obs_args,
            model_args,
            eval_args,
            prune_args,
            cluster_args,
        )

    # eval
    if reap_args.do_eval:
        remove_hook_from_module(model, recurse=True)
        model.to("cpu")
        del model
        del observer_data
        torch.cuda.empty_cache()
        gc.collect()
        model_args.model_name = pruned_model_dir
        run_evaluate(model_args, pruned_model_dir / "eval", eval_args, reap_args.seed)


if __name__ == "__main__":
    main()
