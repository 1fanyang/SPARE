import os
import sys
import json
import random
import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, List, Optional
from tqdm.notebook import tqdm

import os
import json
from contextlib import contextmanager
from typing import Optional

from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig


print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    print(f"CUDA memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")


MODEL_PATH="/home/admin/yyf/ckpts/GLM-5-FP8"
print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True
)
print(f"Tokenizer loaded. Vocab size: {len(tokenizer)}")

model_glm5 = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        device_map="cpu",
        torch_dtype="auto",  # Use bfloat16 for testing
        trust_remote_code=True,
    )

import torch
observer_file = "/home/admin/yyf/spare/notebooks/observer_glm5_fp8_evol-codealpaca-v1.pt"
observer_file = "/home/admin/yyf/spare/notebooks/observer_glm5_fp8_evol_codealpaca_v1_kernelbench_mix_spare.pt"
observer = torch.load(observer_file)
layer_idx = list(observer.keys())
reap_score = [observer[i]["reap"] for i in layer_idx]
reap_tensor = torch.vstack(reap_score)
sorted_tensor, sorted_indices = torch.sort(reap_tensor, dim=1)

import torch
import torch.nn as nn


# def _index_select_dim0_safe(t: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
#     if t is None:
#         return t
#     return t.index_select(0, idx).contiguous()
# ===== cpu上需要转化成int8 进行裁剪 =====
def _index_select_dim0_safe(t: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """
    Safe dim-0 selection for tensors that might be float8 on CPU.
    - For float8 on CPU: do byte-level slicing via uint8 view.
    - Otherwise: use index_select directly.
    """
    if t.device.type == "cpu" and t.dtype in (
        torch.float8_e4m3fn, torch.float8_e4m3fnuz,
        torch.float8_e5m2, torch.float8_e5m2fnuz,
    ):
        u8 = t.view(torch.uint8)
        u8_sel = u8.index_select(0, idx).contiguous()
        return u8_sel.view(t.dtype)
    else:
        return t.index_select(0, idx).contiguous()


def prune_glm5_fused_experts(
    moe_module: nn.Module,
    experts_to_prune,
    num_original_experts: int,
    verbose: bool = True,
) -> None:
    """
    Prune specified experts from one GLM-5 MoE layer (in-place).

    Args:
        moe_module: one MoE layer module
        experts_to_prune: iterable of expert indices to remove
        num_original_experts: original total expert count of this layer
        verbose: whether to print shape changes
    """
    experts_to_prune = set(int(x) for x in experts_to_prune)
    retained_expert_indices = [i for i in range(num_original_experts) if i not in experts_to_prune]
    num_retained = len(retained_expert_indices)

    if verbose:
        print(f"    Retaining {num_retained}/{num_original_experts} experts")

    # sanity: retained expert count must be >= top_k
    top_k = None
    if hasattr(moe_module, "config") and hasattr(moe_module.config, "num_experts_per_tok"):
        top_k = int(moe_module.config.num_experts_per_tok)
    elif hasattr(moe_module, "num_experts_per_tok"):
        top_k = int(moe_module.num_experts_per_tok)

    if top_k is not None and num_retained < top_k:
        raise ValueError(
            f"num_retained ({num_retained}) < top_k ({top_k}). "
            f"Prune fewer experts or also reduce num_experts_per_tok."
        )

    expert_container = moe_module.experts
    idx_cpu = torch.as_tensor(retained_expert_indices, dtype=torch.long, device="cpu")

    # ---- gate_up_proj
    t = expert_container.gate_up_proj
    original_shape = tuple(t.shape)
    idx = idx_cpu if t.device.type == "cpu" else idx_cpu.to(t.device)
    expert_container.gate_up_proj = nn.Parameter(
        _index_select_dim0_safe(t, idx), requires_grad=False
    )
    if verbose:
        print(f"    gate_up_proj: {original_shape} -> {tuple(expert_container.gate_up_proj.shape)}")

    # ---- down_proj
    t = expert_container.down_proj
    original_shape = tuple(t.shape)
    idx = idx_cpu if t.device.type == "cpu" else idx_cpu.to(t.device)
    expert_container.down_proj = nn.Parameter(
        _index_select_dim0_safe(t, idx), requires_grad=False
    )
    if verbose:
        print(f"    down_proj: {original_shape} -> {tuple(expert_container.down_proj.shape)}")

    # ---- scales
    if hasattr(expert_container, "gate_up_proj_scale_inv"):
        t = expert_container.gate_up_proj_scale_inv
        original_shape = tuple(t.shape)
        idx = idx_cpu if t.device.type == "cpu" else idx_cpu.to(t.device)
        expert_container.gate_up_proj_scale_inv = nn.Parameter(
            t.index_select(0, idx).contiguous(), requires_grad=False
        )
        if verbose:
            print(
                f"    gate_up_proj_scale_inv: {original_shape} -> "
                f"{tuple(expert_container.gate_up_proj_scale_inv.shape)}"
            )

    if hasattr(expert_container, "down_proj_scale_inv"):
        t = expert_container.down_proj_scale_inv
        original_shape = tuple(t.shape)
        idx = idx_cpu if t.device.type == "cpu" else idx_cpu.to(t.device)
        expert_container.down_proj_scale_inv = nn.Parameter(
            t.index_select(0, idx).contiguous(), requires_grad=False
        )
        if verbose:
            print(
                f"    down_proj_scale_inv: {original_shape} -> "
                f"{tuple(expert_container.down_proj_scale_inv.shape)}"
            )

    # bookkeeping
    if hasattr(expert_container, "num_experts"):
        expert_container.num_experts = num_retained
    if hasattr(expert_container, "n_routed_experts"):
        expert_container.n_routed_experts = num_retained

    # ---- prune router (gate)
    router = moe_module.gate
    w = router.weight
    w_original = tuple(w.shape)
    idx = idx_cpu if w.device.type == "cpu" else idx_cpu.to(w.device)
    router.weight = nn.Parameter(w.index_select(0, idx).contiguous(), requires_grad=False)

    if hasattr(router, "e_score_correction_bias"):
        b = router.e_score_correction_bias
        idx = idx_cpu if b.device.type == "cpu" else idx_cpu.to(b.device)
        router.e_score_correction_bias = nn.Parameter(
            b.index_select(0, idx).contiguous(), requires_grad=False
        )

    if hasattr(router, "out_features"):
        router.out_features = num_retained
    if hasattr(router, "n_routed_experts"):
        router.n_routed_experts = num_retained

    if hasattr(moe_module, "n_routed_experts"):
        moe_module.n_routed_experts = num_retained
    if hasattr(moe_module, "config") and hasattr(moe_module.config, "n_routed_experts"):
        moe_module.config.n_routed_experts = num_retained

    if verbose:
        print(
            f"    Router updated: {w_original} -> {tuple(router.weight.shape)} "
            f"(E {num_original_experts} -> {num_retained})"
        )


def prune_glm5_fused_experts_by_tensor(
    model: nn.Module,
    prune_tensor: torch.Tensor,
    layer_idx_list,
    pruning_ratio,
    num_original_experts: int = None,
    verbose: bool = True,
) -> None:
    """
    Batch prune multiple GLM-5 MoE layers according to a 2D tensor.

    Pruning rule:
        for row i in prune_tensor,
        prune experts = prune_tensor[i, :k]
        where k = int(pruning_ratio * prune_tensor.shape[1])

    Args:
        model:
            full GLM-5 model
        prune_tensor:
            2D torch tensor, shape [N, E]
            row i stores expert indices ordered by pruning priority for layer layer_idx_list[i]
        layer_idx_list:
            list of target layer indices, len(layer_idx_list) == prune_tensor.shape[0]
        pruning_ratio:
            e.g. 0.5 / 50 / "50%"
        num_original_experts:
            total expert count before pruning.
            If None, infer from prune_tensor.shape[1]
        verbose:
            whether to print logs
    """
    if not isinstance(prune_tensor, torch.Tensor):
        raise TypeError("prune_tensor must be a torch.Tensor")
    if prune_tensor.ndim != 2:
        raise ValueError(f"prune_tensor must be 2D, but got shape={tuple(prune_tensor.shape)}")

    if len(layer_idx_list) != prune_tensor.shape[0]:
        raise ValueError(
            f"len(layer_idx_list) ({len(layer_idx_list)}) must equal prune_tensor.shape[0] "
            f"({prune_tensor.shape[0]})"
        )

    # normalize pruning_ratio
    if isinstance(pruning_ratio, str):
        pruning_ratio = pruning_ratio.strip()
        if pruning_ratio.endswith("%"):
            pruning_ratio = float(pruning_ratio[:-1]) / 100.0
        else:
            pruning_ratio = float(pruning_ratio)

    pruning_ratio = float(pruning_ratio)
    if pruning_ratio > 1.0:
        pruning_ratio = pruning_ratio / 100.0

    if not (0.0 <= pruning_ratio <= 1.0):
        raise ValueError(f"pruning_ratio must be in [0,1] or [0,100], got {pruning_ratio}")

    num_candidates = prune_tensor.shape[1]
    k = int(num_candidates * pruning_ratio)

    if num_original_experts is None:
        num_original_experts = num_candidates

    if num_original_experts != num_candidates:
        raise ValueError(
            f"num_original_experts ({num_original_experts}) != prune_tensor.shape[1] ({num_candidates}). "
            "Current implementation assumes one column per original expert."
        )

    if verbose:
        print(
            f"Start pruning: rows={prune_tensor.shape[0]}, experts/layer={num_candidates}, "
            f"pruning_ratio={pruning_ratio:.4f}, prune_each_layer={k}"
        )

    # adapt this path if your model stores layers elsewhere
    if not hasattr(model, "model") or not hasattr(model.model, "layers"):
        raise AttributeError("Cannot find model.model.layers. Please adapt the layer access path.")

    for row_idx, layer_idx in enumerate(layer_idx_list):
        if not (0 <= layer_idx < len(model.model.layers)):
            raise IndexError(
                f"layer_idx {layer_idx} out of range, total layers={len(model.model.layers)}"
            )

        moe_module = model.model.layers[layer_idx].mlp

        # row i -> first k expert indices are pruned
        experts_to_prune = prune_tensor[row_idx, :k].detach().to("cpu", dtype=torch.long).tolist()

        # remove duplicates while preserving order
        seen = set()
        experts_to_prune = [x for x in experts_to_prune if not (x in seen or seen.add(x))]

        # range check
        for e in experts_to_prune:
            if e < 0 or e >= num_original_experts:
                raise ValueError(
                    f"Invalid expert index {e} at row {row_idx}, layer {layer_idx}, "
                    f"valid range is [0, {num_original_experts - 1}]"
                )

        if verbose:
            print(f"[Layer {layer_idx}] prune {len(experts_to_prune)} experts: {experts_to_prune}")

        prune_glm5_fused_experts(
            moe_module=moe_module,
            experts_to_prune=experts_to_prune,
            num_original_experts=num_original_experts,
            verbose=verbose,
        )

pruned_model_e_128 = prune_glm5_fused_experts_by_tensor(
    model=model_glm5,
    prune_tensor=sorted_indices,          # 2D tensor
    layer_idx_list=layer_idx,      # e.g. [1, 3, 5, 7]
    pruning_ratio=0.5,                  # or 50 / "50%"
    num_original_experts=256,
    verbose=True,
)
GENERATION_CONFIG_NAME = "generation_config.json"

def _strip_non_jsonable(x):
    # 递归剔除 callable / 非 JSONable；generation_config 基本是浅层，但做深一点更稳
    if callable(x):
        return None
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            vv = _strip_non_jsonable(v)
            if vv is not None:
                out[k] = vv
        return out
    if isinstance(x, (list, tuple)):
        out = []
        for v in x:
            vv = _strip_non_jsonable(v)
            if vv is not None:
                out.append(vv)
        return out
    try:
        json.dumps(x)
        return x
    except TypeError:
        return None

@contextmanager
def _patch_generation_config_save_pretrained(gen_cfg):
    if gen_cfg is None or not hasattr(gen_cfg, "save_pretrained"):
        yield
        return

    # 关键：清掉历史残留的“实例属性 save_pretrained”，否则类级 patch 不会生效
    if hasattr(gen_cfg, "__dict__") and "save_pretrained" in gen_cfg.__dict__:
        del gen_cfg.__dict__["save_pretrained"]

    cls = type(gen_cfg)
    orig_save = cls.save_pretrained
    orig_validate = getattr(cls, "validate", None)
    
    def validate_noop(self, **kwargs):
        return

    def save_pretrained_no_validate(self, save_directory, config_file_name=GENERATION_CONFIG_NAME, **kwargs):
        os.makedirs(save_directory, exist_ok=True)
        path = os.path.join(save_directory, config_file_name or GENERATION_CONFIG_NAME)
        d = _strip_non_jsonable(self.to_dict()) or {}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=2, ensure_ascii=False, sort_keys=True)

    try:
        # 双保险：即使哪里仍走到原 save_pretrained，也不会因为 validate 挂
        if orig_validate is not None:
            cls.validate = validate_noop
        cls.save_pretrained = save_pretrained_no_validate
        yield
    finally:
        cls.save_pretrained = orig_save
        if orig_validate is not None:
            cls.validate = orig_validate

def save_pruned_glm5_keep_configs(
    model,
    output_dir: str,
    *,
    tokenizer: Optional[object] = None,
    safe_serialization: bool = True,
    max_shard_size: str = "5GB",
) -> None:
    """
    Save pruned model without modifying any config values (except those already changed by pruning),
    and bypass GenerationConfig strict validation during saving.
    """
    os.makedirs(output_dir, exist_ok=True)
    model.eval()

    with _patch_generation_config_save_pretrained(getattr(model, "generation_config", None)):
        model.save_pretrained(
            output_dir,
            safe_serialization=safe_serialization,
            max_shard_size=max_shard_size,
        )

    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(output_dir)
        
save_pruned_glm5_keep_configs(model_glm5, "/home/admin/yyf/ckpts/GLM-5-FP8-pruned-reap_E128/", tokenizer=tokenizer)