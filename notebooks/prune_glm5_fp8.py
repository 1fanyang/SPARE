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

GENERATION_CONFIG_NAME = "generation_config.json"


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

def prune_glm5_fused_experts(
    moe_module: nn.Module,
    experts_to_prune,
    num_original_experts: int,
    verbose: bool = True,
) -> None:
    """
    Prune specified experts from a GLM-5 MoE layer (in-place).

    experts_to_prune: list[int] indices to remove
    """
    experts_to_prune = set(int(x) for x in experts_to_prune)
    retained_expert_indices = [i for i in range(num_original_experts) if i not in experts_to_prune]
    num_retained = len(retained_expert_indices)

    if verbose:
        print(f"    Retaining {num_retained}/{num_original_experts} experts")

    # sanity: K <= num_retained
    top_k = None
    if hasattr(moe_module, "config") and hasattr(moe_module.config, "num_experts_per_tok"):
        top_k = int(moe_module.config.num_experts_per_tok)
    elif hasattr(moe_module, "num_experts_per_tok"):
        top_k = int(moe_module.num_experts_per_tok)
    if top_k is not None and num_retained < top_k:
        raise ValueError(f"num_retained ({num_retained}) < top_k ({top_k}). "
                         f"Prune fewer experts or also reduce num_experts_per_tok.")

    expert_container = moe_module.experts
    idx_cpu = torch.as_tensor(retained_expert_indices, dtype=torch.long, device="cpu")

    # ---- gate_up_proj
    t = expert_container.gate_up_proj
    original_shape = tuple(t.shape)
    idx = idx_cpu if t.device.type == "cpu" else idx_cpu.to(t.device)
    expert_container.gate_up_proj = nn.Parameter(_index_select_dim0_safe(t, idx), requires_grad=False)
    if verbose:
        print(f"    gate_up_proj: {original_shape} -> {tuple(expert_container.gate_up_proj.shape)}")

    # ---- down_proj
    t = expert_container.down_proj
    original_shape = tuple(t.shape)
    idx = idx_cpu if t.device.type == "cpu" else idx_cpu.to(t.device)
    expert_container.down_proj = nn.Parameter(_index_select_dim0_safe(t, idx), requires_grad=False)
    if verbose:
        print(f"    down_proj: {original_shape} -> {tuple(expert_container.down_proj.shape)}")
    
    # ---- scales (fp32 typically)
    if hasattr(expert_container, "gate_up_proj_scale_inv"):
        t = expert_container.gate_up_proj_scale_inv
        original_shape = tuple(t.shape)
        idx = idx_cpu if t.device.type == "cpu" else idx_cpu.to(t.device)
        expert_container.gate_up_proj_scale_inv = nn.Parameter(t.index_select(0, idx).contiguous(), requires_grad=False)
        if verbose:
            print(f"    gate_up_proj_scale_inv: {original_shape} -> {tuple(expert_container.gate_up_proj_scale_inv.shape)}")

    if hasattr(expert_container, "down_proj_scale_inv"):
        t = expert_container.down_proj_scale_inv
        original_shape = tuple(t.shape)
        idx = idx_cpu if t.device.type == "cpu" else idx_cpu.to(t.device)
        expert_container.down_proj_scale_inv = nn.Parameter(t.index_select(0, idx).contiguous(), requires_grad=False)
        if verbose:
            print(f"    down_proj_scale_inv: {original_shape} -> {tuple(expert_container.down_proj_scale_inv.shape)}")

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
        router.e_score_correction_bias = nn.Parameter(b.index_select(0, idx).contiguous(), requires_grad=False)

    if hasattr(router, "out_features"):
        router.out_features = num_retained
    if hasattr(router, "n_routed_experts"):
        router.n_routed_experts = num_retained

    if hasattr(moe_module, "n_routed_experts"):
        moe_module.n_routed_experts = num_retained
    if hasattr(moe_module, "config") and hasattr(moe_module.config, "n_routed_experts"):
        moe_module.config.n_routed_experts = num_retained

    if verbose:
        print(f"    Router updated: {w_original} -> {tuple(router.weight.shape)}  (E {num_original_experts} -> {num_retained})")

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

# ===== 1) 对整个模型裁剪：输入“裁掉的专家数”，每层一致 =====
def prune_glm5_model_experts_by_count(
    model: nn.Module,
    prune_experts: int,
    *,
    strategy: str = "tail",   # "tail"：裁掉尾部专家；"head"：裁掉头部专家
    verbose: bool = True,
) -> nn.Module:
    """
    In-place prune all GlmMoeDsaMoE layers in a GLM-5 model.

    Args:
        model: HF Transformers loaded GLM-5 model
        prune_experts: number of experts to prune PER MoE layer (each layer consistent)
        strategy: "tail" or "head"
    Returns:
        model (same reference, pruned in-place)
    """
    if prune_experts < 0:
        raise ValueError("prune_experts must be >= 0")

    # find first MoE layer to infer E
    moe_layers = [m for m in model.modules() if m.__class__.__name__ == "GlmMoeDsaMoE"]
    if len(moe_layers) == 0:
        raise RuntimeError("No GlmMoeDsaMoE layers found in model.")

    # infer original E from first layer
    first = moe_layers[0]
    if not hasattr(first, "experts") or not hasattr(first.experts, "gate_up_proj"):
        raise RuntimeError("Unexpected MoE layer structure: missing experts.gate_up_proj")
    
    E = int(first.experts.gate_up_proj.shape[0])
    if E <= 0:
        raise RuntimeError(f"Invalid expert count inferred: {E}")

    if prune_experts == 0:
        if verbose:
            print(f"[prune] prune_experts=0, nothing to do. E={E}, layers={len(moe_layers)}")
        return model

    if prune_experts >= E:
        raise ValueError(f"prune_experts ({prune_experts}) must be < original E ({E}).")

    E2 = E - prune_experts

    # check top_k constraint using first layer (assume consistent)
    top_k = None
    if hasattr(first, "config") and hasattr(first.config, "num_experts_per_tok"):
        top_k = int(first.config.num_experts_per_tok)
    elif hasattr(first, "num_experts_per_tok"):
        top_k = int(first.num_experts_per_tok)
    if top_k is not None and E2 < top_k:
        raise ValueError(f"After pruning, E'={E2} < top_k={top_k}. "
                         f"Prune fewer or also reduce num_experts_per_tok.")

    # build experts_to_prune list deterministically (layer-consistent)
    if strategy == "tail":
        experts_to_prune = list(range(E2, E))   # prune last prune_experts
    elif strategy == "head":
        experts_to_prune = list(range(0, prune_experts))
    else:
        raise ValueError("strategy must be 'tail' or 'head'")

    if verbose:
        print(f"[prune] MoE layers: {len(moe_layers)}")
        print(f"[prune] Original E={E}, prune={prune_experts}, retained E'={E2}, strategy={strategy}")

    # prune all MoE layers
    for li, moe in enumerate(moe_layers):
        # some models keep a shared config object; still safe to set per-layer
        if verbose:
            print(f"[prune] Layer {li+1}/{len(moe_layers)}")
        prune_glm5_fused_experts(
            moe_module=moe,
            experts_to_prune=experts_to_prune,
            num_original_experts=E,
            verbose=verbose,
        )
    # update global config if present
    if hasattr(model, "config") and hasattr(model.config, "n_routed_experts"):
        model.config.n_routed_experts = E2

    return model


import os, json
from contextlib import contextmanager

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