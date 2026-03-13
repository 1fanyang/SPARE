from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any, Optional
import gc
from functools import reduce

import torch
import torch.nn as nn
import torch.nn.functional as F
import re
from dataclasses import dataclass
import logging
import pathlib
from functools import reduce

from spare.metrics import (
    ttm_online,
    get_routed_characteristic_activation,
    ca_dist_online,
    OnlineStatsTracker,
    get_distance_fn,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BaseTransformerObserverHookConfig:
    state_attr_name: str = "hook_state"
    hook_attr_name: str = "hooks"
    module_name_to_hook_regex: Optional[str] = None
    module_class_name_to_hook_regex: Optional[nn.Module] = None


class BaseTransformerObserver(ABC):
    def __init__(
        self,
        model,
        hook_config: Optional[BaseTransformerObserverHookConfig] = None,
    ):
        self.model = model
        self.hook_config = hook_config
        self.hooks = []
        self.state: dict[Any, Any] = {}
        self._hook_model()
        logger.info(
            "%s initialized for %s.",
            self.__class__.__name__,
            self.model.__class__.__name__,
        )

    @abstractmethod
    def _hook_factory(self, module: nn.Module, layer_number: int) -> callable:
        """
        Factory method to create a hook function for the given module.
        This method should be implemented by subclasses to define how the
        hook function should behave.
        """
        raise NotImplementedError("Subclasses must implement _hook_factory method.")

    def report_state(self) -> dict[str, Any]:
        """
        Method to report the current state of the observer. Can be overridden to inject
        custom behaviours.
        """
        return self.state

    def close_hooks(self):
        """Close all hooks registered to the model."""
        self.reset()  # Reset the state before closing hooks
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
        logger.debug("All hooks closed for %s.", self.model.__class__.__name__)

    def reset(self):
        """Reset the observer state."""
        del self.state
        gc.collect()
        self.state = {}
        logger.debug("Observer state reset for %s.", self.model.__class__.__name__)

    def save_state(self, file_path: str | pathlib.Path):
        self._move_state_tensors_to_cpu()
        if isinstance(file_path, str):
            file_path = pathlib.Path(file_path)
        if not file_path.parent.exists():
            file_path.parent.mkdir(parents=True, exist_ok=True)
        state_dict = self.report_state()
        with open(file_path, "wb") as f:
            torch.save(state_dict, f)
        logger.info("State saved to %s", file_path)

    def _move_state_tensors_to_cpu(self):
        """
        Move all tensors in the state dictionary to CPU.
        This is useful before saving the state to avoid GPU memory issues.
        """
        for layer_number, layer_state in self.state.items():
            for key, value in layer_state.items():
                if isinstance(value, torch.Tensor):
                    self.state[layer_number][key] = value.cpu()

    def _validate_hook_config(self):
        if self.hook_config is None:
            return
        if (
            self.hook_config.module_name_to_hook_regex is None
            and self.hook_config.module_class_name_to_hook_regex is None
        ):
            raise ValueError(
                "At least one of 'module_n`ame_to_hook_regex' or "
                "'module_type_to_hook_regex' must be provided in the hook config."
            )
        if (
            self.hook_config.module_name_to_hook_regex is not None
            and self.hook_config.module_class_name_to_hook_regex is not None
        ):
            logger.warning(
                "Both 'module_name_to_hook_regex' and 'module_type_to_hook_regex' are "
                "provided. Both conditions must be satisfied to hook the module."
            )

    def _hook_model(self):
        for name, module in self.model.named_modules():
            hook_module = False
            if (
                self.hook_config.module_name_to_hook_regex
                and re.search(self.hook_config.module_name_to_hook_regex, name)
            ) or (
                self.hook_config.module_class_name_to_hook_regex
                and module.__class__.__name__
                == self.hook_config.module_class_name_to_hook_regex
            ):
                hook_module = True
            if hook_module:
                layer_number = int(re.search(r"\d+", name).group(0))
                hook_fn = self._hook_factory(module, layer_number)
                hook = module.register_forward_hook(hook_fn)
                self.hooks.append(hook)
                logger.info("Hooked module: %s at layer %d", name, layer_number)
        if len(self.hooks) == 0:
            raise ValueError(
                "No modules matched the provided hook configuration. "
                "Check your hook configuration settings."
            )

    @classmethod
    def _get_registry_for_cls(cls) -> dict[str, type[BaseTransformerObserver]]:
        """Helper to get the registry from the specific class 'cls'."""
        if not hasattr(cls, "_architecture_registry") or not isinstance(
            cls._architecture_registry, dict
        ):
            raise AttributeError(
                f"Class {cls.__name__} must define its own "
                "`_architecture_registry: dict[str, type] = {{}}` "
                f"to use the common registration/creation methods."
            )
        return cls._architecture_registry

    @classmethod
    def register_implementation(cls, *arch_names: str):
        """
        Class method decorator to register a concrete observer implementation.
        'cls' is the class on which this decorator's factory is called (e.g.,
        MoEExpertObserver) 'sub_cls' is the class being decorated
        (e.g., Llama4MoEExpertObserver).
        """

        def decorator(sub_cls: type[BaseTransformerObserver]):
            registry = cls._get_registry_for_cls()

            for name in arch_names:
                if name in registry:
                    raise RuntimeError(
                        f"Architecture {name} already registered with "
                        f"{registry[name].__name__} for {cls.__name__}."
                    )
                registry[name] = sub_cls
            return sub_cls

        return decorator

    @classmethod
    def create_from_registry(
        cls,
        model: nn.Module,
        hook_config: Optional[BaseTransformerObserverHookConfig] = None,
        return_rank_0_only: bool = True,
        **kwargs: Any,
    ) -> BaseTransformerObserver:
        registry = cls._get_registry_for_cls()
        model_cls_name = model.__class__.__name__

        specific_observer_cls = registry.get(model_cls_name)

        if specific_observer_cls:
            return specific_observer_cls(
                model,
                hook_config=hook_config,
                return_rank_0_only=return_rank_0_only,
                **kwargs,
            )
        else:
            raise ValueError(
                "Unsupported architecture for "
                f"{cls.__name__}: {model_cls_name}. "
                "Registered architectures in "
                f"{cls.__name__}._architecture_registry: "
                f"{list(registry.keys())}"
            )


# --- MoE Transformer Observer ---------------------------------------------------------


@dataclass
class MoETransformerObserverConfig(BaseTransformerObserverHookConfig):
    num_experts_attr_name: str = "num_experts"
    top_k_attr_name: str = "top_k"
    fused_experts: bool = False
    distance_measure: str = "angular"
    renormalize_router_weights: bool = False
    record_pruning_metrics_only: bool = False


class MoETransformerObserver(BaseTransformerObserver):
    """MoE Transformer Observer for all methods including both pruning and merging."""

    def report_state(self) -> dict[str, Any]:
        """
        Method to report the current state of the observer. Can be overridden to inject
        custom behaviours.
        """
        return {
            layer_num: {
                k: v.mean if isinstance(v, OnlineStatsTracker) else v
                for k, v in layer_state.items()
            }
            for layer_num, layer_state in self.state.items()
        }

    def _initialize_state(self, output: torch.Tensor, num_experts: int):
        # get device and shape info
        # output_hidden_states = output[0]
        output_hidden_states = output[0] if isinstance(output, (tuple, list)) else output

        device = "cpu"
        hidden_dim = output_hidden_states.shape[-1]
        layer_state = {}

        # unnormalized states (counts)
        layer_state["total_tokens"] = torch.tensor(0, device=device, dtype=torch.long)
        layer_state["expert_frequency"] = torch.zeros(
            num_experts, device=device, dtype=torch.long
        )
        layer_state["pairwise_expert_frequency"] = torch.zeros(
            num_experts, num_experts, dtype=torch.long, device=device
        )

        if not self.hook_config.record_pruning_metrics_only:
            # per routed token normalized states
            layer_state["ttm_similarity_matrix"] = OnlineStatsTracker(
                shape=(num_experts, num_experts),
                count_shape=(num_experts, num_experts),
                device=device,
                dtype=torch.float32,
            )
            layer_state["routed_characteristic_activation"] = OnlineStatsTracker(
                shape=(num_experts, hidden_dim),
                count_shape=(num_experts, hidden_dim),
                device=device,
                dtype=torch.float32,
            )
            # HC-SMoE
            layer_state["characteristic_activation"] = OnlineStatsTracker(
                shape=(num_experts, hidden_dim),
                count_shape=1,
                device=device,
                dtype=torch.float32,
            )
            # SubMoE
            layer_state["online_characteristic_activation_dist"] = OnlineStatsTracker(
                shape=(num_experts, num_experts),
                count_shape=1,
                device=device,
                dtype=torch.float32,
            )
            # per total token normalized states -> MC-SMoE
            layer_state["router_logit_similiarity"] = OnlineStatsTracker(
                shape=(num_experts, num_experts),
                count_shape=1,
                device=device,
                dtype=torch.float32,
            )

        # Expert Activation Norm
        layer_state["ean_sum"] = torch.zeros(
            (num_experts,), device=device, dtype=torch.float64, requires_grad=False
        )
        layer_state["weighted_ean_sum"] = torch.zeros(
            (num_experts,), device=device, dtype=torch.float64, requires_grad=False
        )
        layer_state["ean_mean"] = OnlineStatsTracker(
            shape=(num_experts,),
            count_shape=(num_experts,),
            device=device,
            dtype=torch.float32,
        )
        layer_state["reap"] = OnlineStatsTracker(
            shape=(num_experts,),
            count_shape=(num_experts,),
            device=device,
            dtype=torch.float32,
        )

        # Weighted frequency
        layer_state["weighted_expert_frequency_sum"] = torch.zeros(
            (num_experts,), device=device, dtype=torch.float64, requires_grad=False
        )

        # super experts
        layer_state["max_activations"] = torch.zeros(
            (num_experts,), device=device, dtype=torch.float32, requires_grad=False
        )

        # Layer-level information metrics (per-layer scalars)
        layer_state["router_entropy"] = OnlineStatsTracker(
            shape=(1,), count_shape=1, device=device, dtype=torch.float32,
        )
        layer_state["topk_entropy"] = OnlineStatsTracker(
            shape=(1,), count_shape=1, device=device, dtype=torch.float32,
        )
        layer_state["layer_io_cosine_sim"] = OnlineStatsTracker(
            shape=(1,), count_shape=1, device=device, dtype=torch.float32,
        )

        return layer_state
    
    def _find_module_name(self, target_module: nn.Module) -> str:
        for name, mod in self.model.named_modules():
            if mod is target_module:
                return name
        raise RuntimeError(f"Could not find module name for {target_module.__class__.__name__}")


    def _load_from_weights_map(self, owner_module: nn.Module, local_key: str, device: torch.device):
        """
        Load a real tensor from accelerate offload weights_map.

        owner_module:
            the module that actually owns the offloaded tensor, e.g. module.experts
        local_key:
            the parameter name relative to owner_module, e.g.
            'gate_up_proj', 'down_proj', 'gate_up_proj_scale_inv', ...
        """
        hook = getattr(owner_module, "_hf_hook", None)
        weights_map = getattr(hook, "weights_map", None) if hook is not None else None
        if weights_map is None:
            raise RuntimeError(
                f"No weights_map found on owner module {self._find_module_name(owner_module)} "
                f"({owner_module.__class__.__name__})."
            )

        owner_name = self._find_module_name(owner_module)

        # Your dump shows accelerate stores full prefixed keys
        candidate_keys = [
            f"{owner_name}.{local_key}",
            local_key,
        ]

        for key in candidate_keys:
            try:
                t = weights_map[key]
                if t.device != device:
                    t = t.to(device, non_blocking=True)
                return t
            except Exception:
                pass

        raise RuntimeError(
            f"Could not find tensor for local_key={local_key} on owner "
            f"{owner_name}. Tried keys: {candidate_keys}"
        )


    def _get_glm5_expert_tensors(self, experts_container: nn.Module, device: torch.device):        
        """
        Return the packed GLM5 expert tensors, loading from accelerate weights_map if needed.
        """
        if experts_container.gate_up_proj.device.type != "meta":
            gate_up_all = experts_container.gate_up_proj
            gate_up_scale_all = experts_container.gate_up_proj_scale_inv
            down_all = experts_container.down_proj
            down_scale_all = experts_container.down_proj_scale_inv

            if gate_up_all.device != device:
                gate_up_all = gate_up_all.to(device, non_blocking=True)
            if gate_up_scale_all.device != device:
                gate_up_scale_all = gate_up_scale_all.to(device, non_blocking=True)
            if down_all.device != device:
                down_all = down_all.to(device, non_blocking=True)
            if down_scale_all.device != device:
                down_scale_all = down_scale_all.to(device, non_blocking=True)

            return gate_up_all, gate_up_scale_all, down_all, down_scale_all

        # meta -> fetch real tensors from accelerate offload map
        gate_up_all = self._load_from_weights_map(experts_container, "gate_up_proj", device)
        gate_up_scale_all = self._load_from_weights_map(experts_container, "gate_up_proj_scale_inv", device)
        down_all = self._load_from_weights_map(experts_container, "down_proj", device)
        down_scale_all = self._load_from_weights_map(experts_container, "down_proj_scale_inv", device)
        return gate_up_all, gate_up_scale_all, down_all, down_scale_all

    def _hook_factory(self, module: nn.Module, layer_number: int) -> callable:
        distance_fn = get_distance_fn("cosine") # always use cosine for online dist. metrics
        num_experts = reduce(
            getattr, self.hook_config.num_experts_attr_name.split("."), module
        )
        top_k = reduce(getattr, self.hook_config.top_k_attr_name.split("."), module)
        if num_experts is None or top_k is None:
            raise ValueError(
                f"Module {module.__class__.__name__} at layer {layer_number} "
                "does not have expected 'num_experts' or 'top_k' attributes. Check "
                "HookConfig settings."
            )
        

        @torch.no_grad()
        def _hook_fn(module, args, output):
            # if not len(output) >= 2:
            #     raise ValueError(
            #         f"Expected output of module {module.__class__.__name__} at layer "
            #         f"{layer_number} to be a tuple of at least length 2, got {len(output)}."
            #     )
            input = args[0]  # (batch_size, seq_len, hidden_dim)
            device = input.device

            # GLM5 / GlmMoeDsaMoE returns a tensor, not a tuple
            if self.hook_config.fused_experts and module.__class__.__name__ == "GlmMoeDsaMoE":
                pass
            else:
                if not isinstance(output, (tuple, list)) or len(output) < 2:
                    raise ValueError(
                        f"Expected output of module {module.__class__.__name__} at layer "
                        f"{layer_number} to be a tuple/list of at least length 2, got type={type(output)}."
                    )

            if layer_number not in self.state:
                self.state[layer_number] = self._initialize_state(output, num_experts)
            batch_size, sequence_length, hidden_dim = input.shape
            flat_input = input.view(-1, hidden_dim)  # total_seq_len, hidden
            # activations = torch.zeros((num_experts, *flat_input.shape), device=device)
            activations = None

            if self.hook_config.fused_experts:
                if module.__class__.__name__ == "GlmMoeDsaMoE":
                    # GLM5-style fused FP8 experts:
                    # do NOT rely on patched forward outputs; compute router info here
                    router_logits = module.gate(input)  # [batch, seq, num_experts] or [tokens, num_experts]
                    router_logits_flat = router_logits.view(-1, num_experts)

                    # use model-native routing instead of manual softmax/topk reconstruction
                    selected_experts, selected_weights = module.route_tokens_to_experts(router_logits)
                    selected_experts = selected_experts.view(-1, top_k).to(device)
                    selected_weights = selected_weights.view(-1, top_k).to(device)

                    experts_container = module.experts

                    # only materialize full activations tensor if merge metrics are needed
                    if not self.hook_config.record_pruning_metrics_only:
                        activations = torch.zeros((num_experts, *flat_input.shape), device=device)
                        for expert_idx in range(num_experts):
                            topk_pos, token_idx = torch.where(selected_experts == expert_idx)
                            if token_idx.numel() == 0:
                                continue

                            current_state = flat_input[token_idx]

                            # IMPORTANT: use the model's FP8 linear helper
                            gate_up = experts_container.linear(
                                current_state,
                                experts_container.gate_up_proj[expert_idx],
                                experts_container.gate_up_proj_scale_inv[expert_idx],
                            )
                            gate, up = gate_up.chunk(2, dim=-1)

                            current_hidden = experts_container.linear(
                                F.silu(gate) * up,
                                experts_container.down_proj[expert_idx],
                                experts_container.down_proj_scale_inv[expert_idx],
                            )
                            activations[expert_idx, token_idx, :] = current_hidden.to(device)
                    else:
                        activations = None

                elif output[1].shape[0] == num_experts:
                    # Llama4-style: router_scores shape is (num_experts, total_tokens)
                    _, router_scores = output
                    router_logits = module.router(flat_input)  # (total_tokens, num_experts)
                    _, selected_experts = torch.topk(router_logits, top_k, dim=-1)
                    selected_experts = selected_experts.to(device)
                    router_indices = (
                        torch.arange(batch_size * sequence_length, device=device)
                        .view(1, -1)
                        .expand(router_scores.size(0), -1)
                    )
                    router_indices = router_indices.reshape(-1, 1).expand(-1, hidden_dim)
                    routed_in = torch.gather(
                        input=flat_input,
                        dim=0,
                        index=router_indices,
                    ).to(device)
                    routed_out = module.experts(routed_in)
                    activations = routed_out.view(num_experts, *flat_input.shape)

                else:
                    raise NotImplementedError(
                        f"Unsupported fused_experts module: {module.__class__.__name__}"
                    )
            
                # if output[1].shape[0] == num_experts:
                #     # Llama4-style: router_scores shape is (num_experts, total_tokens)
                #     _, router_scores = output
                #     router_logits = module.router(flat_input)  # (total_tokens, num_experts)
                #     _, selected_experts = torch.topk(router_logits, top_k, dim=-1)
                #     selected_experts = selected_experts.to(device)
                #     router_indices = (
                #         torch.arange(batch_size * sequence_length, device=device)
                #         .view(1, -1)
                #         .expand(router_scores.size(0), -1)
                #     )
                #     router_indices = router_indices.reshape(-1, 1).expand(-1, hidden_dim)
                #     routed_in = torch.gather(
                #         input=flat_input,
                #         dim=0,
                #         index=router_indices,
                #     ).to(device)
                #     # we do not apply router_scores
                #     # record unweighted activations for all experts
                #     routed_out = module.experts(routed_in)
                #     activations = routed_out.view(num_experts, *flat_input.shape)
                # else:
                #     # GLM-5-style: router_logits shape is (total_tokens, num_experts)
                #     import torch.nn.functional as F
                #     _, router_logits = output
                #     router_logits_flat = router_logits.view(-1, num_experts)
                #     _, selected_experts = torch.topk(router_logits_flat, top_k, dim=-1)
                #     selected_experts = selected_experts.to(device)
                #     experts_container = module.experts
                #     for expert_idx in range(num_experts):
                #         gate_up_w = experts_container.gate_up_proj[expert_idx]
                #         down_w = experts_container.down_proj[expert_idx]
                #         if hasattr(experts_container, "gate_up_proj_scale_inv"):
                #             scale = experts_container.gate_up_proj_scale_inv[expert_idx]
                #             gate_up_w = gate_up_w.to(torch.bfloat16) * scale
                #         if hasattr(experts_container, "down_proj_scale_inv"):
                #             scale = experts_container.down_proj_scale_inv[expert_idx]
                #             down_w = down_w.to(torch.bfloat16) * scale
                #         gate_up_out = F.linear(flat_input.to(gate_up_w.dtype), gate_up_w)
                #         gate, up = gate_up_out.chunk(2, dim=-1)
                #         activations[expert_idx] = F.linear(
                #             F.silu(gate) * up, down_w
                #         ).to(device)

            else:  # loop based MoE execution
                # ernie returns combined_output, combine_weights, router_loss, gate_logits
                *_, router_logits = output  # (total_tokens, num_experts)
                _, selected_experts = torch.topk(router_logits, top_k, dim=-1)
                # selected_experts = selected_experts.to(device)
                for idx, expert in enumerate(module.experts):
                    activations[idx] = expert(flat_input).to(
                        device
                    )  # (num_experts, total_seq_len, hidden_dim)

            # del flat_input
            num_tokens = batch_size * sequence_length
            num_tokens = torch.tensor(num_tokens, device="cpu", dtype=torch.long)

            # --- PRUNE/MERGE SALIENCY CRITERIA --------------------------------
            # expert frequency
            expert_frequency = torch.bincount(
                selected_experts.view(-1), minlength=num_experts
            ).to(device)
            pairwise_expert_frequency = expert_frequency.unsqueeze(
                0
            ) + expert_frequency.unsqueeze(1)
            pairwise_expert_frequency = pairwise_expert_frequency.to(device)

            self.state[layer_number]["total_tokens"] += num_tokens
            self.state[layer_number]["expert_frequency"] += expert_frequency.to(
                "cpu", torch.long
            )
            self.state[layer_number]["pairwise_expert_frequency"] += (
                pairwise_expert_frequency.to("cpu", torch.long)
            )

            # Merging critera
            if not self.hook_config.record_pruning_metrics_only:
                ttm_similarity_matrix = ttm_online(
                    activations,
                    selected_experts,
                    distance_callable=distance_fn,
                    num_experts=num_experts,
                    pairwise_expert_frequency=pairwise_expert_frequency,
                )

                # ttm_similarity_matrix with pairwise frequency counts
                self.state[layer_number]["ttm_similarity_matrix"].update(
                    ttm_similarity_matrix, pairwise_expert_frequency
                )
                del ttm_similarity_matrix

                routed_characteristic_activation = get_routed_characteristic_activation(
                    activations,
                    selected_experts,
                    expert_frequency,
                    device,
                    hidden_dim,
                    num_experts,
                )

                # routed_characteristic_activation with expert frequency counts
                expert_freq_expanded = expert_frequency.unsqueeze(-1).expand(
                    (-1, hidden_dim)
                )
                self.state[layer_number]["routed_characteristic_activation"].update(
                    routed_characteristic_activation, expert_freq_expanded
                )
                del expert_freq_expanded, routed_characteristic_activation

                online_characteristic_activation_dist = ca_dist_online(
                    activations,
                    distance_callable=distance_fn,
                ).to(device="cpu")

                # online_characteristic_activation_dist with expert frequency counts
                self.state[layer_number]["online_characteristic_activation_dist"].update(
                    online_characteristic_activation_dist, num_tokens
                )
                del online_characteristic_activation_dist

                # router logit similarity -> must align with distance_fn shape expectations
                # dim 0 "batch" dim, dims 1,2 expert pairwise, dim 3 token logits
                router_logit_sim = (
                    distance_fn(
                        router_logits.permute(1, 0).view(
                            1, num_experts, 1, -1
                        ),  # 1, num_experts, 1, logits
                        router_logits.permute(1, 0).view(
                            1, 1, num_experts, -1
                        ),  # 1, 1, num_experts, logits
                    )
                    .squeeze()
                    .to(device="cpu")
                )  # yields (num_experts, num_experts)

                # router_logit_similarity with total tokens count
                self.state[layer_number]["router_logit_similiarity"].update(
                    router_logit_sim, num_tokens
                )
                del router_logit_sim

                # characteristic_activation with total tokens count
                self.state[layer_number]["characteristic_activation"].update(
                    activations.mean(dim=1), num_tokens
                )

            # Pruning criteria
            ean_sum = torch.zeros(num_experts, device=device, dtype=torch.float64)
            ean_mean = torch.zeros(num_experts, device=device, dtype=torch.float32)
            weighted_ean_sum = torch.zeros(
                num_experts, device=device, dtype=torch.float64
            )
            reap = torch.zeros(
                num_experts, device=device, dtype=torch.float32
            )
            weighted_expert_frequency_sum = torch.zeros(
                num_experts, device=device, dtype=torch.float64
            )
            # routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float).to(
            #     device
            # )  # tok, num_experts
            # prior_max_activations = self.state[layer_number]["max_activations"]
            # # renormalize
            # if self.hook_config.renormalize_router_weights:
            #     topk_weights = torch.gather(
            #         routing_weights,
            #         1,
            #         selected_experts,
            #     )  # (total_tokens, top_k)
            #     routing_weights = routing_weights / topk_weights.sum(
            #         dim=-1, keepdim=True
            #     )
            #     routing_weights = torch.clamp(
            #         routing_weights, min=torch.finfo(routing_weights.dtype).eps
            #     )
            #     # routing_weights = routing_weights.to(device)
            prior_max_activations = self.state[layer_number]["max_activations"]

            if self.hook_config.fused_experts and module.__class__.__name__ == "GlmMoeDsaMoE":
                # GLM5 path: selected_weights already matches the model's native routing
                routing_weights = None
            else:
                routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float).to(device)

                if self.hook_config.renormalize_router_weights:
                    topk_weights = torch.gather(
                        routing_weights,
                        1,
                        selected_experts,
                    )  # (total_tokens, top_k)
                    routing_weights = routing_weights / topk_weights.sum(
                        dim=-1, keepdim=True
                    )
                    routing_weights = torch.clamp(
                        routing_weights, min=torch.finfo(routing_weights.dtype).eps
                    )

            # for i in range(num_experts):
            #     active_mask = (selected_experts == i).any(dim=-1).to(device)
            #     if not active_mask.any():
            #         continue
            #     active_router_weights = routing_weights[active_mask, i]
            #     ean_norm = torch.linalg.norm(activations[i, active_mask, :], dim=-1)
            #     ean_sum[i] = ean_norm.sum().to(device)
            #     ean_mean[i] = ean_norm.mean().to(device)
            #     weighted_expert_frequency_sum[i] = active_router_weights.sum().to(
            #         device
            #     )
            #     weighted_ean_sum[i] = (
            #         (ean_norm * active_router_weights).sum().to(device)
            #     )
            #     reap[i] = (
            #         (ean_norm * active_router_weights).mean().to(device)
            #     )

            #     # super experts
            #     selected_activations = activations[i, active_mask, :]
            #     selected_activations_max = selected_activations.max().to(device="cpu")
            #     if selected_activations_max > prior_max_activations[i]:
            #         self.state[layer_number]["max_activations"][i] = (
            #             selected_activations_max
            #         )
            #         prior_max_activations[i] = selected_activations_max
            for i in range(num_experts):
                if self.hook_config.fused_experts and module.__class__.__name__ == "GlmMoeDsaMoE":
                    # topk_pos, token_idx = torch.where(selected_experts == i)
                    token_idx, topk_pos = torch.where(selected_experts == i)
                    assert selected_experts.shape == selected_weights.shape
                    assert selected_experts.shape[1] == top_k
                    if token_idx.numel() == 0:
                        continue
                    assert token_idx.max().item() < selected_weights.shape[0]
                    assert topk_pos.max().item() < selected_weights.shape[1]

                    if token_idx.numel() == 0:
                        continue

                    # current_state = flat_input[token_idx]
                    # experts_container = module.experts

                    # gate_up = experts_container.linear(
                    #     current_state,
                    #     experts_container.gate_up_proj[i],
                    #     experts_container.gate_up_proj_scale_inv[i],
                    # )
                    # gate, up = gate_up.chunk(2, dim=-1)

                    # current_hidden = experts_container.linear(
                    #     F.silu(gate) * up,
                    #     experts_container.down_proj[i],
                    #     experts_container.down_proj_scale_inv[i],
                    # )


                    # current_state = flat_input[token_idx].contiguous()
                    # experts_container = module.experts

                    # gate_up_w = experts_container.gate_up_proj[i]
                    # gate_up_s = experts_container.gate_up_proj_scale_inv[i]
                    # down_w = experts_container.down_proj[i]
                    # down_s = experts_container.down_proj_scale_inv[i]

                    # print(
                    #     f"[layer {layer_number} expert {i}] "
                    #     f"current_state.device={current_state.device}, "
                    #     f"gate_up_w.device={experts_container.gate_up_proj[i].device}, "
                    #     f"gate_up_s.device={experts_container.gate_up_proj_scale_inv[i].device}, "
                    #     f"down_w.device={experts_container.down_proj[i].device}, "
                    #     f"down_s.device={experts_container.down_proj_scale_inv[i].device}"
                    # )

                    # # accelerate / offload 下，hook 执行时这些 tensor 可能已经回到 CPU
                    # if gate_up_w.device != current_state.device:
                    #     gate_up_w = gate_up_w.to(current_state.device, non_blocking=True)
                    # if gate_up_s.device != current_state.device:
                    #     gate_up_s = gate_up_s.to(current_state.device, non_blocking=True)
                    # if down_w.device != current_state.device:
                    #     down_w = down_w.to(current_state.device, non_blocking=True)
                    # if down_s.device != current_state.device:
                    #     down_s = down_s.to(current_state.device, non_blocking=True)
                    
                    current_state = flat_input[token_idx].contiguous()
                    experts_container = module.experts

                    # load packed expert tensors once, including meta/offload case
                    if "glm5_gate_up_all" not in locals():
                        glm5_gate_up_all, glm5_gate_up_scale_all, glm5_down_all, glm5_down_scale_all = \
                            self._get_glm5_expert_tensors(experts_container, current_state.device)
                    gate_up_w = glm5_gate_up_all[i]
                    gate_up_s = glm5_gate_up_scale_all[i]
                    down_w = glm5_down_all[i]
                    down_s = glm5_down_scale_all[i]


                    gate_up = experts_container.linear(
                        current_state,
                        gate_up_w,
                        gate_up_s,
                    )
                    gate, up = gate_up.chunk(2, dim=-1)

                    current_hidden = experts_container.linear(
                        F.silu(gate) * up,
                        down_w,
                        down_s,
                    )

                    active_router_weights = selected_weights[token_idx, topk_pos].to(current_hidden.dtype)
                    ean_norm = torch.linalg.norm(current_hidden, dim=-1)

                    ean_sum[i] = ean_norm.sum().to(device)
                    ean_mean[i] = ean_norm.mean().to(device)
                    weighted_expert_frequency_sum[i] = active_router_weights.sum().to(device)
                    weighted_ean_sum[i] = (ean_norm * active_router_weights).sum().to(device)
                    reap[i] = (ean_norm * active_router_weights).mean().to(device)

                    selected_activations_max = current_hidden.max().to(device="cpu")
                    if selected_activations_max > prior_max_activations[i]:
                        self.state[layer_number]["max_activations"][i] = selected_activations_max
                        prior_max_activations[i] = selected_activations_max


                else:
                    active_mask = (selected_experts == i).any(dim=-1).to(device)
                    if not active_mask.any():
                        continue

                    active_router_weights = routing_weights[active_mask, i]
                    ean_norm = torch.linalg.norm(activations[i, active_mask, :], dim=-1)

                    ean_sum[i] = ean_norm.sum().to(device)
                    ean_mean[i] = ean_norm.mean().to(device)
                    weighted_expert_frequency_sum[i] = active_router_weights.sum().to(device)
                    weighted_ean_sum[i] = (ean_norm * active_router_weights).sum().to(device)
                    reap[i] = (ean_norm * active_router_weights).mean().to(device)

                    selected_activations = activations[i, active_mask, :]
                    selected_activations_max = selected_activations.max().to(device="cpu")
                    if selected_activations_max > prior_max_activations[i]:
                        self.state[layer_number]["max_activations"][i] = selected_activations_max
                        prior_max_activations[i] = selected_activations_max
            # ean
            self.state[layer_number]["ean_sum"] += ean_sum.to(device="cpu")
            self.state[layer_number]["ean_mean"].update(ean_mean, expert_frequency)
            self.state[layer_number]["weighted_ean_sum"] += weighted_ean_sum.to(
                device="cpu"
            )
            if reap.sum() == 0:
                print("debug")
            self.state[layer_number]["reap"].update(
                reap, expert_frequency
            )

            # weighted_expert_frequency_sum

            self.state[layer_number]["weighted_expert_frequency_sum"] += (
                weighted_expert_frequency_sum.to(device="cpu")
            )

            # --- Layer-level information metrics ---
            EPS = torch.finfo(torch.float32).eps

            # Unified: get full routing probability distribution [T, N]
            if routing_weights is None:
                # GLM5: routing_weights was not computed; recompute from router_logits_flat
                full_probs = F.softmax(router_logits_flat.float(), dim=-1)
                topk_probs = torch.gather(full_probs, 1, selected_experts)   # [T, K]
            else:
                full_probs = routing_weights.float()                          # already softmax [T, N]
                topk_probs = torch.gather(full_probs, 1, selected_experts)   # [T, K]

            # 1. router_entropy: Shannon entropy of full routing distribution, averaged over tokens
            r_entropy = -(full_probs * torch.log(full_probs + EPS)).sum(dim=-1)  # [T]
            router_entropy_val = r_entropy.mean().unsqueeze(0).to("cpu")          # (1,)
            self.state[layer_number]["router_entropy"].update(router_entropy_val, num_tokens)

            # 2. topk_entropy: entropy of re-normalized top-k routing weights
            topk_probs_norm = topk_probs / (topk_probs.sum(dim=-1, keepdim=True) + EPS)  # [T, K]
            tk_entropy = -(topk_probs_norm * torch.log(topk_probs_norm + EPS)).sum(dim=-1)  # [T]
            topk_entropy_val = tk_entropy.mean().unsqueeze(0).to("cpu")                     # (1,)
            self.state[layer_number]["topk_entropy"].update(topk_entropy_val, num_tokens)

            # 3. layer_io_cosine_sim: cosine similarity between layer input and
            #    output hidden states *after* residual connection (input + MoE(input))
            output_hidden = output[0] if isinstance(output, (tuple, list)) else output
            output_with_residual = (flat_input + output_hidden.view(-1, hidden_dim)).float()
            cos_sim = F.cosine_similarity(flat_input.float(), output_with_residual, dim=-1)  # [T]
            io_cos_sim_val = cos_sim.mean().unsqueeze(0).to("cpu")                            # (1,)
            self.state[layer_number]["layer_io_cosine_sim"].update(io_cos_sim_val, num_tokens)

            # --- CLEAN UP -------------------------------------------------------------
            for name in [
                "glm5_gate_up_all",
                "glm5_gate_up_scale_all",
                "glm5_down_all",
                "glm5_down_scale_all",
            ]:
                if name in locals():
                    del locals()[name]

            del (
                activations,
                flat_input,
                selected_experts,
                router_logits,
                expert_frequency,
                pairwise_expert_frequency,
                prior_max_activations,
            )
            gc.collect()

        return _hook_fn


# --- Concrete Config Implementations ----


@dataclass
class Qwen3MoEObserverHookConfig(MoETransformerObserverConfig):
    module_class_name_to_hook_regex: Optional[str] = "Qwen3MoeSparseMoeBlock"


@dataclass
class Llama4MoEObserverHookConfig(MoETransformerObserverConfig):
    module_class_name_to_hook_regex: Optional[str] = "Llama4TextMoe"
    fused_experts: bool = True  # Llama4 uses fused experts


@dataclass
class MixtralMoEObserverHookConfig(MoETransformerObserverConfig):
    module_class_name_to_hook_regex: Optional[str] = "MixtralSparseMoeBlock"


@dataclass
class DeepSeekMoEObserverHookConfig(MoETransformerObserverConfig):
    module_class_name_to_hook_regex: Optional[str] = "DeepseekV2MoE"
    num_experts_attr_name: str = "experts_per_rank"  # only for ep=1!
    top_k_attr_name: str = "num_experts_per_tok"
    fused_experts: bool = False


@dataclass
class Ernie4_5MoEObserverHookConfig(MoETransformerObserverConfig):
    module_class_name_to_hook_regex: Optional[str] = "Ernie4_5_MoeMLP"
    num_experts_attr_name: str = "num_local_experts"
    top_k_attr_name: str = "k"

    # hf in tree implementation below:
    # module_class_name_to_hook_regex: Optional[str] = "Ernie4_5_MoESparseMoeBlock"
    # num_experts_attr_name: str = "num_experts"
    # top_k_attr_name: str = "top_k"
    fused_experts: bool = False


@dataclass
class Glm44MoEObserverHookConfig(MoETransformerObserverConfig):
    module_class_name_to_hook_regex: Optional[str] = "Glm4MoeMoE"
    num_experts_attr_name: str = "config.n_routed_experts"
    top_k_attr_name: str = "config.num_experts_per_tok"
    fused_experts: bool = False


@dataclass
class GlmMoeDsaMoEObserverHookConfig(MoETransformerObserverConfig):
    module_class_name_to_hook_regex: Optional[str] = "GlmMoeDsaMoE"
    num_experts_attr_name: str = "n_routed_experts"   # direct attr on GlmMoeDsaMoE
    top_k_attr_name: str = "top_k"                    # direct attr on GlmMoeDsaMoE
    fused_experts: bool = True


OBSERVER_CONFIG_REGISTRY = {
    "Qwen3MoeForCausalLM": Qwen3MoEObserverHookConfig,
    "NonUniformQwen3MoeForCausalLM": Qwen3MoEObserverHookConfig,
    "Llama4ForCausalLM": Llama4MoEObserverHookConfig,
    "MixtralForCausalLM": MixtralMoEObserverHookConfig,
    "DeepseekV2ForCausalLM": DeepSeekMoEObserverHookConfig,
    "Ernie4_5_MoEForCausalLM": Ernie4_5MoEObserverHookConfig,
    "Ernie4_5_MoeForCausalLM": Ernie4_5MoEObserverHookConfig,
    "Glm4MoeForCausalLM": Glm44MoEObserverHookConfig,
    "GlmMoeDsaForCausalLM": GlmMoeDsaMoEObserverHookConfig,
}
