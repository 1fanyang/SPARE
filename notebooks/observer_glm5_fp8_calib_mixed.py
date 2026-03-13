import sys
sys.path.insert(0, "/home/admin/yyf/spare/src")  # ensure spare package is importable

import random
from typing import Any, Dict, List

import torch
from datasets import Dataset, DatasetDict, load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

from spare.observer import MoETransformerObserver, GlmMoeDsaMoEObserverHookConfig


# ── Config ────────────────────────────────────────────────────────────────────
N_SAMPLES_PER_DATASET = 256
MAX_SEQ_LEN = 8192
SEED = 42

OUTPUT_FILE = "observer_glm5_fp8_evol_codealpaca_v1_kernelbench_mix_spare.pt"

DATASET_LOCAL_PATHS = {
    "evol-codealpaca-v1": "/home/admin/yyf/spare/dataset/calib_sets/evol-codealpaca-v1",
    "kernelbench": "/home/admin/yyf/spare/dataset/calib_sets/kernelbench/level1",
}

MODEL_PATH = "/home/admin/yyf/ckpts/GLM-5-FP8"


# ── Helpers ───────────────────────────────────────────────────────────────────
def unwrap_dataset(ds):
    """load_from_disk may return Dataset or DatasetDict; prefer train split."""
    if isinstance(ds, DatasetDict):
        if "train" in ds:
            return ds["train"]
        first_key = list(ds.keys())[0]
        return ds[first_key]
    return ds


def sample_dataset(ds: Dataset, n: int, seed: int) -> Dataset:
    n = min(n, len(ds))
    return ds.shuffle(seed=seed).select(range(n))


def get_first_available(example: Dict[str, Any], candidates: List[str], default: str = "") -> str:
    for k in candidates:
        if k in example and example[k] is not None:
            return str(example[k])
    return default


def build_instruction_answer_text(instruction: str, answer: str, extra_input: str = None) -> str:
    instruction = (instruction or "").strip()
    answer = (answer or "").strip()
    extra_input = (extra_input or "").strip()

    if extra_input:
        instruction_block = f"{instruction}\n\nAdditional Input:\n{extra_input}"
    else:
        instruction_block = instruction

    return (
        "### Instruction:\n"
        f"{instruction_block}\n\n"
        "### Answer:\n"
        f"{answer}"
    )


def format_evol_codealpaca_example(example: Dict[str, Any]) -> str:
    instruction = get_first_available(
        example,
        ["instruction", "prompt", "question", "query"],
        default=""
    )
    extra_input = get_first_available(
        example,
        ["input", "context"],
        default=""
    )
    answer = get_first_available(
        example,
        ["output", "response", "answer", "completion"],
        default=""
    )

    return build_instruction_answer_text(
        instruction=instruction,
        answer=answer,
        extra_input=extra_input,
    )


def format_kernelbench_example(example: Dict[str, Any]) -> str:
    level = example.get("level", "")
    name = example.get("name", "")
    problem_id = example.get("problem_id", "")
    code = str(example.get("code", "")).strip()

    instruction = (
        "Write a correct PyTorch implementation for the following KernelBench task.\n"
        f"Problem name: {name}\n"
        f"Problem id: {problem_id}\n"
        f"Difficulty level: {level}\n"
        "Return the full code implementation."
    )

    return build_instruction_answer_text(
        instruction=instruction,
        answer=code,
        extra_input=None,
    )


def tokenize_texts(
    texts: List[str],
    tokenizer,
    max_seq_len: int,
) -> List[torch.Tensor]:
    samples = []
    for text in texts:
        enc = tokenizer(
            text,
            truncation=True,
            max_length=max_seq_len,
            return_tensors="pt",
            add_special_tokens=True,
        )
        # shape: [1, seq_len]
        input_ids = enc["input_ids"]
        samples.append(input_ids)
    return samples


def interleave_lists(a: List[torch.Tensor], b: List[torch.Tensor]) -> List[torch.Tensor]:
    mixed = []
    max_len = max(len(a), len(b))
    for i in range(max_len):
        if i < len(a):
            mixed.append(a[i])
        if i < len(b):
            mixed.append(b[i])
    return mixed


def infer_input_device(model) -> torch.device:
    """
    Pick the first CUDA device from hf_device_map if present,
    otherwise fall back to the first real parameter device.
    """
    if hasattr(model, "hf_device_map"):
        for _, dev in model.hf_device_map.items():
            if dev in ("cpu", "disk"):
                continue
            if isinstance(dev, int):
                return torch.device(f"cuda:{dev}")
            if isinstance(dev, str) and dev.startswith("cuda"):
                return torch.device(dev)

    for p in model.parameters():
        if p.device.type != "meta":
            return p.device

    return torch.device("cpu")


# ── Seed ──────────────────────────────────────────────────────────────────────
random.seed(SEED)
torch.manual_seed(SEED)


# ── Load tokenizer / model ────────────────────────────────────────────────────
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True,
    local_files_only=True,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True,
    torch_dtype="auto",
    device_map="auto",
    max_memory=(
        {i: "115GiB" for i in range(torch.cuda.device_count())} | {"cpu": "300GiB"}
    ),
    offload_state_dict=True,
    offload_folder="/home/admin/yyf/spare/offload_glm5_fp8",
    low_cpu_mem_usage=True,
    local_files_only=True,
).eval()

print(f"Model class : {model.__class__.__name__}")
print(f"Device map  : {model.hf_device_map}")

input_device = infer_input_device(model)
print(f"Input device: {input_device}")


# ── Load datasets ─────────────────────────────────────────────────────────────
evol_raw = unwrap_dataset(load_from_disk(DATASET_LOCAL_PATHS["evol-codealpaca-v1"]))
kernel_raw = unwrap_dataset(load_from_disk(DATASET_LOCAL_PATHS["kernelbench"]))

print(f"Raw evol-codealpaca-v1: {evol_raw}")
print(f"evol columns          : {evol_raw.column_names}")
print(f"Raw kernelbench       : {kernel_raw}")
print(f"kernelbench columns   : {kernel_raw.column_names}")

evol_ds = sample_dataset(evol_raw, N_SAMPLES_PER_DATASET, seed=SEED)
kernel_ds = sample_dataset(kernel_raw, N_SAMPLES_PER_DATASET, seed=SEED)

evol_texts = [format_evol_codealpaca_example(ex) for ex in evol_ds]
kernel_texts = [format_kernelbench_example(ex) for ex in kernel_ds]

evol_samples = tokenize_texts(evol_texts, tokenizer, MAX_SEQ_LEN)
kernel_samples = tokenize_texts(kernel_texts, tokenizer, MAX_SEQ_LEN)

samples = interleave_lists(evol_samples, kernel_samples)

print(
    f"Calibration samples ready: total={len(samples)} | "
    f"evol={len(evol_samples)} | kernelbench={len(kernel_samples)} | "
    f"max_seq_len={MAX_SEQ_LEN}"
)


# ── Observer ──────────────────────────────────────────────────────────────────
observer_config = GlmMoeDsaMoEObserverHookConfig(
    record_pruning_metrics_only=True,
)
observer = MoETransformerObserver(model=model, hook_config=observer_config)
print(f"Observer registered {len(observer.hooks)} forward hooks.")


# ── Calibration forward pass ─────────────────────────────────────────────────
with torch.no_grad():
    for sample in tqdm(samples):
        sample = sample.to(input_device)
        model(input_ids=sample)

print("Calibration forward pass complete.")


# ── Save observer state ───────────────────────────────────────────────────────
observer.save_state(OUTPUT_FILE)
print(f"Observer state saved → {OUTPUT_FILE}")


# ── Sanity check ──────────────────────────────────────────────────────────────
state = observer.report_state()
layers = sorted(state.keys())
print(f"Layers observed          : {layers}")
first = layers[0]
print(f"Layer {first} keys       : {list(state[first].keys())}")
print(f"Layer {first} total_tokens: {state[first]['total_tokens'].item()}")
print(f"Layer {first} REAP (first 8): {state[first]['reap'][:8]}")