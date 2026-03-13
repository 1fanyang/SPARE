import sys
sys.path.insert(0, "/home/admin/yyf/spare/src")  # ensure spare package is importable

import torch
from datasets import load_from_disk
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

from spare.observer import MoETransformerObserver, GlmMoeDsaMoEObserverHookConfig
from spare.data import DATASET_REGISTRY


# ── Config ────────────────────────────────────────────────────────────────────
DATASET = "evol-codealpaca-v1"            # "c4" or "evol-codealpaca-v1"
N_SAMPLES = 1024           # number of packed calibration sequences
MAX_SEQ_LEN = 2048        # token sequence length per sample

OUTPUT_FILE = f"observer_glm5_fp8_{DATASET}_spare.pt"


DATASET_LOCAL_PATHS = {
    "c4": "/home/admin/yyf/spare/dataset/calib_sets/c4/en_shard00000",
    "evol-codealpaca-v1": "/home/admin/yyf/spare/dataset/calib_sets/evol-codealpaca-v1",
}
DATASET_REGISTRY_KEYS = {
    "c4": "allenai/c4",
    "evol-codealpaca-v1": "theblackcat102/evol-codealpaca-v1",
}

MODEL_PATH = "/home/admin/yyf/ckpts/GLM-5-FP8"

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH, trust_remote_code=True, local_files_only=True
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


local_path  = DATASET_LOCAL_PATHS[DATASET]
registry_key = DATASET_REGISTRY_KEYS[DATASET]

raw_ds = load_from_disk(local_path)
print(f"Raw dataset: {raw_ds}")

proc_cls = DATASET_REGISTRY[registry_key]
processor = proc_cls(
    dataset=raw_ds,
    tokenizer=tokenizer,
    max_input_len=MAX_SEQ_LEN,
    split_by_category=False,   # both C4 and evol-codealpaca have no categories
    truncate=True,
)
batches = processor.get_processed_dataset(samples_per_category=N_SAMPLES)
samples = batches["all"]
print(f"Calibration samples ready: {len(samples)} (dataset='{DATASET}', max_seq_len={MAX_SEQ_LEN})")


from spare.observer import MoETransformerObserver, GlmMoeDsaMoEObserverHookConfig
from spare.data import DATASET_REGISTRY
# record_pruning_metrics_only=True: skip TTM / characteristic-activation merging
# metrics; only collect expert_frequency, EAN, weighted_EAN, and REAP.
observer_config = GlmMoeDsaMoEObserverHookConfig(
    record_pruning_metrics_only=True,
)
observer = MoETransformerObserver(model=model, hook_config=observer_config)
print(f"Observer registered {len(observer.hooks)} forward hooks.")

cnt = 0
with torch.no_grad():
    for sample in tqdm(samples):
        model(sample.to(model.device))

print("Calibration forward pass complete.")

observer.save_state(OUTPUT_FILE)
print(f"Observer state saved → {OUTPUT_FILE}")

# Sanity check
state = observer.report_state()
layers = sorted(state.keys())
print(f"Layers observed : {layers}")
first = layers[0]
print(f"Layer {first} keys       : {list(state[first].keys())}")
print(f"Layer {first} total_tokens: {state[first]['total_tokens'].item()}")
print(f"Layer {first} REAP (first 8): {state[first]['reap'][:8]}")