"""Tests for calibration dataset loading, specifically the local load_from_disk path
added to record_activations() in main.py for evol-codealpaca-v1.
"""

import pathlib
import tempfile

import pytest
import torch
from datasets import Dataset, DatasetDict

from spare.args import DatasetArgs
from spare.data import CodeAlpacaChatDataset, DATASET_REGISTRY

# Path to the pre-downloaded calibration dataset
EVOL_LOCAL_PATH = (
    pathlib.Path(__file__).parents[1] / "dataset" / "calib_sets" / "evol-codealpaca-v1"
)
EVOL_DATASET_NAME = "theblackcat102/evol-codealpaca-v1"


# ---------------------------------------------------------------------------
# Minimal fake tokenizer — avoids loading any real model weights
# ---------------------------------------------------------------------------

class _FakeTokenizer:
    """Lightweight stand-in for AutoTokenizer in dataset-processing tests."""
    model_max_length = 512

    def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=False):
        return " ".join(m["content"] for m in messages)

    def __call__(self, text, truncation=False, max_length=None, return_tensors=None):
        words = text.split()
        ids = list(range(len(words)))
        if truncation and max_length:
            ids = ids[:max_length]
        tensor = torch.tensor([ids], dtype=torch.long)
        return {"input_ids": tensor}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def fake_tokenizer():
    return _FakeTokenizer()


@pytest.fixture()
def synthetic_evol_dataset(tmp_path):
    """Create a tiny evol-codealpaca-v1-shaped dataset on disk."""
    rows = [
        {"instruction": f"Write a function to do task {i}.", "output": f"def task_{i}(): pass"}
        for i in range(8)
    ]
    ds = Dataset.from_list(rows)
    save_path = tmp_path / "evol-codealpaca-v1"
    ds.save_to_disk(str(save_path))
    return save_path, ds


# ---------------------------------------------------------------------------
# Test 1: DatasetArgs has the new local_dataset_path field
# ---------------------------------------------------------------------------

def test_dataset_args_has_local_dataset_path_field():
    """local_dataset_path was added to DatasetArgs; defaults to None."""
    args = DatasetArgs()
    assert hasattr(args, "local_dataset_path"), (
        "DatasetArgs is missing 'local_dataset_path' field"
    )
    assert args.local_dataset_path is None


def test_dataset_args_local_path_can_be_set():
    args = DatasetArgs(local_dataset_path="/some/path")
    assert args.local_dataset_path == "/some/path"


# ---------------------------------------------------------------------------
# Test 2: DATASET_REGISTRY maps the HF name to CodeAlpacaChatDataset
# ---------------------------------------------------------------------------

def test_dataset_registry_contains_evol_codealpaca():
    assert EVOL_DATASET_NAME in DATASET_REGISTRY, (
        f"'{EVOL_DATASET_NAME}' not found in DATASET_REGISTRY"
    )
    assert DATASET_REGISTRY[EVOL_DATASET_NAME] is CodeAlpacaChatDataset


# ---------------------------------------------------------------------------
# Test 3: CodeAlpacaChatDataset maps instruction/output → messages correctly
# ---------------------------------------------------------------------------

def test_code_alpaca_map_fn():
    sample = {"instruction": "Write hello world.", "output": "print('hello')"}
    result = CodeAlpacaChatDataset._map_fn(sample)
    assert "messages" in result
    msgs = result["messages"]
    assert len(msgs) == 2
    assert msgs[0] == {"role": "user", "content": "Write hello world."}
    assert msgs[1] == {"role": "assistant", "content": "print('hello')"}


# ---------------------------------------------------------------------------
# Test 4: load_from_disk on a synthetic dataset + CodeAlpacaChatDataset pipeline
# ---------------------------------------------------------------------------

def test_local_disk_load_and_process(synthetic_evol_dataset, fake_tokenizer):
    """Verifies the full path: load_from_disk → CodeAlpacaChatDataset → get_processed_dataset."""
    from datasets import load_from_disk

    save_path, original_ds = synthetic_evol_dataset
    raw_ds = load_from_disk(str(save_path))

    # If the saved artifact is a DatasetDict, pick the split (mimics main.py logic)
    if isinstance(raw_ds, DatasetDict):
        raw_ds = raw_ds["train"]

    processor = CodeAlpacaChatDataset(
        dataset=raw_ds,
        tokenizer=fake_tokenizer,
        max_input_len=fake_tokenizer.model_max_length,
        split_by_category=False,
    )

    samples_per_category = 4
    batches = processor.get_processed_dataset(samples_per_category)

    assert "all" in batches, "Expected 'all' category key from CodeAlpacaChatDataset"
    assert len(batches["all"]) == samples_per_category
    # Each sample is a token-id tensor of shape (1, seq_len)
    for sample in batches["all"]:
        assert isinstance(sample, torch.Tensor)
        assert sample.dim() == 2
        assert sample.shape[0] == 1


def test_local_disk_load_datasetdict_split_selection(tmp_path, fake_tokenizer):
    """If save_to_disk produces a DatasetDict, the train split is selected."""
    rows = [{"instruction": f"inst {i}", "output": f"out {i}"} for i in range(6)]
    ds = Dataset.from_list(rows)
    # Wrap in DatasetDict and save
    dd = DatasetDict({"train": ds, "test": ds.select(range(2))})
    save_path = tmp_path / "dd_dataset"
    dd.save_to_disk(str(save_path))

    from datasets import load_from_disk
    raw_ds = load_from_disk(str(save_path))
    assert isinstance(raw_ds, DatasetDict)

    # Apply the same split-selection logic as main.py
    split = "train"
    if isinstance(raw_ds, DatasetDict):
        raw_ds = raw_ds[split]

    assert len(raw_ds) == 6


# ---------------------------------------------------------------------------
# Test 5: Integration — actual pre-downloaded calibration set (skipped if absent)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    not EVOL_LOCAL_PATH.exists(),
    reason=f"Pre-downloaded calibration set not found at {EVOL_LOCAL_PATH}",
)
def test_actual_local_evol_codealpaca_loads(fake_tokenizer):
    """Integration test against the real pre-downloaded Arrow dataset."""
    from datasets import load_from_disk

    raw_ds = load_from_disk(str(EVOL_LOCAL_PATH))
    if isinstance(raw_ds, DatasetDict):
        raw_ds = raw_ds["train"]

    # Must have the required fields
    assert "instruction" in raw_ds.column_names
    assert "output" in raw_ds.column_names
    assert len(raw_ds) > 0

    # Should process without error
    processor = CodeAlpacaChatDataset(
        dataset=raw_ds,
        tokenizer=fake_tokenizer,
        max_input_len=128,
        split_by_category=False,
        truncate=True,
    )
    batches = processor.get_processed_dataset(samples_per_category=8)
    assert "all" in batches
    assert len(batches["all"]) == 8


@pytest.mark.skipif(
    not EVOL_LOCAL_PATH.exists(),
    reason=f"Pre-downloaded calibration set not found at {EVOL_LOCAL_PATH}",
)
def test_actual_local_vs_hf_name_registry(fake_tokenizer):
    """DATASET_REGISTRY lookup by HF name works even when data is loaded locally."""
    from datasets import load_from_disk

    raw_ds = load_from_disk(str(EVOL_LOCAL_PATH))
    if isinstance(raw_ds, DatasetDict):
        raw_ds = raw_ds["train"]

    # Lookup by the HF name (unchanged in main.py after load_from_disk branch)
    proc_cls = DATASET_REGISTRY.get(EVOL_DATASET_NAME)
    assert proc_cls is not None, "Registry lookup failed with HF dataset name"
    assert proc_cls is CodeAlpacaChatDataset

    processor = proc_cls(
        dataset=raw_ds,
        tokenizer=fake_tokenizer,
        max_input_len=128,
        split_by_category=False,
        truncate=True,
    )
    batches = processor.get_processed_dataset(samples_per_category=4)
    assert len(batches["all"]) == 4
