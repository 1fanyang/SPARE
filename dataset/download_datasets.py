#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import argparse
import shutil
from typing import Any, Dict, Optional

from datasets import load_dataset, load_from_disk
from huggingface_hub import hf_hub_download


def set_env_if_provided(hf_endpoint: Optional[str], hf_home: Optional[str]):
    if hf_endpoint:
        os.environ["HF_ENDPOINT"] = hf_endpoint
    if hf_home:
        os.environ["HF_HOME"] = hf_home


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_empty_dir(path: str, force: bool):
    if os.path.exists(path):
        if not force:
            raise FileExistsError(f"Target dir exists: {path} (use --force to overwrite)")
        shutil.rmtree(path)
    os.makedirs(path, exist_ok=True)


def maybe_subsample(ds, spec: Dict[str, Any]):
    max_samples = spec.get("max_samples")
    if not max_samples:
        return ds

    shuffle = bool(spec.get("shuffle", False))
    seed = int(spec.get("seed", 42))
    if shuffle:
        ds = ds.shuffle(seed=seed)
    if len(ds) > int(max_samples):
        ds = ds.select(range(int(max_samples)))
    return ds


def preview(ds, n: int):
    if n <= 0:
        return
    n = min(n, len(ds))
    print(f"\nPreview first {n} rows:")
    for i in range(n):
        row = ds[i]
        # 只打印前几个字段的短内容，避免刷屏
        keys = list(row.keys())[:6]
        brief = {k: (str(row[k])[:160].replace("\n", " ") + ("..." if len(str(row[k])) > 160 else "")) for k in keys}
        print(f"  [{i}] {brief}")


def save_manifest(save_dir: str, meta: Dict[str, Any]):
    manifest_path = os.path.join(save_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

def handler_hf_file_json(spec: Dict[str, Any], save_dir: str):
    repo_id = spec["repo_id"]
    repo_type = spec.get("repo_type", "dataset")
    filename = spec["filename"]
    revision = spec.get("revision", "main")
    split = spec.get("split", "train")

    print(f"Source: HF file repo_id={repo_id} revision={revision} filename={filename}")
    local_path = hf_hub_download(
        repo_id=repo_id,
        repo_type=repo_type,
        filename=filename,
        revision=revision,
    )
    print(f"Downloaded to cache: {local_path}")

    ds = load_dataset("json", data_files={"train": local_path}, split=split, streaming=False)
    ds = maybe_subsample(ds, spec)
    preview(ds, int(spec.get("preview_rows", 0)))
    ds.save_to_disk(save_dir)
    print(f"Saved to: {save_dir} | rows={len(ds)} | columns={list(ds.features.keys())}")

    if spec.get("verify", True):
        _ = load_from_disk(save_dir)
        print("Verified load_from_disk OK")

def handler_hf(spec: Dict[str, Any], save_dir: str):
    path = spec["path"]
    name = spec.get("name")  # subset/config name
    split = spec.get("split", "train")
    revision = spec.get("revision")  # optional

    print(f"Source: HF dataset path={path} name={name} split={split} revision={revision}")
    ds = load_dataset(path, name=name, split=split, revision=revision)
    ds = maybe_subsample(ds, spec)

    preview(ds, int(spec.get("preview_rows", 0)))

    ds.save_to_disk(save_dir)
    print(f"Saved to: {save_dir} | rows={len(ds)} | columns={list(ds.features.keys())}")

    if spec.get("verify", True):
        _ = load_from_disk(save_dir)
        print("Verified load_from_disk OK")


def handler_json_url(spec: Dict[str, Any], save_dir: str):
    url = spec["url"]
    split = spec.get("split", "train")

    print(f"Source: JSON URL={url} split={split}")
    ds = load_dataset("json", data_files={"train": url}, split=split, streaming=False)
    ds = maybe_subsample(ds, spec)

    preview(ds, int(spec.get("preview_rows", 0)))

    ds.save_to_disk(save_dir)
    print(f"Saved to: {save_dir} | rows={len(ds)} | columns={list(ds.features.keys())}")

    if spec.get("verify", True):
        _ = load_from_disk(save_dir)
        print("Verified load_from_disk OK")


HANDLERS = {
    "hf": handler_hf,
    "json_url": handler_json_url,
    "hf_file_json": handler_hf_file_json,
}


def main():
    ap = argparse.ArgumentParser("Config-driven dataset downloader")
    ap.add_argument("--config", default="datasets.json", help="Path to datasets config JSON")
    ap.add_argument("--base-dir", default="/home/admin/yyf/spare/dataset/calib_sets", help="Base directory for all datasets")
    ap.add_argument("--datasets", nargs="*", default=None, help="Dataset keys to download (default: all in config)")
    ap.add_argument("--list", action="store_true", help="List datasets in config and exit")
    ap.add_argument("--force", action="store_true", help="Overwrite existing local directories")
    ap.add_argument("--hf-endpoint", default=os.environ.get("HF_ENDPOINT", ""), help="HF_ENDPOINT e.g. https://hf-mirror.com")
    ap.add_argument("--hf-home", default=os.environ.get("HF_HOME", ""), help="HF cache root (optional)")
    args = ap.parse_args()

    set_env_if_provided(args.hf_endpoint.strip() or None, args.hf_home.strip() or None)

    cfg = load_config(args.config)
    datasets = cfg.get("datasets", {})
    if not datasets:
        raise ValueError("No datasets found in config: cfg['datasets'] is empty")

    if args.list:
        print("Available datasets:")
        for k, v in datasets.items():
            print(f"  - {k}: type={v.get('type')} save_subdir={v.get('save_subdir')}")
        return

    chosen = args.datasets if args.datasets else list(datasets.keys())

    for key in chosen:
        if key not in datasets:
            raise KeyError(f"Dataset '{key}' not found in config")

        spec = datasets[key]
        dtype = spec["type"]
        handler = HANDLERS.get(dtype)
        if handler is None:
            raise ValueError(f"Unsupported dataset type: {dtype}. Add a handler in HANDLERS.")

        save_subdir = spec.get("save_subdir", key)
        save_dir = os.path.join(args.base_dir, save_subdir)

        print("\n" + "=" * 80)
        print(f"Downloading: {key}  (type={dtype})")
        print(f"Save dir   : {save_dir}")
        if os.environ.get("HF_ENDPOINT"):
            print(f"HF_ENDPOINT: {os.environ['HF_ENDPOINT']}")
        print("=" * 80)

        ensure_empty_dir(save_dir, force=args.force)
        handler(spec, save_dir)

        # 可复现信息/审计信息（很有用）
        meta = {
            "key": key,
            "type": dtype,
            "save_dir": save_dir,
            "spec": spec,
            "hf_endpoint": os.environ.get("HF_ENDPOINT", ""),
        }
        save_manifest(save_dir, meta)

    print("\n All done.")


if __name__ == "__main__":
    main()