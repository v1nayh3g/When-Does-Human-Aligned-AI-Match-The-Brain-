"""Shared config, resumable downloads, and THINGS metadata helpers."""

from __future__ import annotations

import shutil
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import requests
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path = ROOT / "configs" / "experiment.yaml") -> dict[str, Any]:
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # Resolve all configured paths relative to repo root
    resolved = {}
    for key, rel in cfg["paths"].items():
        p = (ROOT / rel).resolve()
        p.mkdir(parents=True, exist_ok=True)
        resolved[key] = p
    cfg["resolved_paths"] = resolved
    return cfg


def download_file(
    url: str,
    dest: Path,
    desc: str | None = None,
    retries: int = 4,
    chunk_size: int = 1024 * 1024,
) -> Path:
    """Download a file atomically with retries and progress bar."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest

    part = dest.with_suffix(dest.suffix + ".part")
    label = desc or dest.name
    headers = {"User-Agent": "NeuroAI-EEG-Alignment/1.0"}

    for attempt in range(1, retries + 1):
        try:
            with requests.get(
                url,
                headers=headers,
                stream=True,
                allow_redirects=True,
                timeout=(20, 120),
            ) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("content-length", 0))
                with part.open("wb") as f, tqdm(
                    total=total if total > 0 else None,
                    unit="B",
                    unit_scale=True,
                    desc=label,
                    leave=True,
                ) as pbar:
                    for chunk in resp.iter_content(chunk_size=chunk_size):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))
            shutil.move(str(part), str(dest))
            return dest
        except Exception as exc:
            if part.exists():
                part.unlink(missing_ok=True)
            if attempt == retries:
                raise RuntimeError(f"Failed downloading {url} after {retries} tries: {exc}") from exc
            wait = 5 * (2 ** (attempt - 1))
            print(f"[warn] Download attempt {attempt}/{retries} failed for {label}: {exc}. Retrying in {wait}s...")
            time.sleep(wait)
    return dest


def extract_zip(zip_path: Path, dest_dir: Path, marker_name: str = ".extracted") -> Path:
    """Extract a zip archive once and write a marker file."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    marker = dest_dir / marker_name
    if marker.exists():
        return dest_dir
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)
    marker.write_text("ok\n", encoding="utf-8")
    return dest_dir


def load_things_metadata(cfg: dict[str, Any]) -> dict[str, Any]:
    """Load THINGS-EEG2 image_metadata.npy and parse 0-based THINGS concept IDs."""
    meta_path = cfg["resolved_paths"]["meta_dir"] / "image_metadata.npy"
    if not meta_path.exists():
        download_file(cfg["urls"]["image_metadata"], meta_path, desc="image_metadata.npy")

    raw = np.load(meta_path, allow_pickle=True).item()
    train_concept_ids = np.array(
        [int(c.split("_")[0]) - 1 for c in raw["train_img_concepts_THINGS"]],
        dtype=np.int64,
    )
    test_concept_ids = np.array(
        [int(c.split("_")[0]) - 1 for c in raw["test_img_concepts_THINGS"]],
        dtype=np.int64,
    )
    # Human-readable concept names (e.g. 'aircraft_carrier' -> 'aircraft carrier')
    test_concept_names = [
        "_".join(c.split("_")[1:]).replace("_", " ")
        for c in raw["test_img_concepts_THINGS"]
    ]
    all_names = {}
    for c in list(raw["train_img_concepts_THINGS"]) + list(raw["test_img_concepts_THINGS"]):
        cid = int(c.split("_")[0]) - 1
        all_names[cid] = "_".join(c.split("_")[1:]).replace("_", " ")

    return {
        "train_img_files": list(raw["train_img_files"]),
        "test_img_files": list(raw["test_img_files"]),
        "train_img_concepts": list(raw["train_img_concepts"]),
        "test_img_concepts": list(raw["test_img_concepts"]),
        "train_concept_ids": train_concept_ids,
        "test_concept_ids": test_concept_ids,
        "test_concept_names": test_concept_names,
        "concept_id_to_name": all_names,
    }
