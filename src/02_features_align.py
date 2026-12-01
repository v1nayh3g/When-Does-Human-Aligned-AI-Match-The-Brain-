#!/usr/bin/env python3
"""Extract fp16 vision features and train leak-free gLocal + nonlinear alignment.

Runs safely within an 8 GB VRAM budget (RTX 4070 Laptop).
Zero-leakage guarantee: every THINGS behavioral triplet containing any of the
200 THINGS-EEG2 test concepts is stripped before training or validation.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics import filter_leak_free_triplets
from src.utils import download_file, extract_zip, load_config, load_things_metadata


def ensure_images_and_triplets(cfg: dict, meta: dict) -> tuple[Path, Path, np.ndarray, np.ndarray]:
    """Download THINGS-EEG2 images and THINGS odd-one-out triplets, enforcing zero leakage."""
    paths = cfg["resolved_paths"]

    # 1. Images (625 MB train + 8 MB test)
    train_zip = paths["images_dir"] / "training_images.zip"
    test_zip = paths["images_dir"] / "test_images.zip"
    download_file(cfg["urls"]["training_images"], train_zip, desc="training_images.zip")
    download_file(cfg["urls"]["test_images"], test_zip, desc="test_images.zip")
    train_img_root = extract_zip(train_zip, paths["images_dir"] / "training_images")
    test_img_root = extract_zip(test_zip, paths["images_dir"] / "test_images")

    # 2. Behavioral triplets (52 MB train + 6 MB val)
    train_txt = paths["triplets_dir"] / "trainset.txt"
    val_txt = paths["triplets_dir"] / "validationset.txt"
    download_file(cfg["urls"]["triplets_train"], train_txt, desc="THINGS trainset.txt")
    download_file(cfg["urls"]["triplets_val"], val_txt, desc="THINGS validationset.txt")

    clean_train_path = paths["triplets_dir"] / "trainset_leak_free.npy"
    clean_val_path = paths["triplets_dir"] / "validationset_leak_free.npy"
    held_out = set(int(c) for c in meta["test_concept_ids"])

    if clean_train_path.exists() and clean_val_path.exists():
        clean_train = np.load(clean_train_path)
        clean_val = np.load(clean_val_path)
    else:
        print("Filtering THINGS behavioral triplets against 200 held-out EEG test concepts...")
        raw_train = np.loadtxt(train_txt, dtype=np.int64)
        raw_val = np.loadtxt(val_txt, dtype=np.int64)
        clean_train = filter_leak_free_triplets(raw_train, held_out)
        clean_val = filter_leak_free_triplets(raw_val, held_out)
        np.save(clean_train_path, clean_train)
        np.save(clean_val_path, clean_val)
        print(
            f"  Train triplets: {len(raw_train):,} -> {len(clean_train):,} leak-free "
            f"| Val triplets: {len(raw_val):,} -> {len(clean_val):,} leak-free"
        )

    # Hard runtime leakage assertion
    assert len(set(np.unique(clean_train).tolist()) & held_out) == 0, "LEAKAGE IN TRAIN TRIPLETS!"
    assert len(set(np.unique(clean_val).tolist()) & held_out) == 0, "LEAKAGE IN VAL TRIPLETS!"
    return train_img_root, test_img_root, clean_train, clean_val


def _index_image_files(img_root: Path, expected_files: list[str]) -> list[Path]:
    """Map metadata filenames to extracted paths robustly regardless of archive nesting."""
    lookup = {p.name: p for p in img_root.rglob("*.jpg")}
    if not lookup:
        lookup = {p.name: p for p in img_root.rglob("*.png")}
    resolved = []
    missing = 0
    for fname in expected_files:
        base = Path(fname).name
        if base in lookup:
            resolved.append(lookup[base])
        else:
            missing += 1
    if missing > 0:
        raise FileNotFoundError(f"Missing {missing}/{len(expected_files)} images under {img_root}")
    return resolved


def extract_model_features(
    model_cfg: dict,
    train_paths: list[Path],
    test_paths: list[Path],
    cfg: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract batched fp16 penultimate representations on GPU and cache to disk."""
    import torch
    from torch.utils.data import DataLoader, Dataset

    name = model_cfg["name"]
    fdir = cfg["resolved_paths"]["features_dir"]
    train_out = fdir / f"{name}_train.npy"
    test_out = fdir / f"{name}_test.npy"

    if train_out.exists() and test_out.exists():
        print(f"[skip] Features already cached for {name}")
        return np.load(train_out, mmap_mode="r"), np.load(test_out, mmap_mode="r")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(cfg["seed"]))
    print(f"\n=== Extracting features: {name} on {device} ===")

    if model_cfg["family"] == "timm":
        import timm

        model = timm.create_model(
            model_cfg["model_id"],
            pretrained=bool(model_cfg["pretrained"]),
            num_classes=0,
        )
        data_cfg = timm.data.resolve_model_data_config(model)
        preprocess = timm.data.create_transform(**data_cfg, is_training=False)
        model.eval().to(device)

        def forward_fn(x: torch.Tensor) -> torch.Tensor:
            return model(x)

    elif model_cfg["family"] == "open_clip":
        import open_clip

        model, _, preprocess = open_clip.create_model_and_transforms(
            model_cfg["model_id"],
            pretrained=model_cfg["pretrained"],
        )
        model.eval().to(device)

        def forward_fn(x: torch.Tensor) -> torch.Tensor:
            return model.encode_image(x)
    else:
        raise ValueError(f"Unknown model family: {model_cfg['family']}")

    class _ImgDataset(Dataset):
        def __init__(self, paths: list[Path]) -> None:
            self.paths = paths

        def __len__(self) -> int:
            return len(self.paths)

        def __getitem__(self, idx: int):
            with Image.open(self.paths[idx]) as im:
                return preprocess(im.convert("RGB"))

    def _run_split(paths: list[Path], desc: str) -> np.ndarray:
        loader = DataLoader(
            _ImgDataset(paths),
            batch_size=int(cfg["features"]["batch_size"]),
            shuffle=False,
            num_workers=int(cfg["features"]["num_workers"]),
            pin_memory=(device.type == "cuda"),
        )
        chunks = []
        with torch.no_grad():
            for batch in tqdm(loader, desc=desc, leave=False):
                batch = batch.to(device, non_blocking=True)
                if device.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        feats = forward_fn(batch)
                else:
                    feats = forward_fn(batch)
                chunks.append(feats.float().cpu().numpy())
        return np.concatenate(chunks, axis=0).astype(np.float32)

    train_feats = _run_split(train_paths, f"{name} train (16,540)")
    test_feats = _run_split(test_paths, f"{name} test (200)")

    np.save(train_out, train_feats)
    np.save(test_out, test_feats)
    print(f"  Saved {name}: train={train_feats.shape}, test={test_feats.shape}")

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return train_feats, test_feats


def _concept_prototypes(train_feats: np.ndarray, train_concept_ids: np.ndarray) -> np.ndarray:
    """Average the 10 training images per concept into a (1854, D) lookup table.

    Held-out test concept rows stay zeroed and are never indexed during training.
    """
    dim = train_feats.shape[1]
    proto = np.zeros((1854, dim), dtype=np.float32)
    counts = np.zeros(1854, dtype=np.int32)
    for idx, cid in enumerate(train_concept_ids):
        proto[cid] += train_feats[idx]
        counts[cid] += 1
    valid = counts > 0
    proto[valid] /= counts[valid, None]
    return proto


def _triplet_logits_and_acc(embeddings, triplets_t, temperature=1.0):
    """THINGS odd-one-out probability where triplets are [pair_a, pair_b, odd_one_out].

    The chosen pair is (0, 1); pairs (0, 2) and (1, 2) involve the odd-one-out.
    """
    import torch
    import torch.nn.functional as F

    z = F.normalize(embeddings, dim=-1)
    a = z[triplets_t[:, 0]]
    b = z[triplets_t[:, 1]]
    c = z[triplets_t[:, 2]]

    # Pairwise cosine similarities scaled by temperature: s_ab should win over s_ac and s_bc
    s_ab = (a * b).sum(dim=-1)
    s_ac = (a * c).sum(dim=-1)
    s_bc = (b * c).sum(dim=-1)
    logits = torch.stack([s_ab, s_ac, s_bc], dim=-1) * temperature
    targets = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
    loss = F.cross_entropy(logits, targets)
    acc = (logits.argmax(dim=-1) == 0).float().mean()
    return loss, acc, logits


def train_glocal_and_nonlinear(
    model_name: str,
    train_feats: np.ndarray,
    test_feats: np.ndarray,
    train_concept_ids: np.ndarray,
    clean_train_triplets: np.ndarray,
    clean_val_triplets: np.ndarray,
    cfg: dict,
    train_nonlinear: bool = False,
) -> dict:
    """Train leak-free gLocal (affine) and optionally a nonlinear residual MLP adapter."""
    import torch
    import torch.nn as nn

    adir = cfg["resolved_paths"]["aligned_dir"]
    glocal_out = adir / f"{model_name}_glocal_test.npy"
    nonlin_out = adir / f"{model_name}_nonlinear_test.npy"
    summary_out = adir / f"{model_name}_alignment_meta.json"

    if glocal_out.exists() and (not train_nonlinear or nonlin_out.exists()) and summary_out.exists():
        print(f"[skip] Alignment already trained for {model_name}")
        return json.loads(summary_out.read_text(encoding="utf-8"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    acfg = cfg["alignment_training"]
    seed = int(cfg["seed"])
    rng = np.random.default_rng(seed)

    # Standardize using training images ONLY (zero test leakage)
    mu_tr = np.asarray(train_feats, dtype=np.float32).mean(axis=0, keepdims=True)
    sd_tr = np.asarray(train_feats, dtype=np.float32).std(axis=0, keepdims=True) + 1e-6
    tr_std = (np.asarray(train_feats, dtype=np.float32) - mu_tr) / sd_tr
    te_std = (np.asarray(test_feats, dtype=np.float32) - mu_tr) / sd_tr

    proto_np = _concept_prototypes(tr_std, train_concept_ids)
    proto_t = torch.from_numpy(proto_np).to(device)
    dim = proto_np.shape[1]

    # Subsample training triplets if larger than max_train_triplets
    if len(clean_train_triplets) > int(acfg["max_train_triplets"]):
        sub_idx = rng.choice(len(clean_train_triplets), size=int(acfg["max_train_triplets"]), replace=False)
        tr_trips = clean_train_triplets[sub_idx]
    else:
        tr_trips = clean_train_triplets

    val_t = torch.from_numpy(clean_val_triplets).to(device)

    # Evaluate zero-shot base accuracy on held-out leak-free validation triplets
    with torch.no_grad():
        _, base_val_acc_t, base_val_logits = _triplet_logits_and_acc(proto_t, val_t)
        base_val_acc = float(base_val_acc_t.item())
        base_val_correct = (base_val_logits.argmax(dim=-1) == 0).cpu().numpy()

    print(f"\n=== Training leak-free gLocal for {model_name} (Base val odd-one-out = {base_val_acc:.3f}) ===")

    best_val_acc = -1.0
    best_lam = None
    best_state = None
    best_aligned_correct = None

    batch_size = int(acfg["batch_size"])
    epochs = int(acfg["epochs"])

    for lam in acfg["lambda_grid"]:
        torch.manual_seed(seed)
        W = nn.Parameter(torch.eye(dim, device=device))
        b = nn.Parameter(torch.zeros(dim, device=device))
        scale_mu = nn.Parameter(torch.tensor(1.0, device=device))
        temp = nn.Parameter(torch.tensor(10.0, device=device))
        opt = torch.optim.AdamW([W, b, scale_mu, temp], lr=float(acfg["lr"]))
        eye = torch.eye(dim, device=device)

        n_tr = len(tr_trips)
        for _ in range(epochs):
            perm = rng.permutation(n_tr)
            for start in range(0, n_tr, batch_size):
                bt = torch.from_numpy(tr_trips[perm[start : start + batch_size]]).to(device)
                transformed = proto_t @ W + b
                # Scale cosine logits by learnable temperature after L2 normalization
                loss_trip, _, _ = _triplet_logits_and_acc(transformed, bt, temperature=temp.clamp(1.0, 50.0))
                # gLocal local-geometry penalty toward scaled identity (Muttenthaler et al., NeurIPS 2023)
                reg = float(lam) * torch.mean((W - scale_mu * eye) ** 2)
                loss = loss_trip + reg
                opt.zero_grad()
                loss.backward()
                opt.step()

        with torch.no_grad():
            transformed = proto_t @ W + b
            _, val_acc_t, val_logits = _triplet_logits_and_acc(transformed, val_t)
            val_acc = float(val_acc_t.item())
            print(f"  lambda={lam:<6} -> val odd-one-out = {val_acc:.4f}")
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_lam = float(lam)
                best_state = (W.detach().cpu().numpy().copy(), b.detach().cpu().numpy().copy())
                best_aligned_correct = (val_logits.argmax(dim=-1) == 0).cpu().numpy()

    W_best, b_best = best_state
    glocal_test = (te_std @ W_best + b_best).astype(np.float32)
    np.save(glocal_out, glocal_test)
    print(f"  [best gLocal {model_name}] lambda={best_lam}, val acc: {base_val_acc:.3f} -> {best_val_acc:.3f}")

    result = {
        "model": model_name,
        "base_val_odd_one_out": base_val_acc,
        "glocal_val_odd_one_out": best_val_acc,
        "glocal_best_lambda": best_lam,
        "n_train_triplets": int(len(tr_trips)),
        "n_val_triplets": int(len(clean_val_triplets)),
    }

    # Capture 20 concrete flipped triplets (Base wrong, Aligned right) for the interactive demo
    if model_name == "clip_vitb16" and best_aligned_correct is not None:
        flipped_idx = np.where((~base_val_correct) & best_aligned_correct)[0]
        if len(flipped_idx) > 0:
            pick = flipped_idx[:20]
            result["demo_flipped_triplets"] = clean_val_triplets[pick].tolist()

    # Optional nonlinear residual MLP adapter on the exact same leak-free triplets
    if train_nonlinear:
        print(f"\n=== Training leak-free Nonlinear Residual Adapter for {model_name} ===")
        torch.manual_seed(seed)
        hid = int(acfg["residual_hidden_dim"])
        adapter = nn.Sequential(
            nn.Linear(dim, hid),
            nn.LayerNorm(hid),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hid, dim),
        ).to(device)
        # Initialize near identity so early training preserves pretrained geometry
        nn.init.zeros_(adapter[-1].weight)
        nn.init.zeros_(adapter[-1].bias)
        alpha_res = nn.Parameter(torch.tensor(0.2, device=device))
        temp_res = nn.Parameter(torch.tensor(10.0, device=device))
        opt = torch.optim.AdamW(
            list(adapter.parameters()) + [alpha_res, temp_res],
            lr=float(acfg["lr"]) * 0.5,
            weight_decay=float(acfg["residual_weight_decay"]),
        )

        n_tr = len(tr_trips)
        for _ in range(epochs):
            adapter.train()
            perm = rng.permutation(n_tr)
            for start in range(0, n_tr, batch_size):
                bt = torch.from_numpy(tr_trips[perm[start : start + batch_size]]).to(device)
                z = proto_t + alpha_res * adapter(proto_t)
                loss, _, _ = _triplet_logits_and_acc(z, bt, temperature=temp_res.clamp(1.0, 50.0))
                opt.zero_grad()
                loss.backward()
                opt.step()

        adapter.eval()
        with torch.no_grad():
            z_val = proto_t + alpha_res * adapter(proto_t)
            _, nonlin_acc_t, _ = _triplet_logits_and_acc(z_val, val_t)
            nonlin_val_acc = float(nonlin_acc_t.item())
            te_t = torch.from_numpy(te_std).to(device)
            nonlin_test = (te_t + alpha_res * adapter(te_t)).cpu().numpy().astype(np.float32)

        np.save(nonlin_out, nonlin_test)
        result["nonlinear_val_odd_one_out"] = nonlin_val_acc
        print(f"  [nonlinear {model_name}] val acc: {base_val_acc:.3f} -> {nonlin_val_acc:.3f}")

    summary_out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract vision features and train leak-free alignment.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "experiment.yaml"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    meta = load_things_metadata(cfg)
    train_root, test_root, clean_train, clean_val = ensure_images_and_triplets(cfg, meta)

    train_paths = _index_image_files(train_root, meta["train_img_files"])
    test_paths = _index_image_files(test_root, meta["test_img_files"])

    behavioral_summaries = {}
    glocal_set = set(cfg["alignment_training"]["glocal_models"])
    nonlin_set = set(cfg["alignment_training"]["nonlinear_models"])

    for mcfg in cfg["features"]["models"]:
        tr_feats, te_feats = extract_model_features(mcfg, train_paths, test_paths, cfg)
        name = mcfg["name"]
        if name in glocal_set:
            summary = train_glocal_and_nonlinear(
                model_name=name,
                train_feats=tr_feats,
                test_feats=te_feats,
                train_concept_ids=meta["train_concept_ids"],
                clean_train_triplets=clean_train,
                clean_val_triplets=clean_val,
                cfg=cfg,
                train_nonlinear=(name in nonlin_set),
            )
            behavioral_summaries[name] = summary

    out = cfg["resolved_paths"]["aligned_dir"] / "behavioral_summary.json"
    out.write_text(json.dumps(behavioral_summaries, indent=2), encoding="utf-8")
    print(f"\nSaved behavioral alignment summary -> {out}")


if __name__ == "__main__":
    main()
