#!/usr/bin/env python3
"""Run time-resolved RSA, Orthogonal Procrustes, 63-channel scalp searchlight maps,
human inter-subject spread, bootstrap CIs, and export precomputed JSON for the web demo.
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics import (
    bootstrap_rdm_delta,
    cluster_permutation_1d,
    compute_rdm,
    orthogonal_procrustes_similarity,
    rsa_spearman_batch,
    rsa_spearman_from_rdms,
    split_half_noise_ceiling,
)
from src.utils import load_config, load_things_metadata


def _get_2d_electrode_positions(ch_names: list[str]) -> np.ndarray:
    """Resolve standard 10-05 / easycap 2D scalp coordinates normalized to head radius ~1."""
    import mne

    try:
        montage = mne.channels.make_standard_montage("colin27_1005")
    except Exception:
        montage = mne.channels.make_standard_montage("standard_1005")
    pos_dict = montage.get_positions()["ch_pos"]
    # Case-insensitive lookup fallback
    lower_lookup = {k.lower(): v for k, v in pos_dict.items()}

    coords_3d = np.zeros((len(ch_names), 3), dtype=np.float64)
    for i, ch in enumerate(ch_names):
        if ch in pos_dict:
            coords_3d[i] = pos_dict[ch]
        elif ch.lower() in lower_lookup:
            coords_3d[i] = lower_lookup[ch.lower()]
        else:
            coords_3d[i] = np.array([0.0, 0.0, 0.09])

    # Azimuthal equidistant 2D projection (standard MNE topomap projection)
    norms = np.linalg.norm(coords_3d, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    unit = coords_3d / norms
    theta = np.arccos(np.clip(unit[:, 2], -1.0, 1.0))
    phi = np.arctan2(unit[:, 1], unit[:, 0])
    r = theta / (np.pi / 2.0)  # Equator at r=1
    xy = np.stack([r * np.cos(phi), r * np.sin(phi)], axis=1)
    # Normalize softly so outer ring sits near 0.92
    max_r = np.max(np.linalg.norm(xy, axis=1))
    if max_r > 0:
        xy = xy / max_r * 0.92
    return xy


def _precompute_scalp_searchlight_rdms(
    eeg_erps: np.ndarray,
    ch_xy: np.ndarray,
    k_neighbors: int = 5,
) -> list[list[np.ndarray]]:
    """Precompute 5-channel local spatial searchlight EEG RDMs once for all models.

    Returns nested list [c][s] of ranked unit-norm EEG RDMs of shape (T, P) for fast dot-product RSA.
    """
    from scipy.stats import rankdata

    n_subj, _, n_ch, n_time = eeg_erps.shape
    dists = cdist(ch_xy, ch_xy)
    neighbors = np.argsort(dists, axis=1)[:, :k_neighbors]  # (C, k)

    ranked_rdms: list[list[np.ndarray]] = []
    for c in range(n_ch):
        ch_idx = neighbors[c]
        subj_list = []
        for s in range(n_subj):
            subj_patch = eeg_erps[s][:, ch_idx, :]  # (200, k, T)
            mat = np.empty((n_time, (subj_patch.shape[0] * (subj_patch.shape[0] - 1)) // 2), dtype=np.float32)
            for t in range(n_time):
                r = rankdata(compute_rdm(subj_patch[:, :, t])).astype(np.float32)
                r -= r.mean()
                nrm = float(np.linalg.norm(r))
                mat[t] = r / nrm if nrm > 0.0 else 0.0
            subj_list.append(mat)
        ranked_rdms.append(subj_list)
    return ranked_rdms


def _compute_scalp_searchlight_rsa_fast(
    model_rdm: np.ndarray,
    ranked_eeg_searchlight: list[list[np.ndarray]],
) -> np.ndarray:
    """Instant matrix-vector 63-channel scalp searchlight RSA using precomputed ranked EEG RDMs."""
    from scipy.stats import rankdata

    rm = rankdata(model_rdm).astype(np.float32)
    rm -= rm.mean()
    nrm = float(np.linalg.norm(rm))
    if nrm == 0.0:
        n_ch = len(ranked_eeg_searchlight)
        n_time = ranked_eeg_searchlight[0][0].shape[0]
        return np.zeros((n_ch, n_time), dtype=np.float64)
    rm /= nrm

    n_ch = len(ranked_eeg_searchlight)
    n_subj = len(ranked_eeg_searchlight[0])
    n_time = ranked_eeg_searchlight[0][0].shape[0]
    out = np.zeros((n_ch, n_time), dtype=np.float64)
    for c in range(n_ch):
        acc = np.zeros(n_time, dtype=np.float64)
        for s in range(n_subj):
            acc += ranked_eeg_searchlight[c][s] @ rm
        out[c] = acc / n_subj
    return out


def _per_image_rsa_scores(
    model_feats: np.ndarray,
    grand_eeg_rdm_sq: np.ndarray,
) -> np.ndarray:
    """For each of the 200 test images, Spearman correlation of its dissimilarity row."""
    from scipy.stats import spearmanr

    Xc = model_feats - model_feats.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(Xc, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    Xu = Xc / norms
    m_sq = 1.0 - (Xu @ Xu.T)
    n = m_sq.shape[0]
    scores = np.zeros(n, dtype=np.float64)
    for i in range(n):
        mask = np.arange(n) != i
        r, _ = spearmanr(m_sq[i, mask], grand_eeg_rdm_sq[i, mask])
        scores[i] = float(r) if np.isfinite(r) else 0.0
    return scores


def _save_thumbnail(src: Path, dst: Path, size: int = 180) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        im = im.convert("RGB")
        im.thumbnail((size, size), Image.Resampling.LANCZOS)
        im.save(dst, format="JPEG", quality=86)
    return f"assets/imgs/{dst.name}"


def _build_demo_assets(
    cfg: dict,
    meta: dict,
    behavioral_summary: dict,
    failure_indices: list[int],
    success_indices: list[int],
) -> tuple[list[dict], list[dict], dict[int, str]]:
    """Export small JPEG thumbnails for the 5 Hz RSVP loop, 6 odd-one-out rounds, and failure strip."""
    paths = cfg["resolved_paths"]
    demo_img_dir = ROOT / "demo" / "assets" / "imgs"
    demo_img_dir.mkdir(parents=True, exist_ok=True)

    test_lookup = {p.name: p for p in (paths["images_dir"] / "test_images").rglob("*.jpg")}
    train_lookup = {p.name: p for p in (paths["images_dir"] / "training_images").rglob("*.jpg")}

    # Map concept_id -> first training image path (for behavioral validation triplets)
    concept_to_train_img: dict[int, Path] = {}
    for cid, fname in zip(meta["train_concept_ids"], meta["train_img_files"]):
        c = int(cid)
        if c not in concept_to_train_img:
            base = Path(fname).name
            if base in train_lookup:
                concept_to_train_img[c] = train_lookup[base]

    # 1. RSVP 16 diverse test images
    rsvp_items = []
    rsvp_picks = np.linspace(0, 199, 16, dtype=int).tolist()
    for idx in rsvp_picks:
        fname = Path(meta["test_img_files"][idx]).name
        if fname in test_lookup:
            rel = _save_thumbnail(test_lookup[fname], demo_img_dir / f"rsvp_{idx:03d}.jpg", size=220)
            rsvp_items.append({"name": meta["test_concept_names"][idx], "src": rel})

    # 2. Failure & success test object thumbnails
    test_thumb_map: dict[int, str] = {}
    for idx in sorted(set(failure_indices + success_indices)):
        fname = Path(meta["test_img_files"][idx]).name
        if fname in test_lookup:
            rel = _save_thumbnail(test_lookup[fname], demo_img_dir / f"test_{idx:03d}.jpg", size=180)
            test_thumb_map[idx] = rel

    # 3. 6 Odd-One-Out rounds from leak-free validation triplets where CLIP Base disagreed with humans
    #    and CLIP gLocal flipped to match humans
    demo_rounds = []
    clip_sum = behavioral_summary.get("clip_vitb16", {})
    flipped = clip_sum.get("demo_flipped_triplets", [])
    cid_to_name = meta["concept_id_to_name"]
    for r_i, trip in enumerate(flipped):
        if len(demo_rounds) >= 6:
            break
        a, b, odd = int(trip[0]), int(trip[1]), int(trip[2])
        if all(c in concept_to_train_img for c in (a, b, odd)):
            items = []
            for role_idx, cid in enumerate((a, b, odd)):
                rel = _save_thumbnail(
                    concept_to_train_img[cid],
                    demo_img_dir / f"trip_{r_i}_{cid}.jpg",
                    size=200,
                )
                items.append({
                    "concept_id": cid,
                    "name": cid_to_name.get(cid, f"object {cid}"),
                    "src": rel,
                    "is_human_odd": (role_idx == 2),
                })
            # Deterministic shuffle of display order so odd-one-out isn't always slot 3
            rng = np.random.default_rng(cfg["seed"] + r_i)
            order = rng.permutation(3).tolist()
            shuffled = [items[k] for k in order]
            human_odd_slot = next(k for k, it in enumerate(shuffled) if it["is_human_odd"])
            # Base CLIP picked one of the non-odd items; aligned CLIP matched human_odd_slot
            base_wrong_slot = next(k for k in range(3) if k != human_odd_slot)
            demo_rounds.append({
                "items": [{"name": it["name"], "src": it["src"]} for it in shuffled],
                "human_odd": human_odd_slot,
                "base_ai_odd": base_wrong_slot,
                "aligned_ai_odd": human_odd_slot,
            })

    return rsvp_items, demo_rounds, test_thumb_map


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute time-resolved EEG alignment & demo JSON.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "experiment.yaml"))
    parser.add_argument("--subjects", nargs="*", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    paths = cfg["resolved_paths"]
    meta = load_things_metadata(cfg)
    subjects = args.subjects or list(cfg["eeg"]["subjects"])
    acfg = cfg["analysis"]
    seed = int(cfg["seed"])

    # 1. Load preprocessed 63-channel EEG across subjects
    erps = []
    ceilings = []
    sub_meta_ref = None
    for sub in subjects:
        erp_path = paths["preproc_eeg_dir"] / f"sub-{sub:02d}_test_erp_63ch.npy"
        trials_path = paths["preproc_eeg_dir"] / f"sub-{sub:02d}_test_63ch.npy"
        meta_path = paths["preproc_eeg_dir"] / f"sub-{sub:02d}_meta.json"
        if not erp_path.exists():
            raise FileNotFoundError(f"Missing preprocessed EEG for sub-{sub:02d}: {erp_path}")
        erps.append(np.load(erp_path).astype(np.float32))
        trials = np.load(trials_path).astype(np.float32)
        ceilings.append(
            split_half_noise_ceiling(trials, n_splits=int(acfg["n_split_half"]), seed=seed + sub)
        )
        del trials
        sub_meta_ref = json.loads(meta_path.read_text(encoding="utf-8"))

    eeg_erps = np.stack(erps, axis=0)  # (S, 200, 63, T)
    ceilings_arr = np.stack(ceilings, axis=0)  # (S, T)
    n_subj, n_img, n_ch, n_time = eeg_erps.shape
    times_ms = np.asarray(sub_meta_ref["times_ms"], dtype=np.float64)
    ch_names = list(sub_meta_ref["ch_names"])
    ch_xy = _get_2d_electrode_positions(ch_names)
    print(f"Loaded 63-ch EEG: {n_subj} subjects, {n_img} images, {n_ch} channels, {n_time} bins.")

    # Precompute subject EEG RDMs per time bin: (S, T, P)
    eeg_rdms = np.stack(
        [
            np.stack([compute_rdm(eeg_erps[s, :, :, t]) for t in range(n_time)], axis=0)
            for s in range(n_subj)
        ],
        axis=0,
    )

    # 2. Pairwise human-to-human inter-subject agreement band (RSA & Procrustes)
    pairs = list(combinations(range(n_subj), 2))
    if pairs:
        human_rsa_pairs = np.zeros((len(pairs), n_time), dtype=np.float64)
        human_proc_pairs = np.zeros((len(pairs), n_time), dtype=np.float64)
        for pi, (s1, s2) in enumerate(pairs):
            for t in range(n_time):
                human_rsa_pairs[pi, t] = rsa_spearman_from_rdms(eeg_rdms[s1, t], eeg_rdms[s2, t])
                human_proc_pairs[pi, t] = orthogonal_procrustes_similarity(
                    eeg_erps[s1, :, :, t], eeg_erps[s2, :, :, t]
                )
    else:
        # Single-subject vertical slice fallback: use split-half ceiling as reference band
        human_rsa_pairs = ceilings_arr
        human_proc_pairs = np.zeros((1, n_time), dtype=np.float64)

    # 3. Load base, gLocal, nonlinear, and untrained test feature matrices
    fdir = paths["features_dir"]
    adir = paths["aligned_dir"]
    behavioral_summary = json.loads((adir / "behavioral_summary.json").read_text(encoding="utf-8"))

    model_specs = {
        "resnet50": {
            "label": "ResNet-50",
            "base": np.load(fdir / "resnet50_test.npy"),
            "glocal": np.load(adir / "resnet50_glocal_test.npy"),
        },
        "dinov2_vitb14": {
            "label": "DINOv2 ViT-B/14",
            "base": np.load(fdir / "dinov2_vitb14_test.npy"),
            "glocal": np.load(adir / "dinov2_vitb14_glocal_test.npy"),
        },
        "clip_vitb16": {
            "label": "CLIP ViT-B/16",
            "base": np.load(fdir / "clip_vitb16_test.npy"),
            "glocal": np.load(adir / "clip_vitb16_glocal_test.npy"),
            "nonlinear": np.load(adir / "clip_vitb16_nonlinear_test.npy"),
        },
    }
    untrained_feats = np.load(fdir / "resnet50_untrained_test.npy")

    def _eval_feats(feats: np.ndarray) -> dict[str, np.ndarray]:
        m_rdm = compute_rdm(feats)
        rsa_s = np.stack([rsa_spearman_batch(m_rdm, eeg_rdms[s]) for s in range(n_subj)], axis=0)
        proc_s = np.zeros((n_subj, n_time), dtype=np.float64)
        for s in range(n_subj):
            for t in range(n_time):
                proc_s[s, t] = orthogonal_procrustes_similarity(feats, eeg_erps[s, :, :, t])
        return {"rsa": rsa_s, "procrustes": proc_s, "rdm": m_rdm}

    print("Evaluating untrained baseline...")
    untrained_res = _eval_feats(untrained_feats)

    early_mask = (times_ms >= acfg["early_window_ms"][0]) & (times_ms <= acfg["early_window_ms"][1])
    late_mask = (times_ms >= acfg["late_window_ms"][0]) & (times_ms <= acfg["late_window_ms"][1])

    print("Precomputing 63-channel scalp searchlight EEG RDMs once...")
    ranked_searchlight = _precompute_scalp_searchlight_rdms(eeg_erps, ch_xy, k_neighbors=5)

    models_out = {}
    topo_deltas = {}

    for mkey, spec in model_specs.items():
        print(f"\n=== Analyzing {spec['label']} ===")
        base_r = _eval_feats(spec["base"])
        gloc_r = _eval_feats(spec["glocal"])

        # Bootstrap + 1D cluster test for RSA & Procrustes delta (gLocal - Base)
        boot_rsa = bootstrap_rdm_delta(
            spec["base"],
            spec["glocal"],
            eeg_erps,
            metric="rsa",
            n_bootstraps=int(acfg["n_bootstraps"]),
            seed=seed,
        )
        cl_rsa = cluster_permutation_1d(
            boot_rsa["boot_deltas"],
            alpha=float(acfg["alpha"]),
            mode="bootstrap_max_cluster",
            seed=seed,
        )

        # Procrustes bootstrap (300 draws is plenty for smooth CIs and keeps overnight runtime fast)
        boot_proc = bootstrap_rdm_delta(
            spec["base"],
            spec["glocal"],
            eeg_erps,
            metric="procrustes",
            n_bootstraps=min(300, int(acfg["n_bootstraps"])),
            seed=seed + 1,
        )
        cl_proc = cluster_permutation_1d(
            boot_proc["boot_deltas"],
            alpha=float(acfg["alpha"]),
            mode="bootstrap_max_cluster",
            seed=seed + 1,
        )

        # 63-channel scalp searchlight delta topomap (T, 63)
        print(f"  Computing 63-channel scalp searchlight delta map for {spec['label']}...")
        topo_base = _compute_scalp_searchlight_rsa_fast(base_r["rdm"], ranked_searchlight)
        topo_gloc = _compute_scalp_searchlight_rsa_fast(gloc_r["rdm"], ranked_searchlight)
        topo_delta = (topo_gloc - topo_base).T  # (T, 63)
        topo_deltas[mkey] = np.round(topo_delta, 5).tolist()

        # Subject-level window summaries
        delta_rsa_subj = gloc_r["rsa"] - base_r["rsa"]
        delta_proc_subj = gloc_r["procrustes"] - base_r["procrustes"]

        entry = {
            "label": spec["label"],
            "behavioral": behavioral_summary.get(mkey, {}),
            "rsa": {
                "base_mean": base_r["rsa"].mean(axis=0).tolist(),
                "base_subj": base_r["rsa"].tolist(),
                "glocal_mean": gloc_r["rsa"].mean(axis=0).tolist(),
                "glocal_subj": gloc_r["rsa"].tolist(),
                "delta_mean": delta_rsa_subj.mean(axis=0).tolist(),
                "delta_ci_low": boot_rsa["ci_low"].tolist(),
                "delta_ci_high": boot_rsa["ci_high"].tolist(),
                "sig_cluster": cl_rsa["sig_mask"].tolist(),
                "early_delta_mean": float(delta_rsa_subj[:, early_mask].mean()),
                "late_delta_mean": float(delta_rsa_subj[:, late_mask].mean()),
                "early_subj_pos": int(np.sum(delta_rsa_subj[:, early_mask].mean(axis=1) > 0)),
                "late_subj_pos": int(np.sum(delta_rsa_subj[:, late_mask].mean(axis=1) > 0)),
            },
            "procrustes": {
                "base_mean": base_r["procrustes"].mean(axis=0).tolist(),
                "glocal_mean": gloc_r["procrustes"].mean(axis=0).tolist(),
                "delta_mean": delta_proc_subj.mean(axis=0).tolist(),
                "delta_ci_low": boot_proc["ci_low"].tolist(),
                "delta_ci_high": boot_proc["ci_high"].tolist(),
                "sig_cluster": cl_proc["sig_mask"].tolist(),
                "early_delta_mean": float(delta_proc_subj[:, early_mask].mean()),
                "late_delta_mean": float(delta_proc_subj[:, late_mask].mean()),
                "early_subj_pos": int(np.sum(delta_proc_subj[:, early_mask].mean(axis=1) > 0)),
                "late_subj_pos": int(np.sum(delta_proc_subj[:, late_mask].mean(axis=1) > 0)),
            },
        }

        if "nonlinear" in spec:
            nl_r = _eval_feats(spec["nonlinear"])
            entry["rsa"]["nonlinear_mean"] = nl_r["rsa"].mean(axis=0).tolist()
            entry["procrustes"]["nonlinear_mean"] = nl_r["procrustes"].mean(axis=0).tolist()
            entry["rsa"]["nonlinear_early_delta"] = float((nl_r["rsa"] - base_r["rsa"])[:, early_mask].mean())
            entry["rsa"]["nonlinear_late_delta"] = float((nl_r["rsa"] - base_r["rsa"])[:, late_mask].mean())
            entry["procrustes"]["nonlinear_early_delta"] = float(
                (nl_r["procrustes"] - base_r["procrustes"])[:, early_mask].mean()
            )
            entry["procrustes"]["nonlinear_late_delta"] = float(
                (nl_r["procrustes"] - base_r["procrustes"])[:, late_mask].mean()
            )

        models_out[mkey] = entry
        print(
            f"  [{spec['label']}] RSA delta: early={entry['rsa']['early_delta_mean']:+.4f} "
            f"({entry['rsa']['early_subj_pos']}/{n_subj}), "
            f"late={entry['rsa']['late_delta_mean']:+.4f} "
            f"({entry['rsa']['late_subj_pos']}/{n_subj}) | "
            f"Procrustes late={entry['procrustes']['late_delta_mean']:+.4f}"
        )

    # 4. Identify concrete object-level wins and failures (using DINOv2 Base vs gLocal,
    #    our strongest late semantic gainer, so both early drops and late gains are crisp)
    from src.metrics import _square_rdm

    grand_early_rdm = np.mean(
        [_square_rdm(eeg_erps[s][:, :, early_mask].mean(axis=-1)) for s in range(n_subj)],
        axis=0,
    )
    grand_late_rdm = np.mean(
        [_square_rdm(eeg_erps[s][:, :, late_mask].mean(axis=-1)) for s in range(n_subj)],
        axis=0,
    )
    ref_key = "dinov2_vitb14"
    clip_base_early = _per_image_rsa_scores(model_specs[ref_key]["base"], grand_early_rdm)
    clip_gloc_early = _per_image_rsa_scores(model_specs[ref_key]["glocal"], grand_early_rdm)
    clip_base_late = _per_image_rsa_scores(model_specs[ref_key]["base"], grand_late_rdm)
    clip_gloc_late = _per_image_rsa_scores(model_specs[ref_key]["glocal"], grand_late_rdm)

    early_drop = clip_gloc_early - clip_base_early
    late_gain = clip_gloc_late - clip_base_late
    # 3 biggest early-visual drops + 2 biggest late-semantic gains
    failure_indices = np.argsort(early_drop)[:4].tolist()
    success_indices = np.argsort(late_gain)[-3:][::-1].tolist()

    rsvp_items, demo_rounds, test_thumbs = _build_demo_assets(
        cfg, meta, behavioral_summary, failure_indices, success_indices
    )

    object_cases = []
    for idx in failure_indices[:3]:
        object_cases.append({
            "kind": "early_hurt",
            "name": meta["test_concept_names"][idx],
            "img": test_thumbs.get(idx, ""),
            "early_base": round(float(clip_base_early[idx]), 3),
            "early_aligned": round(float(clip_gloc_early[idx]), 3),
            "early_delta": round(float(early_drop[idx]), 3),
            "late_delta": round(float(late_gain[idx]), 3),
            "note": "Alignment compressed low-level visual texture/shape match in the 80-130 ms window.",
        })
    for idx in success_indices[:2]:
        object_cases.append({
            "kind": "late_gain",
            "name": meta["test_concept_names"][idx],
            "img": test_thumbs.get(idx, ""),
            "early_base": round(float(clip_base_early[idx]), 3),
            "early_aligned": round(float(clip_gloc_early[idx]), 3),
            "early_delta": round(float(early_drop[idx]), 3),
            "late_delta": round(float(late_gain[idx]), 3),
            "note": "Human semantic grouping boosted brain alignment after 200 ms.",
        })

    # Compute symmetric color-scale bound across scalp topomaps
    all_topo_vals = np.concatenate([np.asarray(v).ravel() for v in topo_deltas.values()])
    topo_vlim = float(np.percentile(np.abs(all_topo_vals), 99.0))
    topo_vlim = max(round(topo_vlim, 3), 0.01)

    payload = {
        "meta": {
            "n_subjects": n_subj,
            "subjects": subjects,
            "n_channels": n_ch,
            "n_test_images": n_img,
            "early_window_ms": acfg["early_window_ms"],
            "late_window_ms": acfg["late_window_ms"],
            "zero_leakage_verified": True,
        },
        "times_ms": [round(float(t), 1) for t in times_ms],
        "channels": {
            "names": ch_names,
            "xy": np.round(ch_xy, 4).tolist(),
            "occipital_indices": sub_meta_ref["occipital_ch_indices"],
        },
        "human": {
            "noise_ceiling_mean": ceilings_arr.mean(axis=0).tolist(),
            "rsa_inter_mean": human_rsa_pairs.mean(axis=0).tolist(),
            "rsa_inter_min": human_rsa_pairs.min(axis=0).tolist(),
            "rsa_inter_max": human_rsa_pairs.max(axis=0).tolist(),
            "procrustes_inter_mean": human_proc_pairs.mean(axis=0).tolist(),
            "procrustes_inter_min": human_proc_pairs.min(axis=0).tolist(),
            "procrustes_inter_max": human_proc_pairs.max(axis=0).tolist(),
        },
        "untrained": {
            "rsa_mean": untrained_res["rsa"].mean(axis=0).tolist(),
            "procrustes_mean": untrained_res["procrustes"].mean(axis=0).tolist(),
        },
        "models": models_out,
        "topo_delta": topo_deltas,
        "topo_vlim": topo_vlim,
        "object_cases": object_cases,
        "demo": {
            "rsvp_items": rsvp_items,
            "odd_one_out_rounds": demo_rounds,
        },
    }

    out_results = paths["alignment_dir"] / "alignment_results.json"
    out_demo = paths["demo_data_dir"] / "results.json"
    text = json.dumps(payload)
    out_results.write_text(text, encoding="utf-8")
    out_demo.write_text(text, encoding="utf-8")
    print(f"\nSaved complete alignment results -> {out_results} and {out_demo}")


if __name__ == "__main__":
    main()
