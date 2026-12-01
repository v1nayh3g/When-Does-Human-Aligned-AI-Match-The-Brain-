#!/usr/bin/env python3
"""Stream and preprocess raw 63-channel THINGS-EEG2 data one subject at a time.

Key differences from Gifford et al.'s official 17-channel preprocessed release:
1. Retains all 63 scalp EEG channels for whole-scalp topomaps.
2. Fits MVNN whitening strictly on training trials (zero test-set leakage).
3. Verifies Subject 01 reproduces the ~100-120 ms occipital peak before scaling.
4. Deletes raw zip/npy archives after each subject completes to save disk space.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics import apply_mvnn_whitening, fit_mvnn_whitening, split_half_noise_ceiling
from src.utils import download_file, extract_zip, load_config


def _find_session_files(sub_dir: Path, kind: str) -> list[Path]:
    """Locate raw_eeg_{kind}.npy across sessions sorted by session index."""
    matches = sorted(sub_dir.rglob(f"raw_eeg_{kind}.npy"))
    if not matches:
        raise FileNotFoundError(f"Could not find raw_eeg_{kind}.npy under {sub_dir}")
    return matches


def _epoch_session(
    raw_npy_path: Path,
    cfg_eeg: dict,
    max_rep: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Load one raw session dict, filter 63 EEG channels, epoch, resample, and sort."""
    import mne

    mne.set_log_level("WARNING")
    payload = np.load(raw_npy_path, allow_pickle=True).item()
    ch_names = list(payload["ch_names"])
    sfreq = float(payload["sfreq"])
    ch_types = list(payload["ch_types"])
    raw_data = payload["raw_eeg_data"]
    del payload

    info = mne.create_info(ch_names, sfreq, ch_types)
    raw = mne.io.RawArray(raw_data, info)
    del raw_data

    # Extract events before dropping stim channel; reject blink/catch target trials (99999)
    events = mne.find_events(raw, stim_channel="stim", verbose=False)
    events = events[events[:, 2] != 99999]

    # Keep ALL 63 scalp EEG channels (unlike Gifford's 17-channel occipital subset)
    raw.pick("eeg")

    # Filter continuous Raw before epoching to avoid edge artifacts (Luck, 2014)
    raw.filter(
        l_freq=cfg_eeg["l_freq"],
        h_freq=cfg_eeg["h_freq"],
        method="fir",
        fir_design="firwin",
        verbose=False,
    )

    epochs = mne.Epochs(
        raw,
        events,
        tmin=cfg_eeg["tmin"],
        tmax=cfg_eeg["tmax"],
        baseline=tuple(cfg_eeg["baseline"]),
        preload=True,
        verbose=False,
    )
    del raw

    # Resample epochs directly so event alignment stays exact
    if cfg_eeg["sfreq"] < sfreq:
        epochs.resample(cfg_eeg["sfreq"], verbose=False)

    eeg_ch_names = list(epochs.info["ch_names"])
    times = epochs.times.astype(np.float32)
    data = epochs.get_data(copy=False).astype(np.float32)
    ev_codes = epochs.events[:, 2]
    del epochs

    unique_conds = np.unique(ev_codes)
    rng = np.random.default_rng(seed)
    n_cond = len(unique_conds)
    n_ch, n_time = data.shape[1], data.shape[2]
    sorted_data = np.zeros((n_cond, max_rep, n_ch, n_time), dtype=np.float32)

    for i, cond in enumerate(unique_conds):
        idx = np.where(ev_codes == cond)[0]
        if len(idx) >= max_rep:
            chosen = rng.choice(idx, size=max_rep, replace=False)
        else:
            # Rare edge case if a session dropped 1 repeat
            chosen = rng.choice(idx, size=max_rep, replace=True)
        sorted_data[i] = data[chosen]

    del data
    return sorted_data, unique_conds, eeg_ch_names, times


def preprocess_subject(sub: int, cfg: dict) -> dict:
    """Download, preprocess, verify, and cache one subject's 63-channel test EEG."""
    paths = cfg["resolved_paths"]
    cfg_eeg = cfg["eeg"]
    seed = int(cfg["seed"])

    out_trials = paths["preproc_eeg_dir"] / f"sub-{sub:02d}_test_63ch.npy"
    out_erp = paths["preproc_eeg_dir"] / f"sub-{sub:02d}_test_erp_63ch.npy"
    out_meta = paths["preproc_eeg_dir"] / f"sub-{sub:02d}_meta.json"

    if out_trials.exists() and out_erp.exists() and out_meta.exists():
        print(f"[skip] Subject {sub:02d} already preprocessed -> {out_erp.name}")
        return json.loads(out_meta.read_text(encoding="utf-8"))

    url = cfg["urls"]["raw_eeg_figshare"][sub]
    zip_path = paths["raw_eeg_dir"] / f"sub-{sub:02d}.zip"
    extract_dir = paths["raw_eeg_dir"] / f"sub-{sub:02d}"

    print(f"\n=== Subject {sub:02d}: Downloading raw 63-channel EEG ===")
    download_file(url, zip_path, desc=f"sub-{sub:02d}.zip (63-ch raw)")
    print(f"=== Subject {sub:02d}: Extracting archive ===")
    extract_zip(zip_path, extract_dir)

    test_files = _find_session_files(extract_dir, "test")
    train_files = _find_session_files(extract_dir, "training")
    n_ses = min(len(test_files), len(train_files), int(cfg_eeg["n_sessions"]))
    if n_ses == 0:
        raise RuntimeError(f"No matching train/test sessions found for sub-{sub:02d}")

    whitened_test_sessions = []
    ch_names_ref: list[str] = []
    times_ref: np.ndarray | None = None

    for s in range(n_ses):
        print(f"  [sub-{sub:02d} ses-{s+1:02d}/{n_ses}] Epoching training trials for leak-free MVNN...")
        train_sorted, _, ch_names, times = _epoch_session(
            train_files[s], cfg_eeg, max_rep=2, seed=seed + sub * 10 + s
        )
        # Fit MVNN strictly on training trials ONLY (zero test-set leakage!)
        # 500 conditions x 2 reps = 1000 epochs gives rock-solid 63x63 Ledoit-Wolf cov
        W_mvnn = fit_mvnn_whitening(
            train_sorted,
            dim=cfg_eeg["mvnn_dim"],
            max_conditions=500,
            seed=seed + sub * 10 + s,
        )
        del train_sorted
        gc.collect()

        print(f"  [sub-{sub:02d} ses-{s+1:02d}/{n_ses}] Epoching & whitening 200 test images (63 ch)...")
        test_sorted, test_conds, ch_names_t, times_t = _epoch_session(
            test_files[s], cfg_eeg, max_rep=20, seed=seed + sub * 100 + s
        )
        assert ch_names == ch_names_t, "Channel mismatch between train and test sessions!"
        assert len(test_conds) == 200, f"Expected 200 test conditions, got {len(test_conds)}"

        # Ensure conditions are sorted 1..200 matching image_metadata.npy order
        order = np.argsort(test_conds)
        test_sorted = test_sorted[order]
        white_test = apply_mvnn_whitening(test_sorted, W_mvnn)
        whitened_test_sessions.append(white_test)
        ch_names_ref = ch_names
        times_ref = times_t
        del test_sorted
        gc.collect()

    # Concatenate sessions along repetition axis -> (200, 80, 63, T)
    merged_test = np.concatenate(whitened_test_sessions, axis=1)
    del whitened_test_sessions

    # Shuffle repetitions deterministically across sessions
    rng = np.random.default_rng(seed + sub)
    perm = rng.permutation(merged_test.shape[1])
    merged_test = merged_test[:, perm]

    # Save trial-level float16 (for split-half ceilings) and ERP float32 (for fast RSA/Procrustes)
    erp_test = merged_test.mean(axis=1).astype(np.float32)
    np.save(out_trials, merged_test.astype(np.float16))
    np.save(out_erp, erp_test)

    # Gifford 17-channel occipital sanity check
    occ_pat = re.compile(cfg_eeg["occipital_regex"])
    occ_idx = [i for i, ch in enumerate(ch_names_ref) if occ_pat.match(ch)]
    ceil_occ = split_half_noise_ceiling(merged_test[:, :, occ_idx, :], n_splits=10, seed=seed)
    ceil_all = split_half_noise_ceiling(merged_test, n_splits=10, seed=seed)
    times_ms = (times_ref * 1000.0).tolist()
    peak_occ_idx = int(np.argmax(ceil_occ))
    peak_occ_ms = float(times_ms[peak_occ_idx])
    peak_occ_val = float(ceil_occ[peak_occ_idx])

    print(
        f"  [sub-{sub:02d} sanity check] {len(ch_names_ref)} channels saved | "
        f"17-ch occipital ceiling peak = {peak_occ_val:.3f} at {peak_occ_ms:.0f} ms | "
        f"63-ch max ceiling = {float(np.max(ceil_all)):.3f}"
    )
    if sub == 1 and not (70.0 <= peak_occ_ms <= 200.0 and peak_occ_val > 0.25):
        raise RuntimeError(
            f"Subject 01 Gifford sanity gate FAILED: occipital peak {peak_occ_val:.3f} "
            f"at {peak_occ_ms:.0f} ms (expected >0.25 around 100-120 ms)."
        )

    meta = {
        "subject": sub,
        "n_channels": len(ch_names_ref),
        "ch_names": ch_names_ref,
        "occipital_ch_indices": occ_idx,
        "occipital_ch_names": [ch_names_ref[i] for i in occ_idx],
        "times_ms": times_ms,
        "n_test_images": int(merged_test.shape[0]),
        "n_test_repeats": int(merged_test.shape[1]),
        "occipital_peak_ms": peak_occ_ms,
        "occipital_peak_ceiling": peak_occ_val,
        "full63_peak_ceiling": float(np.max(ceil_all)),
        "mvnn_leak_free": True,
    }
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Clean up raw archive to keep disk light
    if cfg_eeg.get("delete_raw_after_preproc", True):
        if extract_dir.exists():
            shutil.rmtree(extract_dir, ignore_errors=True)
        if zip_path.exists():
            zip_path.unlink(missing_ok=True)
        print(f"  [sub-{sub:02d}] Cleaned up raw zip/extracted files.")

    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess 63-channel THINGS-EEG2 subjects.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "experiment.yaml"))
    parser.add_argument("--subjects", nargs="*", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    subjects = args.subjects or list(cfg["eeg"]["subjects"])
    for sub in subjects:
        preprocess_subject(sub, cfg)


if __name__ == "__main__":
    main()
