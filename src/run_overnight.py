#!/usr/bin/env python3
"""Single-command resumable overnight runner for the full NeuroAI EEG alignment study.

Usage:
    python src/run_overnight.py
    python src/run_overnight.py --subjects 1          # Quick Subject 01 vertical slice first
"""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _check_dependencies() -> None:
    required = ["numpy", "scipy", "sklearn", "matplotlib", "yaml", "PIL", "requests", "tqdm", "torch", "mne", "timm", "open_clip"]
    missing = [pkg for pkg in required if importlib.util.find_spec(pkg) is None]
    if missing:
        pip_names = ["open_clip_torch" if m == "open_clip" else m for m in missing]
        raise SystemExit(
            "Missing required packages before starting overnight run:\n"
            f"  pip install {' '.join(pip_names)}\n"
            "Install them once your other CPU/GPU job finishes, then re-run this script."
        )


def _run_step(label: str, cmd: list[str], log_file: Path) -> None:
    start = time.time()
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    banner = f"\n[{stamp}] >>> START: {label}\n    CMD: {' '.join(cmd)}\n"
    print(banner, flush=True)
    with log_file.open("a", encoding="utf-8") as lf:
        lf.write(banner)

    proc = subprocess.run(cmd, cwd=str(ROOT))
    elapsed = (time.time() - start) / 60.0
    if proc.returncode != 0:
        msg = f"[FAIL] {label} exited with code {proc.returncode} after {elapsed:.1f} min\n"
        print(msg, flush=True)
        with log_file.open("a", encoding="utf-8") as lf:
            lf.write(msg)
        raise SystemExit(proc.returncode)

    done = f"[DONE] {label} finished in {elapsed:.1f} min\n"
    print(done, flush=True)
    with log_file.open("a", encoding="utf-8") as lf:
        lf.write(done)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full resumable overnight pipeline.")
    parser.add_argument("--subjects", nargs="*", type=int, default=None, help="Optional subset of subjects")
    args = parser.parse_args()

    _check_dependencies()

    log_file = ROOT / "results" / "overnight_run.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    t0 = time.time()

    # 1. Pre-flight zero-leakage & metric invariance test
    _run_step("Pre-flight zero-leakage & metric tests", [py, "tests/test_no_leakage.py"], log_file)

    # 2. Download images & triplets, extract fp16 GPU features, train leak-free gLocal + residual MLP
    _run_step("Vision feature extraction & leak-free alignment", [py, "src/02_features_align.py"], log_file)

    # 3. Verify saved triplets on disk have zero leakage
    _run_step("Post-filter zero-leakage verification", [py, "tests/test_no_leakage.py"], log_file)

    # 4. Stream and preprocess 63-channel raw EEG one subject at a time
    eeg_cmd = [py, "src/01_preprocess_eeg.py"]
    if args.subjects:
        eeg_cmd.extend(["--subjects"] + [str(s) for s in args.subjects])
    _run_step("63-channel raw EEG MNE preprocessing", eeg_cmd, log_file)

    # 5. Time-resolved RSA, Procrustes, 63-ch topomaps, bootstrap stats & demo JSON export
    align_cmd = [py, "src/03_run_alignment.py"]
    if args.subjects:
        align_cmd.extend(["--subjects"] + [str(s) for s in args.subjects])
    _run_step("Time-resolved EEG alignment & demo JSON export", align_cmd, log_file)

    # 6. Publication-grade editorial figures
    _run_step("Generate 3 publication figures (PNG + SVG)", [py, "src/04_make_figures.py"], log_file)

    total_min = (time.time() - t0) / 60.0
    print(f"\nALL STAGES COMPLETE in {total_min:.1f} minutes ({total_min/60:.2f} hours).")
    print("Open demo/index.html via `python -m http.server 8000` -> http://localhost:8000/demo/")


if __name__ == "__main__":
    main()
