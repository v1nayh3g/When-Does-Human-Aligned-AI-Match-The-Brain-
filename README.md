# When Does Human-Aligned AI Match a Human Brain?

Teaching a vision model to match human odd-one-out similarity judgments makes it group objects by meaning. Using 63-channel human EEG across 5 subjects and 200 held-out THINGS objects, this study tests **when** during the first 500 milliseconds (and **where** across the scalp) that alignment makes a model more brain-like, and where it stays flat or degrades.

**[Explore the 30-second interactive demo](https://v1nayh3g.github.io/When-Does-Human-Aligned-AI-Match-The-Brain-/)** · **[Read the 1.5-page write-up](report/writeup.md)**

![63-channel scalp searchlight delta topomaps for DINOv2 and ResNet-50](results/figures/fig2_scalp_wave.png)

## Headline Results

Every backbone improved sharply on 322,140 leak-free THINGS odd-one-out validation triplets, yet the three pretraining objectives split apart in human EEG:

| Model | Odd-one-out val | Early RSA delta (80–130 ms) | Late RSA delta (200–450 ms) | Late Procrustes (baseline-corr.) |
|---|---:|---:|---:|---:|
| `DINOv2 ViT-B/14` (`gLocal`) | 41.4% -> 60.0% | +0.007 (3/5 subj) | **+0.026 (5/5 subj, p < 0.05 at 360–420 ms)** | **+0.018** |
| `CLIP ViT-B/16` (`gLocal`) | 53.2% -> 61.0% | +0.012 (3/5 subj) | +0.003 (3/5 subj) | +0.009 |
| `CLIP ViT-B/16` (Nonlinear MLP) | 53.2% -> 61.9% | +0.002 | +0.007 | -0.005 |
| `ResNet-50` (`gLocal`) | 49.4% -> 59.3% | -0.002 (2/5 subj) | -0.018 (1/5 subj) | -0.009 |

- **Self-supervised `DINOv2` is the clear winner.** Early visual alignment stayed flat, while late semantic alignment climbed across all 5 subjects (peaking +0.056 RSA at 380 ms, cluster-corrected `p < 0.05` from 360 to 420 ms) and survived baseline-corrected Orthogonal Procrustes.
- **Vision-language `CLIP` was already saturated.** Base CLIP hit 0.080 late RSA before alignment; neither `gLocal` nor a nonlinear residual MLP added a significant late brain boost.
- **ImageNet-supervised `ResNet-50` got worse.** Behavioral accuracy rose +9.9 points while late EEG match dropped by -0.018 RSA and cooled posteriorly across the scalp.
- **Controls caught two traps.** An untrained `ResNet-50` beat every trained penultimate layer at 110 ms (0.069 RSA), and pre-stimulus (-100 to 0 ms) baseline correction removed a -0.009 finite-sample rank bias in raw Orthogonal Procrustes.

![Time-resolved RSA and baseline-corrected Orthogonal Procrustes across 63 channels](results/figures/fig1_millisecond_split.png)

## Why the Pipeline Is Scientifically Clean

- **Full 63-channel EEG:** Reprocesses raw THINGS-EEG2 recordings with MNE-Python (0.1 to 40 Hz FIR bandpass before epoching, -100 to 500 ms at 10 ms bins) instead of the official 17-channel occipital release, making whole-scalp searchlight topomaps possible.
- **Zero-leakage firewall:** Strips every THINGS behavioral triplet containing any of the 200 EEG test concepts before training or hyperparameter selection, and fits multivariate noise normalization (MVNN) strictly on training trials. Enforced by `tests/test_no_leakage.py`.
- **No invalid 5 Hz spectral claims:** The 5 Hz RSVP stream (100 ms on / 100 ms off) entrains a 5 Hz SSVEP and overlaps adjacent trials, so all analyses stay in the time-resolved multivariate domain.

![Linear vs nonlinear CLIP adapter and held-out object trade-offs on DINOv2](results/figures/fig3_linear_vs_nonlinear_and_failures.png)

## Reproduce Locally

Runs on a single 8 GB GPU laptop (tested on RTX 4070 Laptop). Raw 63-channel EEG archives (~11 to 13 GB per subject) stream one at a time and auto-delete after epoching, leaving ~2.3 GB on disk.

```bash
pip install -r requirements.txt
python tests/test_no_leakage.py
python src/run_overnight.py            # Full 5-subject run (~3.5 to 5 h)
# python src/run_overnight.py --subjects 1   # Fast single-subject slice
```

View the interactive demo locally (automatically loads local THINGS thumbnails if you ran the pipeline):

```bash
python -m http.server 8000
# Open http://localhost:8000/demo/
```

## Repository Map

- `configs/experiment.yaml`: Subjects, backbones, hyperparameters, and OSF/Figshare URLs.
- `src/metrics.py`: RSA, Orthogonal Procrustes, leak-free MVNN, split-half ceilings, and cluster tests.
- `src/01_preprocess_eeg.py`: 63-channel MNE preprocessing + Subject 01 Gifford occipital peak gate.
- `src/02_features_align.py`: Batched `fp16` feature extraction + leak-free `gLocal` and nonlinear residual MLP.
- `src/03_run_alignment.py`: Timecourses, 5-channel spatial searchlight scalp maps, bootstrap CIs, and `demo/data/results.json`.
- `src/04_make_figures.py`: Generates the three publication figures in `results/figures/`.
- `demo/index.html`: Self-contained interactive page (5 Hz RSVP loop, 6 odd-one-out rounds, synced 0 to 500 ms topomap and curves, failure strip).
- `report/writeup.md`: Concise 1.5-page visual write-up including failure modes.

## Data Licensing and Attribution

All original code, figures, and derived summary statistics in this repository are released under the **MIT License** (see [LICENSE](LICENSE)). External datasets are downloaded directly from their official archives during reproduction and are **not redistributed** here:

- **THINGS-EEG2:** Gifford, A. T., Dwivedi, K., Roig, G., & Cichy, R. M. (2022). *A large and rich EEG dataset for modeling human visual object recognition*. *NeuroImage*, 264, 119754. OSF `3jk45` (CC-BY 4.0).
- **THINGS Behavioral Triplets:** Hebart, M. N., et al. (2020, 2023). OSF `f5rn6` (CC0 Public Domain).
- **THINGS Object Images:** Copyright remains with the original image owners (research fair use only); no THINGS photographs are committed to this repository.
- **gLocal Alignment:** Muttenthaler, L., et al. (2023). *Improving neural network representations using human similarity judgments*. *NeurIPS 2023*.
