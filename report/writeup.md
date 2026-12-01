# When Does Human-Aligned AI Match a Human Brain?

Teaching a vision model to match human odd-one-out similarity judgments makes it group objects by meaning. Whether that behavioral alignment makes its internal representations more brain-like depends heavily on what the model already learned during pretraining, and when in the first 500 milliseconds you look.

Across 5 human subjects watching 200 held-out objects in 63-channel EEG (THINGS-EEG2), linear `gLocal` alignment boosted odd-one-out accuracy on 322,140 leak-free validation triplets for every backbone we tested (`DINOv2` +18.6 points, `ResNet-50` +9.9 points, `CLIP` +7.8 points). In the brain data, the three models split apart cleanly:

- **Self-supervised `DINOv2 ViT-B/14` improved reliably late in processing.** Early visual alignment (80 to 130 ms) stayed near zero (+0.007 RSA, 3/5 subjects). Between 200 and 450 ms, RSA climbed by +0.026 across all 5/5 subjects, peaking at +0.056 at 380 ms (base peak 0.017 to aligned peak 0.066), with a cluster-corrected significant window from 360 to 420 ms (`p < 0.05`). The gain held under baseline-corrected Orthogonal Procrustes (+0.018 late mean, +0.026 peak at 370 ms).
- **Language-pretrained `CLIP ViT-B/16` was already saturated.** Base CLIP peaked at 0.080 RSA at 350 ms before any behavioral training. Adding `gLocal` moved late RSA by only +0.003 (3/5 subjects, zero significant clusters). Training a 2-layer nonlinear residual MLP on the same triplets lifted behavioral accuracy slightly higher (61.9% vs 61.0%), yet added only +0.007 late RSA and dropped baseline-corrected Procrustes by -0.005.
- **ImageNet-supervised `ResNet-50` got worse.** Even though `gLocal` raised its behavioral odd-one-out accuracy from 49.4% to 59.3%, late EEG alignment dropped by -0.018 RSA (only 1/5 subjects improved; peak fell from 0.073 to 0.035) and fell by -0.009 on baseline-corrected Procrustes.

![Time-resolved RSA and baseline-corrected Orthogonal Procrustes across 63 channels](../results/figures/fig1_millisecond_split.png)

## Experimental Setup and Leakage Controls

Gifford et al.'s official preprocessed THINGS-EEG2 release discards 46 electrodes and retains 17 occipital channels. We streamed raw 63-channel EEG one subject at a time for Subjects 01 through 05, applied a 0.1 to 40 Hz zero-phase FIR bandpass filter to continuous recordings before epoching (-100 to 500 ms, baseline -100 to 0 ms, resampled to 100 Hz / 10 ms bins), and rejected catch trials. Multivariate noise normalization (MVNN) covariance matrices were estimated strictly from training trials per session and applied to the 200 test images (80 repeats each). Subject 01 reproduced Gifford's early occipital peak at 110 ms (split-half ceiling 0.442; 5-subject mean ceiling peaked at 0.595 at 110 ms).

Because images flashed at 5 Hz (100 ms on, 100 ms off), single-image power spectra are confounded by 5 Hz SSVEP entrainment and overlapping evoked responses. We skipped per-image spectral analysis and stuck strictly to time-resolved multivariate geometry: Spearman RSA and Orthogonal Procrustes, benchmarked against pairwise human-to-human agreement across all 10 subject pairs (peaking at 0.320 RSA at 120 ms) and a randomly initialized `ResNet-50` control.

Every behavioral triplet in the THINGS odd-one-out dataset containing any of the 200 EEG test concepts was stripped before training or hyperparameter selection, leaving 1,000,000 clean training triplets and 322,140 validation triplets across the 1,654 disjoint training concepts. An automated test (`tests/test_no_leakage.py`) verified zero concept overlap before and after filtering.

## What Happened Across the Scalp

To see where alignment changes appeared on the head, we ran a 5-channel spatial searchlight RSA at every electrode from 60 to 380 ms using thin-plate spline interpolation centered strictly at zero.

![63-channel scalp searchlight delta topomaps for DINOv2 and ResNet-50](../results/figures/fig2_scalp_wave.png)

For `DINOv2`, the early 100 ms posterior visual cortex stayed close to flat, while a broad positive wave built across bilateral temporal, occipital, and frontal electrodes by 320 to 380 ms. `ResNet-50` showed the opposite spatial pattern: posterior and parietal electrodes cooled sharply into negative deltas at 320 to 380 ms while only weak positive changes appeared frontally.

The untrained `ResNet-50` control confirmed our early-window check. It peaked at 0.069 RSA right at 110 ms, outscoring the trained penultimate layers of `DINOv2` (0.017), `CLIP` (0.044), and `ResNet-50` (0.032) during early sensory processing before dropping near zero after 150 ms. Early occipital EEG tracks low-level edges and contrast far better than late semantic layers do.

## Where Alignment Failed and Methodological Catches

Three findings stood out when we dug into failures rather than stopping at summary averages.

![Linear vs nonlinear CLIP adapter and held-out object trade-offs on DINOv2](../results/figures/fig3_linear_vs_nonlinear_and_failures.png)

1. **Behavioral gains do not guarantee neural gains.** On `ResNet-50`, `gLocal` added nearly 10 percentage points of human odd-one-out accuracy while cutting late EEG RSA in half. ImageNet cross-entropy already bends penultimate features toward 1,000 discrete object labels; linearly reweighting those distorted axes to fit triplet similarity broke alignment with continuous cortical patterns. By contrast, `DINOv2` started with unlabelled visual geometry, giving `gLocal` clean directions to amplify.
2. **Object-level trade-offs sit under the group mean.** Even inside `DINOv2`, our winning model, aligning representations hurt early 80 to 130 ms match on visually distinctive textures and shapes such as `snowshoe` (-0.328 early RSA), `gondola` (-0.303), and `duffel bag` (-0.266). The largest late semantic gains showed up on rich conceptual categories like `hamburger` (+0.283 late RSA) and `batter` (+0.234).
3. **Raw Orthogonal Procrustes carries a pre-stimulus dimensionality bias.** Without baseline correction, `gLocal` shifted Procrustes scores by -0.009 even between -100 and 0 ms, before any image appeared on screen, purely because regularization slightly altered the effective rank of the feature matrix. Subtracting each curve's own -100 to 0 ms pre-stimulus mean removed that artifact and exposed the true post-stimulus dynamics.

## Summary Table (n = 5 Subjects, 63 Channels, 200 Held-Out Concepts)

| Model | Odd-one-out val | Early RSA delta (80–130 ms) | Late RSA delta (200–450 ms) | Late Procrustes delta (baseline-corr.) |
|---|---:|---:|---:|---:|
| `DINOv2 ViT-B/14` (`gLocal`) | 41.4% -> 60.0% | +0.007 (3/5 subj) | **+0.026 (5/5 subj, p < 0.05 at 360–420 ms)** | **+0.018** |
| `CLIP ViT-B/16` (`gLocal`) | 53.2% -> 61.0% | +0.012 (3/5 subj) | +0.003 (3/5 subj) | +0.009 |
| `CLIP ViT-B/16` (Nonlinear MLP) | 53.2% -> 61.9% | +0.002 | +0.007 | -0.005 |
| `ResNet-50` (`gLocal`) | 49.4% -> 59.3% | -0.002 (2/5 subj) | -0.018 (1/5 subj) | -0.009 |

Even after alignment, every model sits well below pairwise human-to-human agreement in both early (0.320 RSA) and late (0.142 RSA) windows. Getting closer to human consistency likely requires hierarchical models that keep early sensory detail separate from late semantic grouping, something a single penultimate transform cannot easily do.
