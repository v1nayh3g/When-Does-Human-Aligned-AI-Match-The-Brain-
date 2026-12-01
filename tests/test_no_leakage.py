"""Automated zero-leakage firewall and metric sanity tests.

Runs fast on CPU only (no GPU required).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics import (
    apply_mvnn_whitening,
    cluster_permutation_1d,
    compute_rdm,
    filter_leak_free_triplets,
    fit_mvnn_whitening,
    orthogonal_procrustes_similarity,
    rsa_spearman,
    rsa_spearman_batch,
    split_half_noise_ceiling,
)


def test_triplet_leakage_firewall_synthetic():
    rng = np.random.default_rng(0)
    triplets = rng.integers(0, 1854, size=(50_000, 3))
    held_out = set(range(10, 210))  # 200 test concepts

    clean = filter_leak_free_triplets(triplets, held_out)
    assert clean.shape[1] == 3
    assert len(clean) < len(triplets)
    clean_concepts = set(np.unique(clean).tolist())
    assert len(clean_concepts & held_out) == 0, "Leaked test concept found in filtered triplets!"


def test_real_image_metadata_zero_concept_overlap():
    """Verify the actual downloaded THINGS-EEG2 metadata has 0 overlap (1654 train + 200 test = 1854)."""
    meta_path = ROOT / "data" / "meta" / "image_metadata.npy"
    if not meta_path.exists():
        return
    meta = np.load(meta_path, allow_pickle=True).item()
    train_ids = {int(x.split("_")[0]) - 1 for x in meta["train_img_concepts_THINGS"]}
    test_ids = {int(x.split("_")[0]) - 1 for x in meta["test_img_concepts_THINGS"]}

    assert len(train_ids) == 1654
    assert len(test_ids) == 200
    assert len(train_ids & test_ids) == 0
    assert len(train_ids | test_ids) == 1854

    # If filtered triplets exist on disk, assert zero leakage there too
    filtered_path = ROOT / "data" / "triplets" / "trainset_leak_free.npy"
    if filtered_path.exists():
        saved_triplets = np.load(filtered_path)
        assert len(set(np.unique(saved_triplets).tolist()) & test_ids) == 0


def test_rsa_invariances():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((50, 32))
    # Random orthogonal rotation Q
    Q, _ = np.linalg.qr(rng.standard_normal((32, 32)))
    assert np.isclose(rsa_spearman(X, X), 1.0, atol=1e-6)
    assert np.isclose(rsa_spearman(X, 3.5 * X), 1.0, atol=1e-6)
    # Orthogonal rotation changes row-wise correlation slightly unless mean-centered per row,
    # while Euclidean RDM is strictly rotation invariant:
    assert np.isclose(rsa_spearman(X, X @ Q, metric="euclidean"), 1.0, atol=1e-6)

    # Batch RSA matches scalar RSA
    rdm_m = compute_rdm(X)
    Y_seq = rng.standard_normal((5, 50, 16))
    target_rdms = np.stack([compute_rdm(Y_seq[t]) for t in range(5)], axis=0)
    batch_scores = rsa_spearman_batch(rdm_m, target_rdms)
    for t in range(5):
        assert np.isclose(batch_scores[t], rsa_spearman(X, Y_seq[t]), atol=1e-6)


def test_orthogonal_procrustes_invariance_and_stretch_sensitivity():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((60, 24))
    Q, _ = np.linalg.qr(rng.standard_normal((24, 24)))
    shift = rng.standard_normal((1, 24)) * 10.0

    # Strictly invariant to rotation, isotropic scaling, and translation
    assert np.isclose(orthogonal_procrustes_similarity(X, 4.2 * (X @ Q) + shift), 1.0, atol=1e-6)

    # Strictly sensitive to non-orthogonal feature reweighting (the exact effect of gLocal!)
    weights = np.linspace(0.05, 5.0, 24)
    X_stretched = X * weights[None, :]
    sim_stretched = orthogonal_procrustes_similarity(X, X_stretched)
    assert 0.5 < sim_stretched < 0.98, f"Expected Procrustes < 1 under anisotropic stretch, got {sim_stretched}"


def test_mvnn_strictly_fit_on_train_and_whitens_channels():
    rng = np.random.default_rng(3)
    n_cond, n_rep, n_ch, n_time = 20, 2, 12, 40
    # Correlated spatial noise across channels
    A = rng.standard_normal((n_ch, n_ch))
    raw_train = np.einsum("ij,crjt->crit", A, rng.standard_normal((n_cond, n_rep, n_ch, n_time)))
    raw_test = np.einsum("ij,crjt->crit", A, rng.standard_normal((10, 4, n_ch, n_time)))

    W = fit_mvnn_whitening(raw_train, dim="epochs")
    assert W.shape == (n_ch, n_ch)
    assert np.allclose(W, W.T, atol=1e-6)

    white_train = apply_mvnn_whitening(raw_train, W)
    white_test = apply_mvnn_whitening(raw_test, W)
    assert white_train.shape == raw_train.shape
    assert white_test.shape == raw_test.shape

    # Check empirical channel covariance is now close to identity on train
    flat = white_train.transpose(0, 1, 3, 2).reshape(-1, n_ch)
    cov_after = np.cov(flat.T)
    assert np.mean(np.abs(cov_after - np.eye(n_ch))) < 0.15


def test_noise_ceiling_and_cluster_stats_smoke():
    rng = np.random.default_rng(4)
    # Signal + small noise should give high split-half reliability
    signal = rng.standard_normal((30, 1, 10, 15))
    trials = signal + 0.25 * rng.standard_normal((30, 8, 10, 15))
    ceil = split_half_noise_ceiling(trials, n_splits=5, seed=4)
    assert ceil.shape == (15,)
    assert np.all(ceil > 0.7)

    # Cluster test catches injected positive bump at bins 10..20
    boot = rng.normal(0.0, 0.01, size=(200, 30))
    boot[:, 10:20] += 0.05
    res = cluster_permutation_1d(boot, alpha=0.05, mode="bootstrap_max_cluster", seed=4)
    assert res["sig_mask"][12:18].all()
    assert not res["sig_mask"][:5].any()


if __name__ == "__main__":
    test_triplet_leakage_firewall_synthetic()
    test_real_image_metadata_zero_concept_overlap()
    test_rsa_invariances()
    test_orthogonal_procrustes_invariance_and_stretch_sensitivity()
    test_mvnn_strictly_fit_on_train_and_whitens_channels()
    test_noise_ceiling_and_cluster_stats_smoke()
    print("ALL ZERO-LEAKAGE AND METRIC TESTS PASSED.")
