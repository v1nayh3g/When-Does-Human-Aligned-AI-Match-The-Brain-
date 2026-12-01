"""Core mathematical metrics, leak-free filters, and MVNN utilities.

All functions operate on plain NumPy arrays so they can be unit-tested
without GPU dependencies.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import rankdata, spearmanr
from sklearn.covariance import ledoit_wolf


def filter_leak_free_triplets(
    triplets: np.ndarray,
    held_out_concepts: Iterable[int],
) -> np.ndarray:
    """Remove every behavioral triplet containing any held-out EEG test concept.

    Parameters
    ----------
    triplets : np.ndarray of shape (M, 3), int
        0-based THINGS concept indices [pair_a, pair_b, odd_one_out].
    held_out_concepts : iterable of int
        0-based concept indices reserved for EEG testing (200 concepts).

    Returns
    -------
    np.ndarray of shape (M_clean, 3)
        Strictly filtered triplets with zero overlap against held_out_concepts.
    """
    triplets = np.asarray(triplets, dtype=np.int64)
    if triplets.ndim != 2 or triplets.shape[1] != 3:
        raise ValueError(f"Expected triplets shape (M, 3), got {triplets.shape}")
    held_out_arr = np.asarray(sorted(set(int(c) for c in held_out_concepts)), dtype=np.int64)
    if held_out_arr.size == 0:
        return triplets.copy()
    mask = ~np.isin(triplets, held_out_arr).any(axis=1)
    return triplets[mask]


def compute_rdm(X: np.ndarray, metric: str = "correlation") -> np.ndarray:
    """Compute condensed upper-triangle RDM vector of shape (N*(N-1)//2,)."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 3:
        raise ValueError(f"Expected 2D matrix (N>=3, D), got {X.shape}")
    if metric == "correlation":
        # Guard against zero-variance rows
        X_centered = X - X.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(X_centered, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        X_unit = X_centered / norms
        corr = X_unit @ X_unit.T
        iu = np.triu_indices(X.shape[0], k=1)
        return np.clip(1.0 - corr[iu], 0.0, 2.0)
    return pdist(X, metric=metric)


def rsa_spearman(X: np.ndarray, Y: np.ndarray, metric: str = "correlation") -> float:
    """Spearman rank correlation between the RDMs of X and Y."""
    rdm_x = compute_rdm(X, metric=metric)
    rdm_y = compute_rdm(Y, metric=metric)
    rho, _ = spearmanr(rdm_x, rdm_y)
    return float(rho) if np.isfinite(rho) else 0.0


def rsa_spearman_from_rdms(rdm_a: np.ndarray, rdm_b: np.ndarray) -> float:
    """Fast Spearman correlation between two condensed RDM vectors."""
    ra = rankdata(rdm_a)
    rb = rankdata(rdm_b)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = np.linalg.norm(ra) * np.linalg.norm(rb)
    if denom == 0.0:
        return 0.0
    return float(np.dot(ra, rb) / denom)


def rsa_spearman_batch(model_rdm: np.ndarray, target_rdms: np.ndarray) -> np.ndarray:
    """Vectorized Spearman RSA between one model RDM (P,) and many target RDMs (T, P)."""
    rm = rankdata(model_rdm)
    rm -= rm.mean()
    rm_norm = np.linalg.norm(rm)
    if rm_norm == 0.0:
        return np.zeros(target_rdms.shape[0], dtype=np.float64)

    out = np.empty(target_rdms.shape[0], dtype=np.float64)
    for t in range(target_rdms.shape[0]):
        rt = rankdata(target_rdms[t])
        rt -= rt.mean()
        denom = rm_norm * np.linalg.norm(rt)
        out[t] = float(np.dot(rm, rt) / denom) if denom > 0.0 else 0.0
    return out


def orthogonal_procrustes_similarity(X: np.ndarray, Y: np.ndarray) -> float:
    """Normalized Orthogonal Procrustes shape similarity in [0, 1].

    Computes max_{Q^T Q = I} <X_n Q, Y_n>_F = ||X_n^T Y_n||_* (nuclear norm),
    after centering samples and normalizing each representation by its Frobenius norm.
    Invariant to translation, isotropic scaling, and orthogonal rotation, but
    sensitive to non-orthogonal stretches such as gLocal.
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if X.shape[0] != Y.shape[0]:
        raise ValueError(f"Sample mismatch: X has {X.shape[0]}, Y has {Y.shape[0]}")

    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    nx = np.linalg.norm(Xc, ord="fro")
    ny = np.linalg.norm(Yc, ord="fro")
    if nx == 0.0 or ny == 0.0:
        return 0.0
    Xn = Xc / nx
    Yn = Yc / ny
    # Cross-covariance SVD (smaller dimension wins automatically)
    s = np.linalg.svd(Xn.T @ Yn, compute_uv=False)
    return float(np.clip(np.sum(s), 0.0, 1.0))


def fit_mvnn_whitening(
    train_epochs: np.ndarray,
    dim: str = "epochs",
    max_conditions: int | None = None,
    seed: int = 42,
) -> np.ndarray:
    """Fit Multivariate Noise Normalization (MVNN) whitening matrix strictly on training data.

    Parameters
    ----------
    train_epochs : np.ndarray of shape (n_cond, n_rep, n_ch, n_time)
        Training EEG epochs for one recording session.
    dim : {'epochs', 'time'}
        'epochs' estimates channel covariance across timepoints inside each epoch
        (well-conditioned even with 2 repeats/session, matching Gifford et al. 2022).
        'time' estimates covariance across repetitions at each timepoint.
    max_conditions : int or None
        Optional random subsample of training conditions for speed without losing stability.
    seed : int
        Random seed if subsampling conditions.

    Returns
    -------
    whitening : np.ndarray of shape (n_ch, n_ch)
        Symmetric inverse square-root covariance matrix Sigma^{-1/2}.
    """
    if train_epochs.ndim != 4:
        raise ValueError(f"Expected 4D array (cond, rep, ch, time), got {train_epochs.shape}")
    n_cond, n_rep, n_ch, n_time = train_epochs.shape

    cond_indices = np.arange(n_cond)
    if max_conditions is not None and max_conditions < n_cond:
        rng = np.random.default_rng(seed)
        cond_indices = rng.choice(n_cond, size=max_conditions, replace=False)

    sigma_accum = np.zeros((n_ch, n_ch), dtype=np.float64)
    count = 0

    if dim == "epochs":
        for i in cond_indices:
            for r in range(n_rep):
                # Shape (n_time, n_ch): samples=timepoints, features=channels
                cov, _ = ledoit_wolf(train_epochs[i, r].T)
                sigma_accum += cov
                count += 1
    elif dim == "time":
        if n_rep < 2:
            raise ValueError("dim='time' requires at least 2 repetitions per condition.")
        for i in cond_indices:
            for t in range(n_time):
                cov, _ = ledoit_wolf(train_epochs[i, :, :, t])
                sigma_accum += cov
                count += 1
    else:
        raise ValueError(f"Unknown mvnn dim '{dim}'; choose 'epochs' or 'time'.")

    sigma = sigma_accum / max(count, 1)
    # Symmetric inverse square root via eigendecomposition
    eigvals, eigvecs = np.linalg.eigh(sigma)
    eigvals = np.maximum(eigvals, 1e-8)
    inv_sqrt = (eigvecs * (1.0 / np.sqrt(eigvals))) @ eigvecs.T
    return inv_sqrt.astype(np.float64)


def apply_mvnn_whitening(epochs: np.ndarray, whitening: np.ndarray) -> np.ndarray:
    """Apply pre-fit whitening matrix (n_ch, n_ch) to epochs (..., n_ch, n_time)."""
    # einsum keeps arbitrary leading dims (cond, rep) intact
    return np.einsum("ij,...jt->...it", whitening, epochs, optimize=True).astype(np.float32)


def split_half_noise_ceiling(
    test_trials: np.ndarray,
    n_splits: int = 20,
    seed: int = 42,
) -> np.ndarray:
    """Spearman-Brown corrected split-half RDM reliability per time bin.

    Parameters
    ----------
    test_trials : np.ndarray of shape (n_img, n_rep, n_ch, n_time)
    """
    n_img, n_rep, _, n_time = test_trials.shape
    if n_rep < 2:
        raise ValueError("Need at least 2 repetitions for split-half noise ceiling.")
    rng = np.random.default_rng(seed)
    half = n_rep // 2
    ceilings = np.zeros((n_splits, n_time), dtype=np.float64)

    for s in range(n_splits):
        perm = rng.permutation(n_rep)
        erp_a = test_trials[:, perm[:half]].mean(axis=1)
        erp_b = test_trials[:, perm[half : 2 * half]].mean(axis=1)
        for t in range(n_time):
            r = rsa_spearman(erp_a[:, :, t], erp_b[:, :, t])
            r_pos = max(r, 0.0)
            ceilings[s, t] = (2.0 * r_pos) / (1.0 + r_pos) if r_pos > 0.0 else 0.0

    return ceilings.mean(axis=0)


def _compress_to_row_space(X: np.ndarray) -> np.ndarray:
    """Losslessly compress (N, D) with D > N to (N, N) preserving exact Procrustes geometry."""
    X = np.asarray(X, dtype=np.float64)
    if X.shape[1] <= X.shape[0]:
        return X
    u, s, _ = np.linalg.svd(X, full_matrices=False)
    return u * s[None, :]


def bootstrap_rdm_delta(
    model_base_feats: np.ndarray,
    model_aligned_feats: np.ndarray,
    eeg_group_erps: np.ndarray,
    metric: str = "rsa",
    n_bootstraps: int = 1000,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Paired image-level bootstrap over the 200 held-out test images.

    Parameters
    ----------
    model_base_feats : (N, D1)
    model_aligned_feats : (N, D2)
    eeg_group_erps : (S, N, C, T)
        Subject-level trial-averaged ERPs on the N=200 test images.
    metric : {'rsa', 'procrustes'}

    Returns
    -------
    dict with mean_delta, ci_low, ci_high, p_values (two-sided, Holm/cluster-ready).
    """
    rng = np.random.default_rng(seed)
    n_subj, n_img, _, n_time = eeg_group_erps.shape

    if metric == "rsa":
        base_full = _square_rdm(model_base_feats)
        aln_full = _square_rdm(model_aligned_feats)
        eeg_sq = np.zeros((n_time, n_img, n_img), dtype=np.float32)
        for t in range(n_time):
            subj_rdms = [_square_rdm(eeg_group_erps[s, :, :, t]) for s in range(n_subj)]
            eeg_sq[t] = np.mean(subj_rdms, axis=0)

        iu = np.triu_indices(n_img, k=1)
        boot_deltas = np.zeros((n_bootstraps, n_time), dtype=np.float64)

        try:
            import torch

            use_cuda_rsa = torch.cuda.is_available()
        except Exception:
            use_cuda_rsa = False

        if use_cuda_rsa:
            import torch

            dev = torch.device("cuda")
            base_t = torch.from_numpy(base_full).to(dev)
            aln_t = torch.from_numpy(aln_full).to(dev)
            eeg_t = torch.from_numpy(eeg_sq).to(dev)  # (T, N, N)
            iu0_t = torch.from_numpy(iu[0]).to(dev)
            iu1_t = torch.from_numpy(iu[1]).to(dev)

            def _rank_rows_gpu(mat: torch.Tensor) -> torch.Tensor:
                order = torch.argsort(mat, dim=-1)
                ranks = torch.empty_like(mat)
                arange = torch.arange(mat.shape[-1], device=mat.device, dtype=mat.dtype).expand_as(order)
                ranks.scatter_(-1, order, arange)
                ranks = ranks - ranks.mean(dim=-1, keepdim=True)
                return ranks / torch.linalg.norm(ranks, dim=-1, keepdim=True).clamp_min(1e-12)

            with torch.no_grad():
                for b in range(n_bootstraps):
                    idx = rng.integers(0, n_img, size=n_img)
                    idx_t = torch.from_numpy(idx).to(dev)
                    r_idx = idx_t[iu0_t]
                    c_idx = idx_t[iu1_t]
                    valid = r_idx != c_idx
                    r_v = r_idx[valid]
                    c_v = c_idx[valid]

                    rb_u = _rank_rows_gpu(base_t[r_v, c_v].unsqueeze(0)).squeeze(0)
                    ra_u = _rank_rows_gpu(aln_t[r_v, c_v].unsqueeze(0)).squeeze(0)
                    re_u = _rank_rows_gpu(eeg_t[:, r_v, c_v])  # (T, P_valid)
                    boot_deltas[b] = (re_u @ (ra_u - rb_u)).cpu().numpy()
        else:
            for b in range(n_bootstraps):
                idx = rng.integers(0, n_img, size=n_img)
                valid = idx[iu[0]] != idx[iu[1]]
                rows = idx[iu[0][valid]]
                cols = idx[iu[1][valid]]

                rb = rankdata(base_full[rows, cols])
                rb -= rb.mean()
                rb_norm = np.linalg.norm(rb)

                ra = rankdata(aln_full[rows, cols])
                ra -= ra.mean()
                ra_norm = np.linalg.norm(ra)

                e_mat = eeg_sq[:, rows, cols]  # (T, P_valid)
                re_mat = np.apply_along_axis(rankdata, 1, e_mat)
                re_mat -= re_mat.mean(axis=1, keepdims=True)
                re_norms = np.linalg.norm(re_mat, axis=1)
                re_norms = np.where(re_norms == 0.0, 1.0, re_norms)

                rsa_a = (re_mat @ ra) / (re_norms * ra_norm) if ra_norm > 0 else 0.0
                rsa_b = (re_mat @ rb) / (re_norms * rb_norm) if rb_norm > 0 else 0.0
                boot_deltas[b] = rsa_a - rsa_b
    elif metric == "procrustes":
        # Exact lossless row-space compression: (N, D) -> (N, min(N, D))
        base_c = _compress_to_row_space(model_base_feats).astype(np.float32)
        aln_c = _compress_to_row_space(model_aligned_feats).astype(np.float32)
        eeg_concat = eeg_group_erps.transpose(1, 0, 2, 3).reshape(n_img, -1, n_time)
        eeg_c = np.stack(
            [_compress_to_row_space(eeg_concat[:, :, t]).astype(np.float32) for t in range(n_time)],
            axis=0,
        )  # (T, N, K)

        boot_deltas = np.zeros((n_bootstraps, n_time), dtype=np.float64)
        try:
            import torch

            use_cuda = torch.cuda.is_available()
        except Exception:
            use_cuda = False

        if use_cuda:
            import torch

            dev = torch.device("cuda")
            base_t = torch.from_numpy(base_c).to(dev)
            aln_t = torch.from_numpy(aln_c).to(dev)
            eeg_t = torch.from_numpy(eeg_c).to(dev)  # (T, N, K)

            def _batch_proc(x_sub: torch.Tensor, y_batch: torch.Tensor) -> torch.Tensor:
                xc = x_sub - x_sub.mean(dim=0, keepdim=True)
                xn = xc / torch.linalg.norm(xc).clamp_min(1e-12)
                yc = y_batch - y_batch.mean(dim=1, keepdim=True)
                yn = yc / torch.linalg.norm(yc, dim=(1, 2), keepdim=True).clamp_min(1e-12)
                # (T, D_x, K)
                cross = torch.matmul(xn.T.unsqueeze(0), yn)
                return torch.linalg.svdvals(cross).sum(dim=-1).clamp(0.0, 1.0)

            with torch.no_grad():
                for b in range(n_bootstraps):
                    idx = rng.integers(0, n_img, size=n_img)
                    idx_t = torch.from_numpy(idx).to(dev)
                    yb = eeg_t[:, idx_t, :]
                    pa = _batch_proc(aln_t[idx_t], yb)
                    pb = _batch_proc(base_t[idx_t], yb)
                    boot_deltas[b] = (pa - pb).cpu().numpy()
        else:
            for b in range(n_bootstraps):
                idx = rng.integers(0, n_img, size=n_img)
                xb = base_c[idx]
                xa = aln_c[idx]
                for t in range(n_time):
                    ye = eeg_c[t, idx, :]
                    boot_deltas[b, t] = (
                        orthogonal_procrustes_similarity(xa, ye)
                        - orthogonal_procrustes_similarity(xb, ye)
                    )
    else:
        raise ValueError(f"Unsupported metric '{metric}'")

    ci_low = np.percentile(boot_deltas, 2.5, axis=0)
    ci_high = np.percentile(boot_deltas, 97.5, axis=0)
    # Two-sided bootstrap p-value per time bin
    p_pos = (np.sum(boot_deltas <= 0.0, axis=0) + 1.0) / (n_bootstraps + 1.0)
    p_neg = (np.sum(boot_deltas >= 0.0, axis=0) + 1.0) / (n_bootstraps + 1.0)
    p_two = np.minimum(1.0, 2.0 * np.minimum(p_pos, p_neg))

    return {
        "mean_delta": boot_deltas.mean(axis=0),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_two_sided": p_two,
        "boot_deltas": boot_deltas,
    }


def cluster_permutation_1d(
    boot_or_subject_deltas: np.ndarray,
    alpha: float = 0.05,
    n_permutations: int = 2000,
    seed: int = 42,
    mode: str = "bootstrap_max_cluster",
) -> dict[str, np.ndarray]:
    """1D temporal cluster correction controlling family-wise error across time bins.

    - mode='signflip': exact/Monte-Carlo sign-flip cluster test over subjects (N, T).
      Best when N >= 8 subjects.
    - mode='bootstrap_max_cluster': centers bootstrap distribution around 0 to form the
      null max-cluster-mass distribution (works cleanly even with N = 5 subjects).
    """
    arr = np.asarray(boot_or_subject_deltas, dtype=np.float64)
    n_rows, n_time = arr.shape
    rng = np.random.default_rng(seed)

    def _cluster_masses(t_vec: np.ndarray, thresh: float) -> tuple[list[np.ndarray], np.ndarray]:
        clusters = []
        masses = []
        for sign in (1.0, -1.0):
            above = (sign * t_vec) > thresh
            i = 0
            while i < n_time:
                if above[i]:
                    j = i
                    while j < n_time and above[j]:
                        j += 1
                    idx = np.arange(i, j)
                    clusters.append(idx)
                    masses.append(float(np.sum(np.abs(t_vec[idx]))))
                    i = j
                else:
                    i += 1
        return clusters, np.asarray(masses, dtype=np.float64)

    if mode == "signflip":
        mean = arr.mean(axis=0)
        se = arr.std(axis=0, ddof=1) / np.sqrt(n_rows)
        t_obs = np.divide(mean, se, out=np.zeros_like(mean), where=se > 1e-12)
        thresh = 2.0
        obs_clusters, obs_masses = _cluster_masses(t_obs, thresh)

        null_max = np.zeros(n_permutations, dtype=np.float64)
        for p in range(n_permutations):
            flips = rng.choice([-1.0, 1.0], size=(n_rows, 1))
            perm = arr * flips
            pm = perm.mean(axis=0)
            pse = perm.std(axis=0, ddof=1) / np.sqrt(n_rows)
            tp = np.divide(pm, pse, out=np.zeros_like(pm), where=pse > 1e-12)
            _, pmasses = _cluster_masses(tp, thresh)
            null_max[p] = pmasses.max() if pmasses.size > 0 else 0.0
    elif mode == "bootstrap_max_cluster":
        # arr has shape (B, T) of bootstrap deltas
        mean = arr.mean(axis=0)
        sd = arr.std(axis=0, ddof=1)
        t_obs = np.divide(mean, sd, out=np.zeros_like(mean), where=sd > 1e-12)
        thresh = 1.96
        obs_clusters, obs_masses = _cluster_masses(t_obs, thresh)

        # Center bootstrap draws around 0 to obtain null z-curves
        z_null = np.divide(arr - mean[None, :], sd[None, :], out=np.zeros_like(arr), where=sd[None, :] > 1e-12)
        null_max = np.zeros(n_rows, dtype=np.float64)
        for b in range(n_rows):
            _, pmasses = _cluster_masses(z_null[b], thresh)
            null_max[b] = pmasses.max() if pmasses.size > 0 else 0.0
    else:
        raise ValueError(f"Unknown mode '{mode}'")

    sig_mask = np.zeros(n_time, dtype=bool)
    cluster_pvals = np.ones(n_time, dtype=np.float64)
    for cl_idx, mass in zip(obs_clusters, obs_masses):
        pval = (np.sum(null_max >= mass) + 1.0) / (null_max.size + 1.0)
        cluster_pvals[cl_idx] = np.minimum(cluster_pvals[cl_idx], pval)
        if pval < alpha:
            sig_mask[cl_idx] = True

    return {
        "t_obs": t_obs,
        "sig_mask": sig_mask,
        "cluster_pvals": cluster_pvals,
    }


def _square_rdm(X: np.ndarray) -> np.ndarray:
    Xc = X - X.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(Xc, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    Xu = Xc / norms
    rdm = 1.0 - (Xu @ Xu.T)
    np.fill_diagonal(rdm, 0.0)
    return np.clip(rdm, 0.0, 2.0).astype(np.float32)
