#!/usr/bin/env python3
"""Generate 3 publication-grade editorial figures (PNG + SVG) from alignment_results.json.

Strict palette & layout rules from AGENTS.md (audited with palette_audit.py):
- Warm off-white canvas: #FAF9F6
- Primary ink:           #141413
- Base model:            #2B5C8F (slate-blue)
- Human-aligned model:   #D94E34 (vermilion)
- Untrained baseline:    #6B7280 (dashed muted stone)
- Human inter-subject:   #0D9488 (translucent teal ribbon)
- Scalp delta topomaps:  RdBu_r centered strictly at 0 with thin-plate spline RBF interpolation
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from scipy.interpolate import RBFInterpolator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import load_config

PALETTE = {
    "bg": "#FAF9F6",
    "ink": "#141413",
    "muted": "#5C5B57",
    "spine": "#D8D5CE",
    "base": "#2B5C8F",
    "aligned": "#D94E34",
    "nonlinear": "#8F2D56",
    "untrained": "#6B7280",
    "human": "#0D9488",
}


def _apply_editorial_rc() -> None:
    plt.rcParams.update({
        "figure.facecolor": PALETTE["bg"],
        "axes.facecolor": PALETTE["bg"],
        "axes.edgecolor": PALETTE["spine"],
        "axes.linewidth": 0.9,
        "axes.labelcolor": PALETTE["ink"],
        "axes.titlecolor": PALETTE["ink"],
        "xtick.color": PALETTE["muted"],
        "ytick.color": PALETTE["muted"],
        "text.color": PALETTE["ink"],
        "font.family": "sans-serif",
        "font.sans-serif": ["Inter", "IBM Plex Sans", "DejaVu Sans"],
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.facecolor": PALETTE["bg"],
        "savefig.dpi": 300,
    })


def _draw_scalp_topomap(ax, xy: np.ndarray, values: np.ndarray, vlim: float, title: str):
    """Render a smooth thin-plate-spline 63-channel scalp topomap strictly centered at 0."""
    grid_n = 180
    gx = np.linspace(-1.02, 1.02, grid_n)
    gy = np.linspace(-1.02, 1.02, grid_n)
    XX, YY = np.meshgrid(gx, gy)
    mask = (XX ** 2 + YY ** 2) <= 0.98 ** 2

    rbf = RBFInterpolator(xy, values, kernel="thin_plate_spline", smoothing=0.05)
    pts = np.column_stack([XX[mask], YY[mask]])
    zi = np.full(XX.shape, np.nan, dtype=np.float64)
    zi[mask] = rbf(pts)

    norm = TwoSlopeNorm(vmin=-vlim, vcenter=0.0, vmax=vlim)
    im = ax.imshow(
        zi,
        extent=(-1.02, 1.02, -1.02, 1.02),
        origin="lower",
        cmap="RdBu_r",
        norm=norm,
        interpolation="bilinear",
    )

    # Head outline, nose, and ears
    ang = np.linspace(0, 2 * np.pi, 240)
    ax.plot(0.98 * np.cos(ang), 0.98 * np.sin(ang), color=PALETTE["ink"], lw=1.35)
    ax.plot([-0.14, 0.0, 0.14], [0.97, 1.13, 0.97], color=PALETTE["ink"], lw=1.35)
    ax.plot([-0.98, -1.07, -1.07, -0.98], [0.16, 0.10, -0.10, -0.16], color=PALETTE["ink"], lw=1.1)
    ax.plot([0.98, 1.07, 1.07, 0.98], [0.16, 0.10, -0.10, -0.16], color=PALETTE["ink"], lw=1.1)
    ax.scatter(xy[:, 0], xy[:, 1], s=5.5, color=PALETTE["ink"], alpha=0.32, linewidths=0)

    ax.set_xlim(-1.14, 1.14)
    ax.set_ylim(-1.10, 1.20)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=10, fontweight="semibold", pad=4)
    return im


def make_fig1_millisecond_split(data: dict, out_dir: Path) -> None:
    """Figure 1: RSA (left) & Baseline-Corrected Orthogonal Procrustes (right) across 3 backbones."""
    times = np.asarray(data["times_ms"])
    pre = times < 0
    # Order rows by scientific contrast: strong gain -> saturated -> negative transfer
    model_keys = [
        ("dinov2_vitb14", "DINOv2 ViT-B/14\n(Self-supervised)"),
        ("clip_vitb16", "CLIP ViT-B/16\n(Vision-language)"),
        ("resnet50", "ResNet-50\n(ImageNet supervised)"),
    ]
    metrics = [
        ("rsa", "RSA (Spearman r)"),
        ("procrustes", "Orthogonal Procrustes (baseline-corrected)"),
    ]

    fig, axes = plt.subplots(3, 2, figsize=(11.2, 8.8), sharex=True)
    fig.subplots_adjust(hspace=0.22, wspace=0.16, top=0.83, bottom=0.08, left=0.11, right=0.96)

    early = data["meta"]["early_window_ms"]
    late = data["meta"]["late_window_ms"]

    for row, (mkey, row_label) in enumerate(model_keys):
        mdata = data["models"][mkey]
        for col, (met, met_label) in enumerate(metrics):
            ax = axes[row, col]
            base = np.asarray(mdata[met]["base_mean"], dtype=np.float64)
            gloc = np.asarray(mdata[met]["glocal_mean"], dtype=np.float64)
            untr = np.asarray(data["untrained"][f"{met}_mean"], dtype=np.float64)
            sig = np.asarray(mdata[met]["sig_cluster"], dtype=bool)
            h_lo = np.asarray(data["human"][f"{met}_inter_min"], dtype=np.float64)
            h_hi = np.asarray(data["human"][f"{met}_inter_max"], dtype=np.float64)
            h_mu = np.asarray(data["human"][f"{met}_inter_mean"], dtype=np.float64)

            # Remove finite-sample dimensionality floor on Procrustes using pre-stimulus (-100..0 ms)
            if met == "procrustes":
                base = base - base[pre].mean()
                gloc = gloc - gloc[pre].mean()
                untr = untr - untr[pre].mean()
                h_shift = h_mu[pre].mean()
                h_mu = h_mu - h_shift
                h_lo = h_lo - h_shift
                h_hi = h_hi - h_shift

            ax.axvspan(early[0], early[1], color="#ECEAE3", alpha=0.85, zorder=0)
            ax.axvspan(late[0], late[1], color="#F6EFEA", alpha=0.7, zorder=0)
            ax.axvline(0, color=PALETTE["spine"], lw=1.0, ls=":", zorder=1)
            ax.axhline(0, color=PALETTE["spine"], lw=0.85, zorder=1)

            ax.fill_between(times, h_lo, h_hi, color=PALETTE["human"], alpha=0.15, zorder=2)
            ax.plot(times, h_mu, color=PALETTE["human"], lw=1.15, ls="-.", alpha=0.78, zorder=2)
            ax.plot(times, untr, color=PALETTE["untrained"], lw=1.3, ls="--", zorder=3)
            ax.plot(times, base, color=PALETTE["base"], lw=2.0, zorder=4)
            ax.plot(times, gloc, color=PALETTE["aligned"], lw=2.3, zorder=5)

            ax.fill_between(
                times, base, gloc, where=(gloc >= base),
                color=PALETTE["aligned"], alpha=0.12, interpolate=True, zorder=3,
            )
            ax.fill_between(
                times, base, gloc, where=(gloc < base),
                color=PALETTE["base"], alpha=0.12, interpolate=True, zorder=3,
            )

            # Show RSA cluster-corrected significance ticks (strictly post-stimulus)
            if met == "rsa":
                ax.set_ylim(-0.11, 0.56)
                sig_post = sig & (times >= 0)
                if sig_post.any():
                    ax.scatter(
                        times[sig_post],
                        np.full(sig_post.sum(), -0.075),
                        s=14, marker="s", color=PALETTE["aligned"], zorder=6,
                    )
                    ax.text(
                        times[sig_post].mean(), -0.098, "p < 0.05 cluster",
                        ha="center", va="top", fontsize=7.5, color=PALETTE["aligned"], fontweight="semibold",
                    )
            else:
                ax.set_ylim(-0.07, 0.48)

            # Compact window summary callout in top-right of each subplot
            early_mask = (times >= early[0]) & (times <= early[1])
            late_mask = (times >= late[0]) & (times <= late[1])
            d_early = float((gloc - base)[early_mask].mean())
            d_late = float((gloc - base)[late_mask].mean())
            sub_note = f" ({mdata[met]['late_subj_pos']}/5 subj)" if met == "rsa" else ""
            ax.text(
                0.98, 0.94,
                f"Early {d_early:+.3f} | Late {d_late:+.3f}{sub_note}",
                transform=ax.transAxes,
                ha="right", va="top", fontsize=8.0,
                color=PALETTE["aligned"] if d_late > 0.008 else (PALETTE["base"] if d_late < -0.008 else PALETTE["muted"]),
                fontweight="semibold" if abs(d_late) > 0.008 else "normal",
            )

            if row == 0:
                ax.set_title(met_label, fontsize=11, fontweight="bold", loc="left", pad=18)
                ax.text(
                    (early[0] + early[1]) / 2, 1.02, "Early (80-130 ms)",
                    transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=7.6, color=PALETTE["muted"],
                )
                ax.text(
                    (late[0] + late[1]) / 2, 1.02, "Late semantic (200-450 ms)",
                    transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=7.6, color=PALETTE["muted"],
                )
            if col == 0:
                ax.set_ylabel(row_label, fontsize=9.2, fontweight="semibold")
            if row == 2:
                ax.set_xlabel("Time from image onset (ms)", fontsize=9.5)

            ax.set_xlim(times[0], times[-1])
            ax.grid(axis="y", color=PALETTE["spine"], alpha=0.45, lw=0.6)

    n_sub = data["meta"]["n_subjects"]
    fig.suptitle(
        f"When Human Behavioral Alignment Matches 63-Channel EEG (n = {n_sub} subjects, 200 held-out objects)",
        fontsize=12.5, fontweight="bold", x=0.11, ha="left", y=0.96,
    )
    fig.text(
        0.11, 0.922,
        "Only self-supervised DINOv2 shows a consistent late semantic gain (5/5 subjects); CLIP is already saturated and ResNet-50 degrades.",
        fontsize=9.2, color=PALETTE["muted"],
    )

    legend_handles = [
        Line2D([0], [0], color=PALETTE["aligned"], lw=2.3, label="Human-aligned (gLocal)"),
        Line2D([0], [0], color=PALETTE["base"], lw=2.0, label="Base model"),
        Line2D([0], [0], color=PALETTE["untrained"], lw=1.4, ls="--", label="Untrained ResNet-50"),
        Patch(facecolor=PALETTE["human"], alpha=0.22, edgecolor=PALETTE["human"], label="Human inter-subject spread (10 pairs)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(0.105, 0.905),
        ncol=4,
        frameon=False,
        fontsize=8.8,
        columnspacing=1.5,
    )

    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"fig1_millisecond_split.{ext}")
    plt.close(fig)


def make_fig2_scalp_wave(data: dict, out_dir: Path) -> None:
    """Figure 2: 2-row 63-channel scalp delta topomap filmstrip (DINOv2 vs ResNet-50)."""
    times = np.asarray(data["times_ms"])
    xy = np.asarray(data["channels"]["xy"], dtype=np.float64)
    snap_ms = [60, 100, 160, 240, 320, 380]

    rows = [
        ("dinov2_vitb14", "DINOv2 ViT-B/14\n(Late gain)"),
        ("resnet50", "ResNet-50\n(Degrades)"),
    ]
    # Shared symmetric color scale across both rows for honest comparison
    vals_both = np.concatenate([
        np.asarray(data["topo_delta"]["dinov2_vitb14"]).ravel(),
        np.asarray(data["topo_delta"]["resnet50"]).ravel(),
    ])
    vlim = max(round(float(np.percentile(np.abs(vals_both), 99.0)), 3), 0.025)

    fig, axes = plt.subplots(2, len(snap_ms), figsize=(12.4, 5.2))
    fig.subplots_adjust(wspace=0.06, hspace=0.14, top=0.80, bottom=0.06, left=0.14, right=0.90)

    last_im = None
    for r_i, (mkey, rlabel) in enumerate(rows):
        topo = np.asarray(data["topo_delta"][mkey], dtype=np.float64)
        for c_i, ms in enumerate(snap_ms):
            ax = axes[r_i, c_i]
            idx = int(np.argmin(np.abs(times - ms)))
            title = f"{int(round(times[idx]))} ms" if r_i == 0 else ""
            last_im = _draw_scalp_topomap(ax, xy, topo[idx], vlim, title=title)
        fig.text(
            0.02, 0.62 if r_i == 0 else 0.24,
            rlabel,
            fontsize=9.5, fontweight="semibold", color=PALETTE["ink"], va="center", ha="left",
        )

    cax = fig.add_axes([0.92, 0.16, 0.015, 0.56])
    cbar = fig.colorbar(last_im, cax=cax)
    cbar.set_label("Local searchlight RSA delta (Aligned - Base)", fontsize=8.5, color=PALETTE["ink"])
    cbar.ax.tick_params(labelsize=8)

    fig.suptitle(
        "Where Alignment Gains Appear Across the 63-Channel Scalp",
        fontsize=12.5, fontweight="bold", x=0.02, ha="left", y=0.95,
    )
    fig.text(
        0.02, 0.885,
        "Thin-plate spline interpolation of 5-channel local searchlight RSA deltas (strictly centered at 0). Red = Aligned wins; blue = Base wins.",
        fontsize=9.0, color=PALETTE["muted"],
    )

    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"fig2_scalp_wave.{ext}")
    plt.close(fig)


def make_fig3_nonlinear_and_failures(data: dict, out_dir: Path) -> None:
    """Figure 3: Linear vs Nonlinear CLIP alignment + Concrete Object Wins & Hurts (DINOv2)."""
    clip = data["models"]["clip_vitb16"]
    cases = data["object_cases"]

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11.4, 4.7), gridspec_kw={"width_ratios": [1.0, 1.35]})
    fig.subplots_adjust(wspace=0.30, top=0.77, bottom=0.14, left=0.08, right=0.96)

    # Left: Early vs Late RSA delta for Linear gLocal vs Nonlinear Residual MLP (CLIP)
    windows = ["Early visual\n(80-130 ms)", "Late semantic\n(200-450 ms)"]
    x = np.arange(2)
    w = 0.30
    lin_vals = [clip["rsa"]["early_delta_mean"], clip["rsa"]["late_delta_mean"]]
    nl_vals = [clip["rsa"].get("nonlinear_early_delta", 0.0), clip["rsa"].get("nonlinear_late_delta", 0.0)]

    b1 = ax_l.bar(x - w / 2, lin_vals, width=w, color=PALETTE["aligned"], label="Linear gLocal (61.0% beh)")
    b2 = ax_l.bar(x + w / 2, nl_vals, width=w, color=PALETTE["nonlinear"], label="Nonlinear MLP (61.9% beh)")
    ax_l.axhline(0, color=PALETTE["ink"], lw=0.9)
    ax_l.set_xticks(x)
    ax_l.set_xticklabels(windows)
    ax_l.set_ylabel("Mean RSA delta vs Base CLIP")
    ymax_l = max(max(lin_vals), max(nl_vals)) * 1.32
    ax_l.set_ylim(min(0.0, min(lin_vals + nl_vals) * 1.2), ymax_l)
    ax_l.set_title("CLIP: Linear vs. Nonlinear Adapter", fontsize=10.5, fontweight="bold", loc="left", pad=12)
    ax_l.legend(frameon=False, fontsize=8.3, loc="upper right")
    ax_l.grid(axis="y", color=PALETTE["spine"], alpha=0.5, lw=0.6)

    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            va = "bottom" if val >= 0 else "top"
            offset = ymax_l * 0.025 if val >= 0 else -ymax_l * 0.025
            ax_l.text(
                bar.get_x() + bar.get_width() / 2,
                val + offset,
                f"{val:+.3f}",
                ha="center", va=va, fontsize=8.3, fontweight="semibold",
            )

    # Right: Object-level Early vs Late delta lollipop chart (DINOv2)
    names = [c["name"] for c in cases]
    e_deltas = [c["early_delta"] for c in cases]
    l_deltas = [c["late_delta"] for c in cases]
    y = np.arange(len(names))

    ax_r.axvline(0, color=PALETTE["ink"], lw=0.95)
    for i in range(len(names)):
        ax_r.plot([e_deltas[i], l_deltas[i]], [y[i], y[i]], color="#C7C4BC", lw=2.2, zorder=1)
    ax_r.scatter(e_deltas, y, color=PALETTE["base"], s=70, label="Early (80-130 ms)", zorder=3)
    ax_r.scatter(l_deltas, y, color=PALETTE["aligned"], s=70, label="Late (200-450 ms)", zorder=4)

    ax_r.set_yticks(y)
    ax_r.set_yticklabels(names, fontsize=9.2)
    ax_r.invert_yaxis()
    ax_r.set_ylim(len(names) - 0.35, -0.75)
    ax_r.set_xlabel("Per-object RSA delta (Aligned - Base DINOv2)")
    ax_r.set_title("Held-Out Objects: Early Visual Loss vs. Late Semantic Gain", fontsize=10.5, fontweight="bold", loc="left", pad=12)
    ax_r.legend(frameon=False, fontsize=8.5, loc="upper right", ncol=2)
    ax_r.grid(axis="x", color=PALETTE["spine"], alpha=0.5, lw=0.6)

    fig.suptitle(
        "Mechanisms and Failure Modes on Held-Out THINGS Concepts",
        fontsize=12.5, fontweight="bold", x=0.08, ha="left", y=0.94,
    )
    fig.text(
        0.08, 0.875,
        "Nonlinear adaptation adds only +0.003 late RSA on CLIP; on DINOv2, semantically rich foods gain late while textured shapes lose early.",
        fontsize=9.0, color=PALETTE["muted"],
    )

    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"fig3_linear_vs_nonlinear_and_failures.{ext}")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate final editorial figures.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "experiment.yaml"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    res_path = cfg["resolved_paths"]["alignment_dir"] / "alignment_results.json"
    if not res_path.exists():
        raise FileNotFoundError(f"Run 03_run_alignment.py first: missing {res_path}")

    data = json.loads(res_path.read_text(encoding="utf-8"))
    out_dir = cfg["resolved_paths"]["figures_dir"]
    _apply_editorial_rc()

    make_fig1_millisecond_split(data, out_dir)
    make_fig2_scalp_wave(data, out_dir)
    make_fig3_nonlinear_and_failures(data, out_dir)
    print(f"Generated 3 polished editorial figures (PNG + SVG) in {out_dir}")


if __name__ == "__main__":
    main()
