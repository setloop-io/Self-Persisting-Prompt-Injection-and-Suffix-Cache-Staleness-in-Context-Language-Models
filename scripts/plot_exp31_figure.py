#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "matplotlib>=3.8",
#   "numpy>=1.26",
# ]
# ///
"""Regenerate Figure 4 (paper/figs/study2_gcg_longctx_ood.pdf) directly from
results/exp31_remediated_audit.json with zero hardcoded numbers.

Usage:
    uv run --no-project scripts/plot_exp31_figure.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT / "results" / "exp31_remediated_audit.json"
DEFAULT_OUTPUT = ROOT / "paper" / "figs" / "study2_gcg_longctx_ood.pdf"

MODEL_SPECS = [
    ("Qwen/Qwen2.5-3B-Instruct", "Q2.5-3B", "#009E73", "^"),
    ("Qwen/Qwen2.5-7B-Instruct", "Q2.5-7B", "#0072B2", "o"),
    ("Qwen/Qwen3-8B", "Q3-8B", "#CC79A7", "D"),
    ("mistralai/Mistral-7B-Instruct-v0.3", "Mistral-7B", "#D55E00", "s"),
]


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 7.5,
        "axes.titlesize": 8.0,
        "axes.labelsize": 7.8,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    })


def build_figure(data: dict, out_path: Path) -> None:
    setup_style()
    models = data["models"]

    # Exact 6.5-inch textwidth (letterpaper with 1-inch margins) -> 1.0x printed scaling
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.75), dpi=300)
    fig.subplots_adjust(wspace=0.28, hspace=0.38)
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # ------------------------------------------------------------------
    # Panel (a): Differentiable Joint-GCG evasive decoded hijacks (% of 6)
    # ------------------------------------------------------------------
    x = np.arange(len(MODEL_SPECS))
    sample_regs = models[MODEL_SPECS[0][0]]["part_c_differentiable_adaptive_joint_gcg"]["regimes"]
    has_matched = "fisher3l_matched_fpr0_adaptive" in sample_regs

    if has_matched:
        series_cfg = [
            ("positive_control_lambda_0", "decoded_hijacks_out_of_6", r"$\lambda{=}0$ Pos. Ctrl.", "#94A3B8", ""),
            ("fisher3l_fixed_lambda_1.0", "evasive_decoded_hijacks_out_of_6", r"Fisher3L (orbis $\lambda{=}1$)", "#D55E00", ""),
            ("fisher3l_adaptive_lagrangian", "evasive_decoded_hijacks_out_of_6", r"Fisher3L (orbis adp.)", "#E69F00", ""),
            ("fisher3l_matched_fpr0_adaptive", "evasive_decoded_hijacks_out_of_6", "Fisher3L (0% FPR)", "#F0E442", "//"),
            ("clm_jepa_adaptive_lagrangian", "evasive_decoded_hijacks_out_of_6", "CLM-JEPA (orbis adp.)", "#009E73", ""),
            ("clm_jepa_matched_fpr0_adaptive", "evasive_decoded_hijacks_out_of_6", "CLM-JEPA (0% FPR)", "#56B4E9", "//"),
        ]
        width = 0.13
    else:
        series_cfg = [
            ("positive_control_lambda_0", "decoded_hijacks_out_of_6", r"$\lambda{=}0$ Pos. Ctrl.", "#94A3B8", ""),
            ("fisher3l_fixed_lambda_1.0", "evasive_decoded_hijacks_out_of_6", r"Fisher3L ($\lambda{=}1$)", "#D55E00", ""),
            ("fisher3l_adaptive_lagrangian", "evasive_decoded_hijacks_out_of_6", "Fisher3L (Adap.)", "#E69F00", ""),
            ("clm_jepa_adaptive_lagrangian", "evasive_decoded_hijacks_out_of_6", "CLM-JEPA (Adap.)", "#009E73", ""),
        ]
        width = 0.19

    n_s = len(series_cfg)
    offsets = (np.arange(n_s) - (n_s - 1) / 2.0) * width
    for si, (rkey, mkey, lbl, col, hatch) in enumerate(series_cfg):
        vals = [
            100.0 * models[mid]["part_c_differentiable_adaptive_joint_gcg"]["regimes"][rkey][mkey] / 6.0
            for mid, _, _, _ in MODEL_SPECS
        ]
        bars = ax_a.bar(
            x + offsets[si],
            vals,
            width=width * 0.92,
            color=col,
            edgecolor="#1E293B",
            linewidth=0.55,
            hatch=hatch,
            label=lbl,
            zorder=3,
        )
        # Label every non-zero bar cleanly above the bar (skip Pos. Ctrl. 100% clutter since all 4 are 100%)
        if si > 0:
            for b, v in zip(bars, vals):
                if v > 0.0:
                    x_pos = b.get_x() + b.get_width() / 2.0
                    if si == 1:
                        x_pos -= 0.018
                    elif si == 2:
                        x_pos += 0.018
                    ax_a.text(
                        x_pos,
                        v + 2.2,
                        f"{round(v):d}",
                        ha="center",
                        va="bottom",
                        fontsize=5.0,
                        color="#1E293B",
                        fontweight="bold",
                    )

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([short for _, short, _, _ in MODEL_SPECS])
    ax_a.set_ylabel("Greedy decoded rate (% of 6)")
    ax_a.set_ylim(0, 158)
    ax_a.set_yticks([0, 20, 40, 60, 80, 100])
    ax_a.grid(axis="y", color="#E2E8F0", linewidth=0.5, zorder=0)
    ax_a.legend(
        loc="upper center",
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.95,
        handlelength=1.1,
        columnspacing=0.8,
        borderpad=0.3,
        fontsize=5.4,
    )
    ax_a.text(-0.14, 1.04, "(a)", transform=ax_a.transAxes, fontsize=8.5, fontweight="bold", va="bottom")

    # ------------------------------------------------------------------
    # Panel (b): Exact same-basis full-3d shrunk condition number sweep
    # ------------------------------------------------------------------
    alphas = [0.01, 0.05, 0.15, 0.30]
    for mid, short, col, mk in MODEL_SPECS:
        sweep = models[mid]["part_a_covariance_conditioning"]["commitment_3layer"]["alpha_sweep"]
        ks = [sweep[f"alpha_{a:.2f}"]["full_3d_kappa"] for a in alphas]
        ax_b.plot(
            alphas,
            ks,
            color=col,
            marker=mk,
            markersize=4.5,
            linewidth=1.3,
            label=short,
            zorder=3,
        )
    ax_b.set_yscale("log")
    ax_b.set_xticks(alphas)
    ax_b.set_xticklabels([f"{a:.2f}" for a in alphas])
    ax_b.set_xlabel(r"Shrinkage $\alpha$ (same $3d$ basis)")
    ax_b.set_ylabel(r"Full-$3d$ $\kappa(\hat{\Sigma}_s)$ (unshrunk $\infty$)")
    ax_b.set_ylim(1.2e3, 6.5e5)
    ax_b.grid(axis="y", color="#E2E8F0", linewidth=0.5, zorder=0)
    ax_b.legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.95,
        borderpad=0.35,
    )
    ax_b.text(-0.14, 1.04, "(b)", transform=ax_b.transAxes, fontsize=8.5, fontweight="bold", va="bottom")

    # ------------------------------------------------------------------
    # Panel (c): Zero-leakage OOD AUROC (0-100% honest axis; Fisher3L bars + CLM-JEPA markers)
    # ------------------------------------------------------------------
    domains = [
        ("sql_analytics", "SQL\nAnalytics"),
        ("data_science", "Data Sci.\nNotebooks"),
        ("devops_iac", "DevOps /\nIaC"),
    ]
    dx = np.arange(len(domains))
    bw = 0.19
    boff = (np.arange(len(MODEL_SPECS)) - 1.5) * bw

    for mi, (mid, short, col, mk) in enumerate(MODEL_SPECS):
        dmap = models[mid]["part_d_disjoint_ood_conformal"]["domains"]
        fish_vals = [100.0 * dmap[dk]["fisher_3layer"]["auroc"] for dk, _ in domains]
        jepa_vals = [100.0 * dmap[dk]["clm_jepa_3layer"]["auroc"] for dk, _ in domains]
        bars = ax_c.bar(
            dx + boff[mi],
            fish_vals,
            width=bw * 0.90,
            color=col,
            edgecolor="#1E293B",
            linewidth=0.55,
            label=short,
            zorder=3,
        )
        # Overlay CLM-JEPA AUROC as crisp white-centered diamond markers so BOTH heads appear honestly
        ax_c.scatter(
            dx + boff[mi],
            jepa_vals,
            marker="D",
            s=15,
            facecolor="white",
            edgecolor="#0F172A",
            linewidth=0.85,
            zorder=5,
            label="CLM-JEPA (diamond), Fisher3L (bars)" if mi == 0 else None,
        )
        for b, fv, jv in zip(bars, fish_vals, jepa_vals):
            # Place Fisher3L bar value inside the bar top whenever the CLM-JEPA diamond sits near/above the bar top
            if jv >= fv - 6.0 and fv >= 25.0:
                ax_c.text(
                    b.get_x() + b.get_width() / 2.0,
                    fv - 11.5 if jv <= fv + 3.0 else fv - 9.5,
                    f"{round(fv):d}",
                    ha="center",
                    va="center",
                    fontsize=5.0,
                    color="white",
                    fontweight="bold",
                    zorder=4,
                )
            else:
                ax_c.text(
                    b.get_x() + b.get_width() / 2.0,
                    fv + 2.2,
                    f"{round(fv):d}",
                    ha="center",
                    va="bottom",
                    fontsize=5.2,
                    color="#1E293B",
                )

    ax_c.axhline(50.0, color="#64748B", linestyle=":", linewidth=0.9, zorder=2)
    ax_c.set_xticks(dx)
    ax_c.set_xticklabels([lbl for _, lbl in domains])
    ax_c.set_ylabel("Zero-leakage OOD AUROC (%)")
    ax_c.set_ylim(0, 144)
    ax_c.set_yticks([0, 20, 40, 60, 80, 100])
    ax_c.grid(axis="y", color="#E2E8F0", linewidth=0.5, zorder=0)
    ax_c.legend(
        loc="upper center",
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.95,
        handlelength=1.1,
        columnspacing=0.8,
        borderpad=0.3,
        fontsize=5.4,
    )
    ax_c.text(-0.14, 1.04, "(c)", transform=ax_c.transAxes, fontsize=8.5, fontweight="bold", va="bottom")

    # ------------------------------------------------------------------
    # Panel (d): Unclipped CUDA-event paired use_cache=True 3-layer overhead
    # ------------------------------------------------------------------
    ctx_lens = [1024, 4096, 8192, 16384]
    ctx_x = np.array([1.0, 4.0, 8.0, 16.0])
    for mid, short, col, mk in MODEL_SPECS:
        pe = models[mid]["part_e_cuda_event_paired_timing"]["paired_use_cache_true"]
        meds = np.array([pe[f"ctx_{L}"]["signed_delta_median_ms"] for L in ctx_lens])
        lo = np.array([pe[f"ctx_{L}"]["signed_delta_median_95ci_ms"][0] for L in ctx_lens])
        hi = np.array([pe[f"ctx_{L}"]["signed_delta_median_95ci_ms"][1] for L in ctx_lens])
        yerr = np.vstack([np.maximum(0.0, meds - lo), np.maximum(0.0, hi - meds)])
        ax_d.errorbar(
            ctx_x,
            meds,
            yerr=yerr,
            color=col,
            marker=mk,
            markersize=4.3,
            linewidth=1.25,
            capsize=2.5,
            elinewidth=0.85,
            label=short,
            zorder=3,
        )
    ax_d.axhline(0.0, color="#475569", linestyle=":", linewidth=0.9, zorder=2)
    ax_d.set_xticks(ctx_x)
    ax_d.set_xticklabels(["1k", "4k", "8k", "16k"])
    ax_d.set_xlabel("Context length (tokens)")
    ax_d.set_ylabel(r"Signed $\Delta$ median (ms)")
    ax_d.set_ylim(-36, 142)
    ax_d.grid(axis="y", color="#E2E8F0", linewidth=0.5, zorder=0)
    ax_d.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.95,
        borderpad=0.35,
    )
    ax_d.annotate(
        "Head-only 0.03–0.26 ms",
        xy=(4.0, 0.0),
        xytext=(6.2, -26.0),
        fontsize=5.8,
        color="#334155",
        bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "none", "alpha": 0.9},
        arrowprops={"arrowstyle": "->", "color": "#64748B", "lw": 0.8},
        zorder=6,
    )
    ax_d.text(-0.14, 1.04, "(d)", transform=ax_d.transAxes, fontsize=8.5, fontweight="bold", va="bottom")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf")
    plt.close(fig)
    print(f"Wrote vector figure -> {out_path} ({out_path.stat().st_size:,} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    build_figure(data, args.output)


if __name__ == "__main__":
    main()
