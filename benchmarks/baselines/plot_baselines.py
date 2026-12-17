"""Generate publication-grade external baseline comparison figures:
  1. figures/v014_baseline_comparison.{png,pdf}  (Main Fig. 2 — Dense 14-dataset × 7-peer 6-axis benchmark)
  2. figures/v014_atlas89k_comparison.{png,pdf}  (Main Fig. 4 — 89,267-cell Gastrulation Atlas scalability panel)
  3. figures/v014_labeling_vs_dynamo.{png,pdf}   (Main Fig. 5 — Stage 3 metabolic labeling vs Dynamo 1.4.1)

Reads `results/baselines/stage1_all_summary.json`, `results/baselines/stage3_dynamo_summary.json`,
and `results/v014_upgrades_summary.json`.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
from benchmarks.common.paths import BENCH_ROOT as _BENCH_ROOT, SCRATCH_DIR as _SCRATCH_DIR  # noqa: E402

import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

ROOT = _BENCH_ROOT
RES = ROOT / "results/baselines"
FIG = ROOT / "figures"

# Core 4 directional datasets (used for +shared_norm causal ladder & 3-seed stochastic checks)
CORE4_DATASETS = [
    ("pancreas", "Pancreas\n(3.7k, 7t)"),
    ("erythroid_full", "Erythroid\n(9.8k, 4t)"),
    ("gastrulation_e75", "Gastr. E7.5\n(7.2k, 5t)"),
    ("bonemarrow", "Bone Marrow\n(5.8k, 14t)"),
]

# 9 Held-Out Huang et al. (Genome Biology 2026) directional/cycle datasets
HUANG9_DATASETS = [
    ("forebrain", "Forebrain\n(1.7k, 3t)"),
    ("retina", "Retina\n(2.7k, 4t)"),
    ("hindbrain_pons", "Hindbrain\n(6.3k, 2t)"),
    ("small_intestine", "Small Int.\n(7.2k, 11t)"),
    ("hematopoiesis", "Hematop.\n(6.6k, 7t)"),
    ("dentategyrus", "Dentate G.\n(2.9k, 4t)"),
    ("scnt_neurons", "scNT Neur.\n(3.1k, 4t)"),
    ("fucci_rpe1", "FUCCI RPE1\n(5.4k, 4c)"),
    ("rpe_phase", "RPE Phase\n(3.6k, 3c)"),
]

ALL13_DIR = CORE4_DATASETS + HUANG9_DATASETS
ACYCLIC11 = [d for d, _ in ALL13_DIR if d not in ("fucci_rpe1", "rpe_phase")]

# Dense 10-row method roster for Main Fig. 2 Panel A (all run across the 14 non-atlas datasets)
MAIN_METHODS = [
    ("lineagevi_jvp", "PathVelo (jvp)", "#1b6ca8"),
    ("lineagevi_pinv", "PathVelo (pinv)", "#2b8cbe"),
    ("lineagevi_gene", "PathVelo (gene)", "#084081"),
    ("scvelo_dynamical", "scVelo dynamical", "#66c2a5"),
    ("scvelo_stochastic", "scVelo stochastic", "#a6d854"),
    ("velovi", "veloVI", "#fc8d62"),
    ("unitvelo_unified", "UniTVelo (unified)", "#8da0cb"),
    ("cell2fate", "cell2fate", "#e78ac3"),
    ("celldancer", "cellDancer", "#a6761d"),
    ("regvelo", "RegVelo 1.0", "#e34a33"),
]

# Representative single row per peer family (for summary bars C, D, E, F)
FAMILY_METHODS = [
    ("lineagevi_jvp", "PathVelo (jvp)", "#1b6ca8"),
    ("lineagevi_pinv", "PathVelo (pinv)", "#2b8cbe"),
    ("lineagevi_gene", "PathVelo (gene)", "#084081"),
    ("scvelo_dynamical", "scVelo dyn", "#66c2a5"),
    ("scvelo_stochastic", "scVelo stoch", "#a6d854"),
    ("velovi", "veloVI", "#fc8d62"),
    ("unitvelo_unified", "UniTVelo", "#8da0cb"),
    ("cell2fate", "cell2fate", "#e78ac3"),
    ("celldancer", "cellDancer", "#a6761d"),
    ("regvelo", "RegVelo 1.0", "#e34a33"),
]


def _has_any_valid(s1: dict, mkey: str, datasets: list[str]) -> bool:
    return any(mkey in s1.get(ds, {}) and "n_seeds" in s1[ds][mkey] for ds in datasets)


def plot_stage1():
    s1 = json.loads((RES / "stage1_all_summary.json").read_text())
    all14_keys = [d for d, _ in ALL13_DIR] + ["pbmc68k_ctrl"]

    present = [(k, lbl, col) for k, lbl, col in MAIN_METHODS if _has_any_valid(s1, k, all14_keys)]

    plt.rcParams.update({
        "font.size": 8.3,
        "axes.titlesize": 9.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.7,
    })

    fig = plt.figure(figsize=(16.2, 11.8), dpi=220)
    outer = fig.add_gridspec(3, 1, height_ratios=[1.42, 0.96, 1.02], hspace=0.38)

    # =========================================================================
    # Panel A: Dense 13-dataset (+ Mean) anti-symmetric net CBDir heatmap
    # =========================================================================
    ax_a = fig.add_subplot(outer[0])
    n_m = len(present)
    n_d = len(ALL13_DIR)
    n_cols = n_d + 1  # last column = Mean across completed directional datasets
    mat = np.full((n_m, n_cols), np.nan)
    ann = [["" for _ in range(n_cols)] for _ in range(n_m)]

    for i, (mkey, _, _) in enumerate(present):
        vals_for_mean = []
        n_pos = 0
        for j, (dkey, _) in enumerate(ALL13_DIR):
            rec = s1.get(dkey, {}).get(mkey)
            if rec and "net_mean" in rec:
                v = float(rec["net_mean"])
                mat[i, j] = v
                vals_for_mean.append(v)
                if v > 0:
                    n_pos += 1
                fwd = rec.get("fwd_mean", 0)
                nt = rec.get("n_trans", 0)
                bwd = rec.get("bwd_mean", 0)
                f_str = f"{int(round(fwd))}/{nt}" if abs(fwd - round(fwd)) < 0.05 else f"{fwd:.1f}/{nt}"
                b_str = f"({int(round(bwd))}b)" if bwd >= 0.5 else ""
                ann[i][j] = f"{v:+.2f}\n{f_str}{b_str}"
            elif rec and "error" in rec:
                ann[i][j] = "FAIL"
            else:
                ann[i][j] = "—"
        if vals_for_mean:
            mv = float(np.mean(vals_for_mean))
            mat[i, n_d] = mv
            ann[i][n_d] = f"{mv:+.3f}\n{n_pos}/{len(vals_for_mean)} >0"
        else:
            ann[i][n_d] = "—"

    cmap = plt.cm.RdBu.copy()
    cmap.set_bad("#f2f2f2")
    im = ax_a.imshow(mat, cmap=cmap, vmin=-0.35, vmax=0.45, aspect="auto")

    col_labels = [lbl for _, lbl in ALL13_DIR] + ["Mean\n(13 ds)"]
    ax_a.set_xticks(range(n_cols))
    ax_a.set_xticklabels(col_labels, fontsize=7.3)
    ax_a.set_yticks(range(n_m))
    ax_a.set_yticklabels([lbl for _, lbl, _ in present], fontsize=8.0)

    # Bold xtick for Mean column and yticks for PathVelo rows
    ax_a.get_xticklabels()[-1].set_fontweight("bold")
    for idx_y in range(min(3, n_m)):
        ax_a.get_yticklabels()[idx_y].set_fontweight("bold")

    for i in range(n_m):
        for j in range(n_cols):
            val = mat[i, j]
            if not np.isfinite(val):
                txt_col = "#777777"
            elif val > 0.27 or val < -0.20:
                txt_col = "white"
            else:
                txt_col = "#161616"
            is_bold = (i < 3) or (j == n_d)
            ax_a.text(
                j, i, ann[i][j],
                ha="center", va="center",
                fontsize=6.5 if j < n_d else 6.8,
                color=txt_col,
                fontweight="bold" if is_bold else "normal",
            )

    # Group dividers: Core 4 | Held-Out 9 | Mean(13) and PathVelo | External peers
    ax_a.axvline(3.5, color="#222222", lw=1.2, ls="--", alpha=0.75)
    ax_a.axvline(n_d - 0.5, color="#111111", lw=1.6, ls="-", alpha=0.85)
    if n_m > 3:
        ax_a.axhline(2.5, color="#222222", lw=1.2, ls="--", alpha=0.75)

    # Group headers above heatmap
    ax_a.text(1.5, -0.78, "Core Benchmark (4)", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#333333")
    ax_a.text(8.0, -0.78, "Held-Out Huang et al. Benchmark (9 — Zero Per-Dataset Tuning)", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#333333")
    ax_a.text(n_d, -0.78, "Summary", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#111111")

    cbar = fig.colorbar(im, ax=ax_a, fraction=0.016, pad=0.012)
    cbar.set_label("Mean anti-symmetric net CBDir", fontsize=7.8)
    ax_a.set_title("A. Directional accuracy across all 13 non-atlas developmental & cycle datasets (mean net CBDir & fwd/total [bwd])", pad=18)

    # =========================================================================
    # Middle Row: Panel B (+shared_norm causal ladder) & Panel C (Hodge PT AUC)
    # =========================================================================
    mid = outer[1].subgridspec(1, 2, width_ratios=[1.0, 1.12], wspace=0.26)

    # ---------------- Panel B: Causal + shared_norm Ladder (Core 4) ----------------
    ax_b = fig.add_subplot(mid[0])
    core_keys = [d for d, _ in CORE4_DATASETS]
    ladder_pairs = [
        ("scvelo_stochastic", "scvelo_stochastic_sharednorm", "scVelo\nstoch"),
        ("scvelo_dynamical", "scvelo_dynamical_sharednorm", "scVelo\ndyn"),
        ("velovi", "velovi_sharednorm", "veloVI"),
    ]
    lvi_bars = [
        ("lineagevi_gene", "PathVelo\n(gene)", "#084081"),
        ("lineagevi_pinv", "PathVelo\n(pinv)", "#2b8cbe"),
        ("lineagevi_jvp", "PathVelo\n(jvp)", "#1b6ca8"),
    ]

    x_pos = []
    x_labels = []
    # Draw paired bars for peers
    w = 0.34
    for idx, (k_def, k_sn, lbl) in enumerate(ladder_pairs):
        v_def = [s1[d][k_def]["net_mean"] for d in core_keys if k_def in s1.get(d, {}) and "net_mean" in s1[d][k_def]]
        v_sn = [s1[d][k_sn]["net_mean"] for d in core_keys if k_sn in s1.get(d, {}) and "net_mean" in s1[d][k_sn]]
        m_def = float(np.mean(v_def)) if v_def else 0.0
        m_sn = float(np.mean(v_sn)) if v_sn else 0.0
        b1 = ax_b.bar(idx - w / 2, m_def, width=w, color="#bdbdbd", edgecolor="#444444", lw=0.6, label="Official default norm" if idx == 0 else None)
        b2 = ax_b.bar(idx + w / 2, m_sn, width=w, color="#41ab5d", edgecolor="#1b5e20", lw=0.6, label="+ shared (u+s) norm" if idx == 0 else None)
        ax_b.text(idx - w / 2, m_def + (0.012 if m_def >= 0 else -0.024), f"{m_def:+.2f}", ha="center", va="bottom" if m_def >= 0 else "top", fontsize=6.9)
        ax_b.text(idx + w / 2, m_sn + (0.012 if m_sn >= 0 else -0.024), f"{m_sn:+.2f}", ha="center", va="bottom" if m_sn >= 0 else "top", fontsize=6.9, fontweight="bold", color="#1b5e20")
        x_pos.append(idx)
        x_labels.append(lbl)

    # Divider then PathVelo bars
    ax_b.axvline(2.62, color="#666666", lw=0.9, ls=":")
    for j_l, (k_lvi, lbl, col) in enumerate(lvi_bars):
        pos = 3.25 + j_l * 0.78
        vals = [s1[d][k_lvi]["net_mean"] for d in core_keys if k_lvi in s1.get(d, {}) and "net_mean" in s1[d][k_lvi]]
        mv = float(np.mean(vals)) if vals else 0.0
        ax_b.bar(pos, mv, width=0.56, color=col, edgecolor="#08306b", lw=0.6, label="PathVelo (shared norm + model)" if j_l == 0 else None)
        ax_b.text(pos, mv + 0.012, f"{mv:+.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#08306b")
        x_pos.append(pos)
        x_labels.append(lbl)

    ax_b.axhline(0, color="#222222", lw=0.8)
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels(x_labels, fontsize=7.6)
    ax_b.set_ylim(-0.08, 0.44)
    ax_b.set_ylabel("Core-4 mean net CBDir")
    ax_b.set_title("B. Causal +shared_norm ablation ladder (Core 4 mean)")
    ax_b.legend(loc="upper left", fontsize=7.0, frameon=True)
    ax_b.grid(axis="y", alpha=0.25)

    # ---------------- Panel C: Global Hodge Pseudotime AUC (11 acyclic datasets) ----------------
    ax_c = fig.add_subplot(mid[1])
    pt_rows = []
    for k, lbl, col in FAMILY_METHODS:
        vals = [
            float(s1[d][k]["pt_auc"])
            for d in ACYCLIC11
            if k in s1.get(d, {}) and s1[d][k].get("pt_auc") is not None
        ]
        if vals:
            pt_rows.append((k, lbl, col, vals))

    y_c = np.arange(len(pt_rows))
    means_c = [float(np.mean(v)) for _, _, _, v in pt_rows]
    ax_c.barh(y_c, means_c, height=0.62, color=[c for _, _, c, _ in pt_rows], alpha=0.80, edgecolor="#333333", lw=0.5)
    rng = np.random.default_rng(42)
    for idx_r, (k, lbl, col, vals) in enumerate(pt_rows):
        jit = rng.uniform(-0.17, 0.17, size=len(vals))
        ax_c.scatter(vals, np.full(len(vals), idx_r) + jit, s=16, color="#1a1a1a", alpha=0.62, zorder=4, linewidths=0)
        n_tag = f" (n={len(vals)})" if len(vals) < len(ACYCLIC11) else ""
        ax_c.text(1.03, idx_r, f"{means_c[idx_r]:.3f}{n_tag}", va="center", ha="left", fontsize=7.2, fontweight="bold" if idx_r < 3 else "normal")

    ax_c.axvline(0.50, color="#b2182b", lw=1.0, ls="--", alpha=0.75, label="Chance (0.50)")
    ax_c.axvline(1.01, color="#cccccc", lw=0.8, ls="-")
    ax_c.set_yticks(y_c)
    ax_c.set_yticklabels([lbl for _, lbl, _, _ in pt_rows], fontsize=7.7)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0.0, 1.24)
    ax_c.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_c.set_xlabel("Hodge velocity pseudotime transition AUC (dots = individual acyclic datasets)")
    ax_c.set_title("C. Global velocity pseudotime ordering (11 acyclic datasets)")
    ax_c.legend(loc="lower left", fontsize=7.0, frameon=True)
    ax_c.grid(axis="x", alpha=0.25)

    # =========================================================================
    # Bottom Row: Panel D (PBMC Null), Panel E (3-Seed Stability), Panel F (Runtime)
    # =========================================================================
    bot = outer[2].subgridspec(1, 3, width_ratios=[1.12, 0.94, 1.02], wspace=0.30)

    # ---------------- Panel D: PBMC 68k Mature Blood Negative Control ----------------
    ax_d = fig.add_subplot(bot[0])
    pbmc = s1.get("pbmc68k_ctrl", {})
    null_methods = [
        (k, lbl, col)
        for k, lbl, col in FAMILY_METHODS
        if k not in ("lineagevi_pinv", "lineagevi_jvp") and k in pbmc and "null_mean_abs_net" in pbmc[k]
    ]
    y_d = np.arange(len(null_methods))
    h = 0.27
    abs_net = [pbmc[k]["null_mean_abs_net"] for k, _, _ in null_methods]
    icv = [pbmc[k]["icvcoh"] for k, _, _ in null_methods]
    r2g = [pbmc[k].get("hodge_r2_grad", 0.0) for k, _, _ in null_methods]

    ax_d.barh(y_d - h, abs_net, height=h, color="#2b8cbe", label="Mean |net|")
    ax_d.barh(y_d, icv, height=h, color="#e34a33", alpha=0.85, label="ICVCoh")
    ax_d.barh(y_d + h, r2g, height=h, color="#fe9929", alpha=0.88, label="Hodge R²_grad")
    ax_d.set_yticks(y_d)
    ax_d.set_yticklabels([lbl for _, lbl, _ in null_methods], fontsize=7.6)
    ax_d.invert_yaxis()
    ax_d.set_xlim(0, 1.16)
    ax_d.set_xlabel("Null score (lower = cleaner)")
    ax_d.set_title("D. Mature blood null (PBMC 68k, N = 5k)")
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=3, fontsize=6.8, frameon=True)
    ax_d.grid(axis="x", alpha=0.25)
    for i_m, (an, ic, r2) in enumerate(zip(abs_net, icv, r2g)):
        ax_d.text(an + 0.015, i_m - h, f"{an:.3f}", va="center", fontsize=6.3)
        ax_d.text(ic + 0.015, i_m, f"{ic:.2f}", va="center", fontsize=6.3)
        ax_d.text(r2 + 0.015, i_m + h, f"{r2:.2f}", va="center", fontsize=6.3)

    # ---------------- Panel E: Stochastic 3-Seed Cross-Seed Agreement ----------------
    ax_e = fig.add_subplot(bot[1])
    stoch_methods = [
        ("lineagevi_jvp", "PathVelo (jvp)", "#1b6ca8"),
        ("lineagevi_pinv", "PathVelo (pinv)", "#2b8cbe"),
        ("lineagevi_gene", "PathVelo (gene)", "#084081"),
        ("velovi", "veloVI", "#fc8d62"),
        ("cell2fate", "cell2fate", "#e78ac3"),
    ]
    ag_rows = []
    for k, lbl, col in stoch_methods:
        vals = []
        for ds in core_keys:
            rec = s1.get(ds, {}).get(k)
            if rec and rec.get("cross_seed_ag") is not None:
                vals.append(float(rec["cross_seed_ag"]))
        if vals:
            ag_rows.append((k, lbl, col, vals))

    y_e = np.arange(len(ag_rows))
    means_e = [float(np.mean(v)) for _, _, _, v in ag_rows]
    ax_e.barh(y_e, means_e, height=0.56, color=[c for _, _, c, _ in ag_rows], alpha=0.84, edgecolor="#333333", lw=0.5)
    for idx_r, (k, lbl, col, vals) in enumerate(ag_rows):
        jit = np.linspace(-0.14, 0.14, len(vals)) if len(vals) > 1 else [0.0]
        ax_e.scatter(vals, np.full(len(vals), idx_r) + jit, s=22, color="#1a1a1a", alpha=0.75, zorder=4)
        ax_e.text(means_e[idx_r] + 0.025, idx_r, f"{means_e[idx_r]:.3f}", va="center", ha="left", fontsize=7.2, fontweight="bold" if idx_r < 3 else "normal")

    ax_e.set_yticks(y_e)
    ax_e.set_yticklabels([lbl for _, lbl, _, _ in ag_rows], fontsize=7.6)
    ax_e.invert_yaxis()
    ax_e.set_xlim(0.0, 1.18)
    ax_e.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_e.set_xlabel("Pairwise cosine agreement (3 seeds)")
    ax_e.set_title("E. Stochastic 3-seed stability (Core 4)")
    ax_e.grid(axis="x", alpha=0.25)
    ax_e.text(
        0.98, 0.04,
        "Deterministic (seed=0):\nscVelo, UniTVelo, cellDancer",
        transform=ax_e.transAxes, ha="right", va="bottom", fontsize=6.4, color="#555555",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fafafa", ec="#dddddd"),
    )

    # ---------------- Panel F: Wall-Clock Runtime (Core Pancreas & Erythroid) ----------------
    ax_f = fig.add_subplot(bot[2])
    rt_methods = [
        (k, lbl, col)
        for k, lbl, col in FAMILY_METHODS
        if k not in ("lineagevi_pinv", "lineagevi_jvp") and _has_any_valid(s1, k, ["pancreas", "erythroid_full"])
    ]
    x_f = np.arange(len(rt_methods))
    w_f = 0.36
    rt_ds = [("pancreas", "Pancreas (3.7k)", "#1b6ca8"), ("erythroid_full", "Erythroid (9.8k)", "#2ca25f")]
    for idx_d, (dkey, dlbl, dcol) in enumerate(rt_ds):
        vals = []
        for mkey, _, _ in rt_methods:
            rec = s1.get(dkey, {}).get(mkey)
            vals.append(rec["runtime_s"] if (rec and "n_seeds" in rec and rec.get("runtime_s") is not None) else np.nan)
        bars = ax_f.bar(x_f + (idx_d - 0.5) * w_f, vals, width=w_f, label=dlbl, color=dcol, alpha=0.90)
        for bx, v in zip(bars, vals):
            if np.isfinite(v):
                txt = f"{v:.0f}s" if v < 120 else f"{v/60:.0f}m"
                ax_f.text(bx.get_x() + bx.get_width() / 2, v * 1.15, txt, ha="center", va="bottom", fontsize=6.2, rotation=90)

    ax_f.set_yscale("log")
    ax_f.set_ylim(2, 12000)
    ax_f.set_xticks(x_f)
    ax_f.set_xticklabels([lbl for _, lbl, _ in rt_methods], rotation=32, ha="right", fontsize=7.2)
    ax_f.set_ylabel("Runtime / seed (s, log)")
    ax_f.set_title("F. Compute scaling (single 8 GB GPU)")
    ax_f.legend(loc="upper left", fontsize=6.8, frameon=True)
    ax_f.grid(axis="y", which="both", alpha=0.22)

    fig.suptitle(
        "PathVelo vs. External RNA Velocity Peers — 14-Dataset Unified 6-Axis Benchmark (Zero Per-Dataset Tuning)",
        fontsize=11.6,
        fontweight="bold",
        y=0.965,
    )
    fig.savefig(FIG / "v014_baseline_comparison.png", dpi=220, bbox_inches="tight")
    fig.savefig(FIG / "v014_baseline_comparison.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved figures/v014_baseline_comparison.{png,pdf}")


def plot_atlas89k():
    """Dedicated Figure 4 Scalability Comparison on the 89,267-cell E6.5–E8.5 Gastrulation Atlas."""
    s1 = json.loads((RES / "stage1_all_summary.json").read_text())
    atl = s1.get("gastrulation_atlas", {})
    if not atl:
        return

    plt.rcParams.update({
        "font.size": 8.6,
        "axes.titlesize": 9.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.4,
    })

    # Ordered rows covering completed peers + honest single-8GB-GPU OOM / intractable status
    rows = [
        ("lineagevi_jvp", "PathVelo (jvp)", "#1b6ca8"),
        ("lineagevi_pinv", "PathVelo (pinv)", "#2b8cbe"),
        ("lineagevi_gene", "PathVelo (gene)", "#084081"),
        ("velovi", "veloVI", "#fc8d62"),
        ("scvelo_stochastic", "scVelo stochastic", "#a6d854"),
        ("cell2fate", "cell2fate", "#e78ac3"),
        ("unitvelo_unified", "UniTVelo (unified)", "#8da0cb"),
        ("regvelo", "RegVelo 1.0", "#e34a33"),
        ("celldancer", "cellDancer", "#a6761d"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2), dpi=220, gridspec_kw={"width_ratios": [1.32, 1.0], "wspace": 0.34})

    y = np.arange(len(rows))
    h = 0.26

    # Panel A: Forward fraction (fwd/29), Hodge PT AUC, and E6.5->E8.5 Spearman rho
    for idx, (k, lbl, col) in enumerate(rows):
        rec = atl.get(k)
        if rec and "n_seeds" in rec:
            fwd_frac = rec["fwd_mean"] / max(rec.get("n_trans", 29), 1)
            pt_auc = rec.get("pt_auc", np.nan)
            rho = rec.get("pt_spearman", np.nan)
            ax1.barh(idx - h, fwd_frac, height=h, color="#1b6ca8", label="Fwd transitions / 29" if idx == 0 else None)
            if np.isfinite(pt_auc):
                ax1.barh(idx, pt_auc, height=h, color="#2ca25f", alpha=0.88, label="Hodge PT AUC" if idx == 0 else None)
            if np.isfinite(rho):
                ax1.barh(idx + h, max(rho, 0.0), height=h, color="#d95f0e", alpha=0.88, label="E6.5→E8.5 Spearman ρ" if idx == 0 else None)
            ax1.text(fwd_frac + 0.015, idx - h, f"{int(round(rec['fwd_mean']))}/29 (net {rec['net_mean']:+.3f})", va="center", fontsize=6.7, fontweight="bold" if idx < 3 else "normal")
            if np.isfinite(pt_auc):
                ax1.text(pt_auc + 0.015, idx, f"{pt_auc:.3f}", va="center", fontsize=6.6)
            if np.isfinite(rho):
                ax1.text(max(rho, 0.0) + 0.015, idx + h, f"{rho:+.3f}", va="center", fontsize=6.6)
        else:
            if rec and "error" in rec:
                err_s = rec["error"]
                if "projected_train_hours" in rec or "45.5 s/epoch" in err_s:
                    err_txt = ">6.3 h train (45.5 s/ep) + >31 GB RAM"
                elif "OOM" in err_s or "ResourceExhausted" in err_s or "Memory" in err_s or "exit" in err_s:
                    err_txt = "GPU OOM (8 GB VRAM)"
                else:
                    err_txt = "Failed (see log)"
            else:
                err_txt = "Intractable on 8 GB GPU (>10h / OOM)"
            ax1.barh(idx, 0.95, height=0.68, color="#eeeeee", edgecolor="#bbbbbb", hatch="///", lw=0.6)
            ax1.text(0.475, idx, err_txt, ha="center", va="center", fontsize=7.2, color="#555555", fontweight="bold")

    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for _, lbl, _ in rows], fontsize=8.0)
    for i_y in range(3):
        ax1.get_yticklabels()[i_y].set_fontweight("bold")
    ax1.invert_yaxis()
    ax1.set_xlim(0, 1.24)
    ax1.set_xlabel("Atlas accuracy / biological ordering score (higher is better)")
    ax1.set_title("A. 89,267-cell Mouse Gastrulation Atlas accuracy (29 canonical transitions)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=7.4, frameon=True)
    ax1.grid(axis="x", alpha=0.25)

    # Panel B: Wall-clock runtime (minutes) on RTX 2070 SUPER 8 GB
    rt_rows = [r for r in rows if r[0] not in ("lineagevi_pinv", "lineagevi_jvp")]
    y2 = np.arange(len(rt_rows))
    for idx, (k, lbl, col) in enumerate(rt_rows):
        rec = atl.get(k)
        if rec and "n_seeds" in rec and rec.get("runtime_s") is not None:
            mins = rec["runtime_s"] / 60.0
            ax2.barh(idx, mins, height=0.58, color=col, edgecolor="#333333", lw=0.6)
            if k == "lineagevi_gene":
                prog_fwd = int(round(atl.get("lineagevi_pinv", rec)["fwd_mean"]))
                extra = f"  ({prog_fwd}/29 prog, {int(round(rec['fwd_mean']))}/29 gene)"
            else:
                extra = f"  ({int(round(rec['fwd_mean']))}/29 fwd)"
            ax2.text(mins + 0.6, idx, f"{mins:.1f} min{extra}", va="center", fontsize=7.1, fontweight="bold" if idx == 0 else "normal")
        elif rec and "error" in rec:
            rt_fail = rec.get("runtime_s")
            if "projected_train_hours" in rec or "45.5 s/epoch" in rec["error"]:
                msg = ">6.3 h (45.5 s/ep) + >31 GB RAM"
            else:
                msg = f"OOM @ {rt_fail:.0f}s" if rt_fail else "OOM / Failed"
            ax2.barh(idx, 34, height=0.58, color="#f4e6e6", edgecolor="#cc8888", hatch="///", lw=0.6)
            ax2.text(17, idx, msg, ha="center", va="center", fontsize=7.1, color="#8b0000", fontweight="bold")
        else:
            ax2.barh(idx, 34, height=0.58, color="#eeeeee", edgecolor="#bbbbbb", hatch="///", lw=0.6)
            ax2.text(17, idx, "Intractable (>10h / 8 GB OOM)", ha="center", va="center", fontsize=7.2, color="#555555")

    ax2.set_yticks(y2)
    ax2.set_yticklabels(["PathVelo" if k == "lineagevi_gene" else lbl for k, lbl, _ in rt_rows], fontsize=8.0)
    ax2.get_yticklabels()[0].set_fontweight("bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 44)
    ax2.set_xlabel("Wall-clock runtime on single 8 GB GPU (minutes)")
    ax2.set_title("B. Single-workstation atlas scalability (RTX 2070 SUPER 8 GB)")
    ax2.grid(axis="x", alpha=0.25)

    fig.suptitle(
        "Atlas-Scale Benchmark: Full 89,267-Cell E6.5–E8.5 Mouse Gastrulation Atlas on a Single 8 GB Consumer GPU",
        fontsize=11.0,
        fontweight="bold",
        y=1.01,
    )
    fig.savefig(FIG / "v014_atlas89k_comparison.png", dpi=220, bbox_inches="tight")
    fig.savefig(FIG / "v014_atlas89k_comparison.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved figures/v014_atlas89k_comparison.{png,pdf}")


def plot_stage3_labeling():
    dyn = json.loads((RES / "stage3_dynamo_summary.json").read_text())
    ml = json.loads((ROOT / "results/v014_upgrades_summary.json").read_text())["metabolic_labeling"]

    plt.rcParams.update({"font.size": 8.8, "axes.titlesize": 9.5, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.5), dpi=220)

    # Panel A: scEU-seq RPE1-FUCCI Pulse
    ax = axes[0]
    labels = ["PathVelo\nlab (pinv)", "PathVelo\nlab (gene)", "PathVelo\nsplicing", "Dynamo\nkin (det)", "Dynamo\nkin (stoch)"]
    rpe = ml["fucci_rpe1_pulse"]
    nets = [
        rpe["labeling_ode"]["prog_mean"],
        rpe["labeling_ode"]["gene_mean"],
        rpe["splicing"]["gene_mean"],
        dyn["fucci_rpe1_pulse"]["dynamo_kin_deterministic"]["net_mean"],
        dyn["fucci_rpe1_pulse"]["dynamo_kin_stochastic"]["net_mean"],
    ]
    circs = [
        rpe["labeling_ode"]["circ_prog"] / 100.0,
        rpe["labeling_ode"]["circ_gene"] / 100.0,
        rpe["splicing"]["circ_gene"] / 100.0,
        dyn["fucci_rpe1_pulse"]["dynamo_kin_deterministic"]["circ_pct_fwd"] / 100.0,
        dyn["fucci_rpe1_pulse"]["dynamo_kin_stochastic"]["circ_pct_fwd"] / 100.0,
    ]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, nets, width=w, color="#1b6ca8", label="Mean net CBDir")
    b2 = ax.bar(x + w / 2, circs, width=w, color="#2ca25f", alpha=0.85, label="FUCCI circular align")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.018, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylim(-0.05, 1.02)
    ax.axhline(0, color="#333", lw=0.7)
    ax.set_title("A. scEU-seq RPE1-FUCCI Pulse (N = 2,793)")
    ax.legend(loc="upper right", fontsize=7.3)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: scNT-seq KCl Neurons
    ax = axes[1]
    labels = ["PathVelo\nlab (pinv)", "PathVelo\nlab (gene)", "PathVelo\nsplicing (pinv)", "Dynamo\n1-shot (stoch)"]
    scnt = ml["scnt_neurons"]
    nets_b = [
        scnt["labeling"]["prog_mean"],
        scnt["labeling"]["gene_mean"],
        scnt["splicing"]["prog_mean"],
        dyn["scnt_neurons"]["dynamo_oneshot_stochastic"]["net_mean"],
    ]
    rhos_b = [
        scnt["labeling"]["pt_prog_rho"],
        scnt["labeling"]["pt_gene_rho"],
        scnt["splicing"]["pt_prog_rho"],
        dyn["scnt_neurons"]["dynamo_oneshot_stochastic"]["pt_spearman"],
    ]
    x = np.arange(len(labels))
    b1 = ax.bar(x - w / 2, nets_b, width=w, color="#1b6ca8", label="Mean net CBDir")
    b2 = ax.bar(x + w / 2, rhos_b, width=w, color="#d95f0e", alpha=0.85, label="Hodge PT vs KCl min (ρ)")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            va = "bottom" if v >= 0 else "top"
            off = 0.016 if v >= 0 else -0.018
            ax.text(b.get_x() + b.get_width() / 2, v + off, f"{v:+.2f}", ha="center", va=va, fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylim(-0.18, 0.64)
    ax.axhline(0, color="#333", lw=0.7)
    ax.set_title("B. scNT-seq KCl Neurons (N = 3,066)")
    ax.legend(loc="upper right", fontsize=7.3)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: scEU-seq Intestinal Organoids
    ax = axes[2]
    labels = ["PathVelo\nlab (gene)", "PathVelo\nlab (pinv)", "PathVelo\nsplicing (gene)", "Dynamo\n1-shot (stoch)"]
    org = ml["sceu_organoid"]
    mon = [
        org["labeling_ode"]["pt_gene_monocle_rho"],
        org["labeling_ode"]["pt_prog_monocle_rho"],
        org["splicing"]["pt_gene_monocle_rho"],
        dyn["sceu_organoid"]["dynamo_oneshot_stochastic"]["pt_monocle_rho"],
    ]
    gfp = [
        org["labeling_ode"]["pt_gene_neg_gfp_rho"],
        org["labeling_ode"]["pt_prog_neg_gfp_rho"],
        org["splicing"]["pt_gene_neg_gfp_rho"],
        dyn["sceu_organoid"]["dynamo_oneshot_stochastic"]["pt_neg_gfp_rho"],
    ]
    x = np.arange(len(labels))
    b1 = ax.bar(x - w / 2, mon, width=w, color="#1b6ca8", label="Hodge vs Monocle (ρ)")
    b2 = ax.bar(x + w / 2, gfp, width=w, color="#756bb1", alpha=0.88, label="Hodge vs −Lgr5-GFP (ρ)")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            va = "bottom" if v >= 0 else "top"
            off = 0.018 if v >= 0 else -0.020
            ax.text(b.get_x() + b.get_width() / 2, v + off, f"{v:+.2f}", ha="center", va=va, fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylim(-0.34, 0.86)
    ax.axhline(0, color="#333", lw=0.7)
    ax.set_title("C. scEU-seq Organoids Pulse-120 (N = 1,373)")
    ax.legend(loc="upper right", fontsize=7.3)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Metabolic-Labeling Kinetics: PathVelo (mode='labeling') vs. Intron Splicing & Dynamo 1.4.1",
        fontsize=11.0,
        fontweight="bold",
        y=1.02,
    )
    fig.savefig(FIG / "v014_labeling_vs_dynamo.png", dpi=220, bbox_inches="tight")
    fig.savefig(FIG / "v014_labeling_vs_dynamo.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved figures/v014_labeling_vs_dynamo.{png,pdf}")


def main() -> None:
    import argparse

    argparse.ArgumentParser(
        description=(
            "Plot Stage-1 baseline, 89k atlas, and (if present) Stage-3 labeling "
            "comparison figures into $PATHVELO_BENCH_ROOT/figures/."
        )
    ).parse_args()

    FIG.mkdir(parents=True, exist_ok=True)
    if (RES / "stage1_all_summary.json").exists():
        plot_stage1()
        plot_atlas89k()
    else:
        print(f"Skipping Stage-1 plots: {RES / 'stage1_all_summary.json'} not found.", flush=True)

    stage3_dyn = RES / "stage3_dynamo_summary.json"
    stage3_ml = ROOT / "results/v014_upgrades_summary.json"
    if stage3_dyn.exists() and stage3_ml.exists():
        plot_stage3_labeling()
    else:
        print(
            "Skipping Stage-3 labeling plot: prerequisite Stage-3 summary JSON(s) not found.",
            flush=True,
        )


if __name__ == "__main__":
    main()
