"""Generate all revised publication figures addressing Peer Reviews 1-3 & Code Review.

Outputs (PDF + PNG):
  - figures/v015_bench_heatmap.{pdf,png}      (Fig. 2A: large-font 13-ds matrix + One-way + W+ prog summary)
  - figures/v015_bench_axes.{pdf,png}         (Fig. 2B-G: +shared_norm, fixed Hodge AUC, expanded PBMC null,
                                               3-seed stab, runtime, and pooled/W+ fairness controls)
  - figures/v014_atlas89k_comparison.{pdf,png} (Fig. 3: honest atlas scalability & veloVI AUC/rho)
  - figures/v014_labeling_vs_dynamo.{pdf,png}  (Fig. 5: includes PathVelo splicing pinv on FUCCI)
  - figures/v015_perturbation_biology.{pdf,png}(Fig. 7: matched 19-KO CRISPR w/ elf1 & CIs, ALL pancreas
                                               controls + 68-GP empirical null band, BM in pp scale)
  - figures/v015_residual_gp_benchmark.{pdf,png} (Fig. 6: fixed r_auto, zero-leakage bi-CV R^2_val,
                                               pure Poisson noise=0, held-out, Hallmark + PCA/NMF ablation)
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
from benchmarks.common.paths import BENCH_ROOT as _BENCH_ROOT, SCRATCH_DIR as _SCRATCH_DIR  # noqa: E402

import argparse
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np


def _rhu(val: float, nd: int = 3, signed: bool = False) -> str:
    """Round half-up (matching manuscript tables) to eliminate IEEE banker's rounding drift."""
    q = Decimal(f"1e-{nd}")
    d = Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP)
    return f"{d:+.{nd}f}" if signed else f"{d:.{nd}f}"

ROOT = _BENCH_ROOT
RES = ROOT / "results"
RES_BL = RES / "baselines"
FIG = ROOT / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.8,
    "xtick.color": "#1E293B",
    "ytick.color": "#1E293B",
    "text.color": "#0F172A",
})

NAVY = "#1B365D"
BLUE = "#1B6CA8"
TEAL = "#0D9488"
CORAL = "#E11D48"
AMBER = "#D97706"
SLATE = "#64748B"
PURPLE = "#6D28D9"

CORE4_DATASETS = [
    ("pancreas", "Pancreas\n(3.7k, 7t)"),
    ("erythroid_full", "Erythroid\n(9.8k, 4t)"),
    ("gastrulation_e75", "Gastr. E7.5\n(7.2k, 5t)"),
    ("bonemarrow", "Bone Marrow\n(5.8k, 14t)"),
]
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

MAIN_METHODS = [
    ("lineagevi_gene", "PathVelo (gene)", "#084081"),
    ("lineagevi_pinv", "PathVelo (pinv)", "#2b8cbe"),
    ("lineagevi_jvp", "PathVelo (jvp)", "#1b6ca8"),
    ("scvelo_dynamical", "scVelo dynamical", "#66c2a5"),
    ("scvelo_stochastic", "scVelo stochastic", "#a6d854"),
    ("velovi", "veloVI", "#fc8d62"),
    ("unitvelo_unified", "UniTVelo (unified)", "#8da0cb"),
    ("cell2fate", "cell2fate", "#e78ac3"),
    ("celldancer", "cellDancer", "#a6761d"),
    ("regvelo", "RegVelo 1.0", "#e34a33"),
]


def make_fig2_split():
    s1 = json.loads((RES_BL / "stage1_all_summary.json").read_text())
    fh = json.loads((RES_BL / "stage1_rescore_fixed_hodge.json").read_text())
    fair = json.loads((RES / "phase2_fairness_and_shuffled.json").read_text())
    pbmc_exp = json.loads((RES / "phase2_pbmc_null_expanded.json").read_text())

    # =====================================================================
    # Fig. 2A (dedicated wide, legible heatmap + Net Mean + One-Way CBDir)
    # =====================================================================
    fig, ax = plt.subplots(figsize=(15.6, 5.8), dpi=220)
    n_m = len(MAIN_METHODS)
    n_d = len(ALL13_DIR)
    n_cols = n_d + 2  # + Mean Net (13ds) + One-Way CBDir (13ds)
    mat = np.full((n_m, n_cols), np.nan)
    ann = [["" for _ in range(n_cols)] for _ in range(n_m)]

    for i, (mkey, _, _) in enumerate(MAIN_METHODS):
        for j, (dkey, _) in enumerate(ALL13_DIR):
            rec = s1.get(dkey, {}).get(mkey)
            if rec and "net_mean" in rec:
                v = float(rec["net_mean"])
                mat[i, j] = v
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

        st = fh["stats_13"][mkey]
        mat[i, n_d] = st["net_mean"]
        ann[i][n_d] = f"{st['net_mean']:+.3f}\n{st['n_pos_net']}/13 >0"
        mat[i, n_d + 1] = st["cbdir_mean"]
        ann[i][n_d + 1] = f"{st['cbdir_mean']:+.3f}\n{st['n_pos_cbdir']}/13 >0"

    cmap = plt.cm.RdBu.copy()
    cmap.set_bad("#f2f2f2")
    im = ax.imshow(mat, cmap=cmap, vmin=-0.35, vmax=0.45, aspect="auto")

    col_labels = [lbl for _, lbl in ALL13_DIR] + ["Net Mean\n(13 ds)", "One-Way\nCBDir"]
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(col_labels, fontsize=8.4)
    ax.set_yticks(range(n_m))
    ax.set_yticklabels([lbl for _, lbl, _ in MAIN_METHODS], fontsize=9.2)
    ax.get_xticklabels()[-2].set_fontweight("bold")
    ax.get_xticklabels()[-1].set_fontweight("bold")
    for idx_y in range(3):
        ax.get_yticklabels()[idx_y].set_fontweight("bold")

    for i in range(n_m):
        for j in range(n_cols):
            val = mat[i, j]
            if not np.isfinite(val):
                txt_col = "#777777"
            elif val > 0.27 or val < -0.20:
                txt_col = "white"
            else:
                txt_col = "#111111"
            is_bold = (i < 3) or (j >= n_d)
            ax.text(
                j, i, ann[i][j],
                ha="center", va="center",
                fontsize=7.6 if j < n_d else 7.9,
                color=txt_col,
                fontweight="bold" if is_bold else "normal",
            )

    ax.axvline(3.5, color="#222222", lw=1.3, ls="--", alpha=0.75)
    ax.axvline(n_d - 0.5, color="#111111", lw=1.8, ls="-", alpha=0.90)
    ax.axhline(2.5, color="#222222", lw=1.4, ls="--", alpha=0.80)

    ax.text(1.5, -0.78, "Core Benchmark (4)", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#333333")
    ax.text(8.0, -0.78, "External Huang et al. Benchmark (9 — Fixed Global Defaults)", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#333333")
    ax.text(n_d + 0.5, -0.78, "13-ds Summary", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#111111")

    cbar = fig.colorbar(im, ax=ax, fraction=0.016, pad=0.012)
    cbar.set_label("Mean CBDir (net / one-way)", fontsize=8.8)
    cbar.ax.tick_params(labelsize=8.2)
    ax.set_title(
        "Directional accuracy across 13 non-atlas developmental & cyclic datasets (net CBDir, fwd/total(bwd), and standard one-way CBDir)",
        fontsize=10.8, fontweight="bold", color=NAVY, pad=22,
    )
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"v015_bench_heatmap.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Saved figures/v015_bench_heatmap.{pdf,png}")

    # =====================================================================
    # Fig. 2B-G (2x3 spacious diagnostic & fairness panels)
    # =====================================================================
    fig, axes = plt.subplots(2, 3, figsize=(16.8, 8.8), dpi=220)
    plt.subplots_adjust(hspace=0.40, wspace=0.54)

    # Panel A (top-left): Causal +shared_norm ladder (Core 4)
    ax_b = axes[0, 0]
    core_keys = [d for d, _ in CORE4_DATASETS]
    ladder_pairs = [
        ("scvelo_stochastic", "scvelo_stochastic_sharednorm", "scVelo\nstoch"),
        ("scvelo_dynamical", "scvelo_dynamical_sharednorm", "scVelo\ndyn"),
        ("velovi", "velovi_sharednorm", "veloVI"),
    ]
    lvi_bars = [
        ("lineagevi_gene", "PV\n(gene)", "#084081"),
        ("lineagevi_pinv", "PV\n(pinv)", "#2b8cbe"),
        ("lineagevi_jvp", "PV\n(jvp)", "#1b6ca8"),
    ]
    w = 0.37
    x_pos, x_labels = [], []
    for idx, (k_def, k_sn, lbl) in enumerate(ladder_pairs):
        m_def = float(np.mean([s1[d][k_def]["net_mean"] for d in core_keys]))
        m_sn = float(np.mean([s1[d][k_sn]["net_mean"] for d in core_keys]))
        ax_b.bar(idx - w / 2, m_def, width=w, color="#bdbdbd", edgecolor="#444", lw=0.6, label="Official default norm" if idx == 0 else None)
        ax_b.bar(idx + w / 2, m_sn, width=w, color="#41ab5d", edgecolor="#1b5e20", lw=0.6, label="+ shared (u+s) norm" if idx == 0 else None)
        if m_def >= 0 and m_sn > m_def:
            ax_b.text(idx - 0.045, m_def + 0.010, f"{m_def:+.2f}", ha="right", va="bottom", fontsize=6.4)
        else:
            ax_b.text(idx - w / 2, m_def + (0.010 if m_def >= 0 else -0.025), f"{m_def:+.2f}", ha="center", va="bottom" if m_def >= 0 else "top", fontsize=6.5)
        dx_sn = -0.025 if idx == 0 else (0.020 if idx == 2 else 0.0)
        ax_b.text(idx + w / 2 + dx_sn, m_sn + (0.014 if m_sn >= 0 else -0.025), f"{m_sn:+.2f}", ha="center", va="bottom" if m_sn >= 0 else "top", fontsize=6.5, fontweight="bold", color="#1b5e20")
        x_pos.append(idx)
        x_labels.append(lbl)
    ax_b.axvline(2.58, color="#666", lw=0.9, ls=":")
    for j_l, (k_lvi, lbl, col) in enumerate(lvi_bars):
        pos = 3.22 + j_l * 0.84
        mv = float(np.mean([s1[d][k_lvi]["net_mean"] for d in core_keys]))
        ax_b.bar(pos, mv, width=0.58, color=col, edgecolor="#08306b", lw=0.6, label="PathVelo (shared + model)" if j_l == 0 else None)
        ax_b.text(pos, mv + 0.012, f"{mv:+.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#08306b")
        x_pos.append(pos)
        x_labels.append(lbl)
    ax_b.axhline(0, color="#222", lw=0.8)
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels(x_labels, fontsize=7.8)
    ax_b.set_xlim(-0.55, 5.45)
    ax_b.set_ylim(-0.08, 0.44)
    ax_b.set_ylabel("Core-4 mean net CBDir", fontsize=8.6, fontweight="bold")
    ax_b.set_title("A. Causal +shared_norm ladder (Core 4)", fontsize=9.8, fontweight="bold", color=NAVY)
    ax_b.legend(loc="upper left", fontsize=7.2, frameon=True)
    ax_b.spines[["top", "right"]].set_visible(False)
    ax_b.grid(axis="y", alpha=0.22)

    # Panel B (top-middle): Global FIXED Hodge Pseudotime AUC (11 acyclic datasets)
    ax_c = axes[0, 1]
    pt_rows = []
    for k, lbl, col in MAIN_METHODS:
        vals = [float(v) for v in fh["acyclic11_per_dataset_auc"][k].values() if v is not None]
        pt_rows.append((k, lbl.replace(" (unified)", "").replace(" dynamical", " dyn").replace(" stochastic", " stoch"), col, vals))
    y_c = np.arange(len(pt_rows))
    means_c = [float(fh["acyclic11_mean_auc_fixed"][k]) for k, _, _, _ in pt_rows]
    ax_c.barh(y_c, means_c, height=0.62, color=[c for _, _, c, _ in pt_rows], alpha=0.82, edgecolor="#333", lw=0.5)
    rng = np.random.default_rng(42)
    for idx_r, (k, lbl, col, vals) in enumerate(pt_rows):
        jit = rng.uniform(-0.17, 0.17, size=len(vals))
        ax_c.scatter(vals, np.full(len(vals), idx_r) + jit, s=16, color="#1a1a1a", alpha=0.60, zorder=4, linewidths=0)
        n_tag = f" (n={len(vals)})" if len(vals) < len(ACYCLIC11) else ""
        ax_c.text(1.03, idx_r, f"{_rhu(means_c[idx_r], 3)}{n_tag}", va="center", ha="left", fontsize=7.6, fontweight="bold" if idx_r < 3 else "normal")
    ax_c.axvline(0.50, color="#b2182b", lw=1.0, ls="--", alpha=0.75, label="Chance (0.50)")
    ax_c.axvline(1.01, color="#cccccc", lw=0.8)
    ax_c.set_yticks(y_c)
    ax_c.set_yticklabels([lbl for _, lbl, _, _ in pt_rows], fontsize=8.0)
    for i_y in range(3):
        ax_c.get_yticklabels()[i_y].set_fontweight("bold")
    ax_c.invert_yaxis()
    ax_c.set_xlim(0.0, 1.28)
    ax_c.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_c.set_xlabel("Antisymmetric Hodge PT transition AUC (11 acyclic ds)", fontsize=8.4, fontweight="bold")
    ax_c.set_title("B. Global antisymmetric Hodge pseudotime", fontsize=9.8, fontweight="bold", color=NAVY)
    ax_c.legend(loc="lower left", fontsize=7.2, frameon=True)
    ax_c.spines[["top", "right"]].set_visible(False)
    ax_c.grid(axis="x", alpha=0.22)

    # Panel C (top-right): Apples-to-apples fairness controls (Pooled + general_panel & W+-projected peers!)
    ax_g = axes[0, 2]
    wp = fair["peer_wplus_summary"]
    fp = fair["fully_pooled_summary"]
    fair_rows = [
        ("PV pinv (pooled+gen.)", fp["mean13_fully_pooled_general_pinv"], "#2b8cbe", "13/13"),
        ("PV gene (pooled+gen.)", fp["mean13_fully_pooled_general_gene"], "#084081", "13/13"),
        ("PV spliced → W⁺", wp["pathvelo_spliced_wplus"]["mean_wplus_net"], TEAL, "13/13"),
        ("UniTVelo → W⁺", wp["unitvelo_unified"]["mean_wplus_net"], "#8da0cb", "7/13"),
        ("cell2fate → W⁺", wp["cell2fate"]["mean_wplus_net"], "#e78ac3", "7/12"),
        ("veloVI → W⁺", wp["velovi"]["mean_wplus_net"], "#fc8d62", "10/13"),
        ("RegVelo → W⁺", wp["regvelo"]["mean_wplus_net"], "#e34a33", "9/13"),
        ("scVelo dyn → W⁺", wp["scvelo_dynamical"]["mean_wplus_net"], "#66c2a5", "8/13"),
        ("cellDancer → W⁺", wp["celldancer"]["mean_wplus_net"], "#a6761d", "11/13"),
        ("scVelo stoch → W⁺", wp["scvelo_stochastic"]["mean_wplus_net"], "#a6d854", "5/13"),
    ]
    yg = np.arange(len(fair_rows))
    ax_g.barh(yg, [r[1] for r in fair_rows], height=0.62, color=[r[2] for r in fair_rows], edgecolor="#333", lw=0.5)
    ax_g.axhline(1.5, color="#444", lw=0.9, ls="--")
    for idx_r, (_, val, _, cnt) in enumerate(fair_rows):
        ax_g.text(val + 0.006, idx_r, f"{_rhu(val, 3, signed=True)} ({cnt})", va="center", ha="left", fontsize=7.4, fontweight="bold" if idx_r < 3 else "normal")
    ax_g.set_yticks(yg)
    ax_g.set_yticklabels([r[0] for r in fair_rows], fontsize=7.8)
    for i_y in range(3):
        ax_g.get_yticklabels()[i_y].set_fontweight("bold")
    ax_g.invert_yaxis()
    ax_g.set_xlim(0.0, 0.285)
    ax_g.set_xlabel("13-dataset mean net CBDir", fontsize=8.4, fontweight="bold")
    ax_g.set_title("C. Fairness controls: pooled & W⁺-projected peers", fontsize=9.6, fontweight="bold", color=NAVY)
    ax_g.spines[["top", "right"]].set_visible(False)
    ax_g.grid(axis="x", alpha=0.22)

    # Panel D (bottom-left): Expanded PBMC 68k mature blood null (min_shared_counts=2, G=437-991!)
    ax_d = axes[1, 0]
    pp = pbmc_exp["pathvelo_panels"]
    pr = pbmc_exp["peers"]
    pbmc_rows = [
        (f"PathVelo GO_BP gene (G={pp['go_bp']['n_genes']})", pp["go_bp"]["spaces"]["gene"]["null_mean_abs_net"], pp["go_bp"]["spaces"]["gene"]["icvcoh"]),
        (f"PathVelo GO_BP pinv (K={pp['go_bp']['n_ann_programs']})", pp["go_bp"]["spaces"]["pinv"]["null_mean_abs_net"], pp["go_bp"]["spaces"]["pinv"]["icvcoh"]),
        (f"PathVelo React. pinv (K={pp['reactome']['n_ann_programs']})", pp["reactome"]["spaces"]["pinv"]["null_mean_abs_net"], pp["reactome"]["spaces"]["pinv"]["icvcoh"]),
        (f"PathVelo Gen. pinv (K={pp['general_panel']['n_ann_programs']})", pp["general_panel"]["spaces"]["pinv"]["null_mean_abs_net"], pp["general_panel"]["spaces"]["pinv"]["icvcoh"]),
        (f"scVelo stoch (G={pr['scvelo_stochastic']['n_genes']})", pr["scvelo_stochastic"]["null_mean_abs_net"], pr["scvelo_stochastic"]["icvcoh"]),
        (f"scVelo dyn (G={pr['scvelo_dynamical']['n_genes']})", pr["scvelo_dynamical"]["null_mean_abs_net"], pr["scvelo_dynamical"]["icvcoh"]),
    ]
    yd = np.arange(len(pbmc_rows))
    hd = 0.34
    ax_d.barh(yd - hd / 2, [r[1] for r in pbmc_rows], height=hd, color="#2b8cbe", label="Mean |net|")
    ax_d.barh(yd + hd / 2, [r[2] for r in pbmc_rows], height=hd, color="#e34a33", alpha=0.86, label="ICVCoh")
    for i_m, (_, an, ic) in enumerate(pbmc_rows):
        ax_d.text(an + 0.015, i_m - hd / 2, f"{an:.3f}", va="center", fontsize=7.4)
        ax_d.text(ic + 0.015, i_m + hd / 2, f"{ic:.2f}", va="center", fontsize=7.4, fontweight="bold" if i_m < 4 else "normal")
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([r[0] for r in pbmc_rows], fontsize=7.8)
    for i_y in range(4):
        ax_d.get_yticklabels()[i_y].set_fontweight("bold")
    ax_d.invert_yaxis()
    ax_d.set_xlim(0.0, 0.88)
    ax_d.set_xlabel("Null score (lower = cleaner; r_auto = 0 all panels)", fontsize=8.2, fontweight="bold")
    ax_d.set_title("D. Expanded PBMC 68k null (min_shared=2, N=5k)", fontsize=9.6, fontweight="bold", color=NAVY)
    ax_d.legend(loc="upper right", fontsize=7.6, frameon=True)
    ax_d.spines[["top", "right"]].set_visible(False)
    ax_d.grid(axis="x", alpha=0.22)

    # Panel E (bottom-middle): Stochastic 3-seed cross-seed agreement (Core 4)
    ax_e = axes[1, 1]
    stoch_methods = [
        ("lineagevi_gene", "PathVelo (gene)", "#084081"),
        ("lineagevi_pinv", "PathVelo (pinv)", "#2b8cbe"),
        ("lineagevi_jvp", "PathVelo (jvp)", "#1b6ca8"),
        ("velovi", "veloVI", "#fc8d62"),
        ("cell2fate", "cell2fate", "#e78ac3"),
    ]
    ag_rows = []
    for k, lbl, col in stoch_methods:
        vals = [float(s1[ds][k]["cross_seed_ag"]) for ds in core_keys if s1[ds][k].get("cross_seed_ag") is not None]
        ag_rows.append((k, lbl, col, vals))
    ye = np.arange(len(ag_rows))
    means_e = [float(np.mean(v)) for _, _, _, v in ag_rows]
    ax_e.barh(ye, means_e, height=0.56, color=[c for _, _, c, _ in ag_rows], alpha=0.84, edgecolor="#333", lw=0.5)
    for idx_r, (_, _, _, vals) in enumerate(ag_rows):
        jit = np.linspace(-0.14, 0.14, len(vals))
        ax_e.scatter(vals, np.full(len(vals), idx_r) + jit, s=22, color="#1a1a1a", alpha=0.75, zorder=4)
        x_lbl = max(means_e[idx_r], max(vals)) + 0.042
        ax_e.text(x_lbl, idx_r, f"{_rhu(means_e[idx_r], 3)}", va="center", ha="left", fontsize=7.8, fontweight="bold" if idx_r < 3 else "normal")
    ax_e.set_yticks(ye)
    ax_e.set_yticklabels([lbl for _, lbl, _, _ in ag_rows], fontsize=8.2)
    for i_y in range(3):
        ax_e.get_yticklabels()[i_y].set_fontweight("bold")
    ax_e.invert_yaxis()
    ax_e.set_xlim(0.0, 1.24)
    ax_e.set_xlabel("Pairwise cosine agreement (3 seeds, Core 4)", fontsize=8.2, fontweight="bold")
    ax_e.set_title("E. Stochastic 3-seed stability (Core 4)", fontsize=9.8, fontweight="bold", color=NAVY)
    ax_e.text(
        0.97, 0.05,
        "Deterministic (seed=0):\nscVelo, UniTVelo, cellDancer",
        transform=ax_e.transAxes, ha="right", va="bottom", fontsize=7.0, color="#444",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fafafa", ec="#ddd"),
    )
    ax_e.spines[["top", "right"]].set_visible(False)
    ax_e.grid(axis="x", alpha=0.22)

    # Panel F (bottom-right): Wall-clock runtime (Pancreas & Erythroid)
    ax_f = axes[1, 2]
    rt_methods = [
        ("lineagevi_gene", "PathVelo", "#084081"),
        ("scvelo_stochastic", "scVelo stoch", "#a6d854"),
        ("scvelo_dynamical", "scVelo dyn", "#66c2a5"),
        ("velovi", "veloVI", "#fc8d62"),
        ("unitvelo_unified", "UniTVelo", "#8da0cb"),
        ("celldancer", "cellDancer", "#a6761d"),
        ("cell2fate", "cell2fate", "#e78ac3"),
        ("regvelo", "RegVelo 1.0", "#e34a33"),
    ]
    xf = np.arange(len(rt_methods))
    wf = 0.36
    for idx_d, (dkey, dlbl, dcol) in enumerate([("pancreas", "Pancreas (3.7k)", "#1b6ca8"), ("erythroid_full", "Erythroid (9.8k)", "#2ca25f")]):
        vals = [s1[dkey][mk]["runtime_s"] if ("n_seeds" in s1[dkey].get(mk, {}) and s1[dkey][mk].get("runtime_s")) else np.nan for mk, _, _ in rt_methods]
        bars = ax_f.bar(xf + (idx_d - 0.5) * wf, vals, width=wf, label=dlbl, color=dcol, alpha=0.90)
        for bx, v in zip(bars, vals):
            if np.isfinite(v):
                txt = f"{v:.0f}s" if v < 120 else f"{v/60:.0f}m"
                ax_f.text(bx.get_x() + bx.get_width() / 2, v * 1.15, txt, ha="center", va="bottom", fontsize=6.9, rotation=90)
    ax_f.set_yscale("log")
    ax_f.set_ylim(2, 12000)
    ax_f.set_xticks(xf)
    ax_f.set_xticklabels([lbl for _, lbl, _ in rt_methods], rotation=32, ha="right", fontsize=7.8)
    ax_f.set_ylabel("Runtime / seed (s, log)", fontsize=8.4, fontweight="bold")
    ax_f.set_title("F. Compute scaling (single 8 GB GPU)", fontsize=9.8, fontweight="bold", color=NAVY)
    ax_f.legend(loc="upper left", fontsize=7.4, frameon=True)
    ax_f.spines[["top", "right"]].set_visible(False)
    ax_f.grid(axis="y", which="both", alpha=0.22)

    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"v015_bench_axes.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Saved figures/v015_bench_axes.{pdf,png}")


def make_fig3_atlas89k():
    s1 = json.loads((RES_BL / "stage1_all_summary.json").read_text())
    atl = s1["gastrulation_atlas"]
    fixed_path = RES_BL / "atlas89k_fixed_hodge.json"
    fixed_atl = json.loads(fixed_path.read_text())["atlas89k_unified29_fixed_hodge"] if fixed_path.exists() else {}
    rows = [
        ("lineagevi_gene", "PathVelo (gene)", "#084081"),
        ("lineagevi_pinv", "PathVelo (pinv)", "#2b8cbe"),
        ("lineagevi_jvp", "PathVelo (jvp)", "#1b6ca8"),
        ("velovi", "veloVI", "#fc8d62"),
        ("scvelo_stochastic", "scVelo stochastic", "#a6d854"),
        ("cell2fate", "cell2fate", "#e78ac3"),
        ("unitvelo_unified", "UniTVelo (unified)", "#8da0cb"),
        ("regvelo", "RegVelo 1.0", "#e34a33"),
        ("celldancer", "cellDancer", "#a6761d"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.4), dpi=220, gridspec_kw={"width_ratios": [1.34, 1.0], "wspace": 0.34})
    y = np.arange(len(rows))
    h = 0.26
    for idx, (k, lbl, col) in enumerate(rows):
        rec = atl.get(k)
        if rec and "n_seeds" in rec:
            frec = fixed_atl.get(k, {})
            fwd_frac = rec["fwd_mean"] / max(rec.get("n_trans", 29), 1)
            pt_auc = frec.get("pt_auc", rec.get("pt_auc", np.nan))
            rho = frec.get("pt_spearman", rec.get("pt_spearman", np.nan))
            ax1.barh(idx - h, fwd_frac, height=h, color="#1b6ca8", label="Fwd transitions / 29" if idx == 0 else None)
            if np.isfinite(pt_auc):
                ax1.barh(idx, pt_auc, height=h, color="#2ca25f", alpha=0.88, label="Antisymmetric Hodge PT AUC" if idx == 0 else None)
            if np.isfinite(rho):
                ax1.barh(idx + h, max(rho, 0.0), height=h, color="#d95f0e", alpha=0.88, label="E6.5→E8.5 Spearman ρ" if idx == 0 else None)
            ax1.text(fwd_frac + 0.015, idx - h, f"{int(round(rec['fwd_mean']))}/29 (net {rec['net_mean']:+.3f})", va="center", fontsize=7.4, fontweight="bold" if idx < 3 else "normal")
            if np.isfinite(pt_auc):
                ax1.text(pt_auc + 0.015, idx, f"{_rhu(pt_auc, 3)}", va="center", fontsize=7.4)
            if np.isfinite(rho):
                ax1.text(max(rho, 0.0) + 0.015, idx + h, f"{_rhu(rho, 3, signed=True)}", va="center", fontsize=7.4)
        else:
            if k == "cell2fate":
                err_txt = "Measured 45.5 s/ep (~6.3 h proj.) + >31 GB RAM"
            elif k == "unitvelo_unified":
                err_txt = "GPU OOM at 77 s (8 GB VRAM)"
            else:
                err_txt = "Not run on 89k (CPU-bound / >10 h proj.)"
            ax1.barh(idx, 0.96, height=0.68, color="#eeeeee", edgecolor="#bbbbbb", hatch="///", lw=0.6)
            ax1.text(0.48, idx, err_txt, ha="center", va="center", fontsize=7.6, color="#444444", fontweight="bold")

    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for _, lbl, _ in rows], fontsize=8.6)
    for i_y in range(3):
        ax1.get_yticklabels()[i_y].set_fontweight("bold")
    ax1.invert_yaxis()
    ax1.set_xlim(0, 1.26)
    ax1.set_xlabel("Atlas accuracy / biological ordering score (higher is better)", fontsize=8.8, fontweight="bold")
    ax1.set_title("A. 89,267-cell Mouse Gastrulation Atlas accuracy (29 canonical edges)", fontsize=10.0, fontweight="bold", color=NAVY)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=8.0, frameon=True)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.grid(axis="x", alpha=0.22)

    rt_rows = [r for r in rows if r[0] not in ("lineagevi_pinv", "lineagevi_jvp")]
    y2 = np.arange(len(rt_rows))
    for idx, (k, lbl, col) in enumerate(rt_rows):
        rec = atl.get(k)
        if rec and "n_seeds" in rec and rec.get("runtime_s") is not None:
            mins = rec["runtime_s"] / 60.0
            ax2.barh(idx, mins, height=0.58, color=col, edgecolor="#333", lw=0.6)
            if k == "lineagevi_gene":
                prog_fwd = int(round(atl["lineagevi_pinv"]["fwd_mean"]))
                extra = f"  ({prog_fwd}/29 prog, {int(round(rec['fwd_mean']))}/29 gene)"
            else:
                extra = f"  ({int(round(rec['fwd_mean']))}/29 fwd)"
            ax2.text(mins + 0.6, idx, f"{mins:.1f} min{extra}", va="center", fontsize=7.6, fontweight="bold" if idx == 0 else "normal")
        elif k == "cell2fate":
            ax2.barh(idx, 34, height=0.58, color="#f4e6e6", edgecolor="#cc8888", hatch="///", lw=0.6)
            ax2.text(17, idx, "45.5 s/ep (~6.3 h proj.) + >31 GB RAM", ha="center", va="center", fontsize=7.5, color="#8b0000", fontweight="bold")
        elif k == "unitvelo_unified":
            ax2.barh(idx, 34, height=0.58, color="#f4e6e6", edgecolor="#cc8888", hatch="///", lw=0.6)
            ax2.text(17, idx, "GPU OOM @ 77 s", ha="center", va="center", fontsize=7.6, color="#8b0000", fontweight="bold")
        else:
            ax2.barh(idx, 34, height=0.58, color="#eeeeee", edgecolor="#bbbbbb", hatch="///", lw=0.6)
            ax2.text(17, idx, "Not run (CPU-bound / >10 h proj.)", ha="center", va="center", fontsize=7.5, color="#444444")

    ax2.set_yticks(y2)
    ax2.set_yticklabels(["PathVelo" if k == "lineagevi_gene" else lbl for k, lbl, _ in rt_rows], fontsize=8.6)
    ax2.get_yticklabels()[0].set_fontweight("bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 46)
    ax2.set_xlabel("Wall-clock runtime on single 8 GB GPU (minutes)", fontsize=8.8, fontweight="bold")
    ax2.set_title("B. Single-workstation scalability (RTX 2070 SUPER 8 GB)", fontsize=10.0, fontweight="bold", color=NAVY)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(axis="x", alpha=0.22)

    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"v014_atlas89k_comparison.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Saved figures/v014_atlas89k_comparison.{pdf,png}")


def make_fig5_labeling():
    """Fig. 6: Unified post-B5 matched metabolic-labeling benchmark (identical shared kNN, FUCCI formula & Hodge)."""
    d = json.loads((RES / "phase2_labeling_matched_benchmark.json").read_text())["datasets"]
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.8), dpi=220)
    w = 0.36

    # Panel A: FUCCI RPE1 Pulse (identical shared ref_knn + identical pos-cos k=20 circular formula)
    ax = axes[0]
    rpe = d["fucci_rpe1_pulse"]
    labels = ["PV lab\n(pinv)", "PV lab\n(gene)", "PV spl.\n(pinv)", "PV spl.\n(gene)", "Dynamo\n(det)", "Dynamo\n(stoch)"]
    keys_a = [
        "pathvelo_labeling_batch_pinv",
        "pathvelo_labeling_batch_gene",
        "pathvelo_splicing_batch_pinv",
        "pathvelo_splicing_batch_gene",
        "dynamo_kin_deterministic",
        "dynamo_kin_stochastic",
    ]
    nets = [rpe[k]["net_mean"] for k in keys_a]
    circs = [rpe[k]["circ_pct_poscos_k20"] / 100.0 for k in keys_a]
    x = np.arange(len(labels))
    b1 = ax.bar(x - w / 2, nets, width=w, color="#1b6ca8", label="Mean net CBDir")
    b2 = ax.bar(x + w / 2, circs, width=w, color="#2ca25f", alpha=0.86, label="FUCCI circ. align (pos-cos)")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.018, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(-0.05, 1.06)
    ax.axhline(0, color="#333", lw=0.7)
    ax.set_title("A. scEU-seq RPE1-FUCCI Pulse (N = 2,793)", fontsize=9.6, fontweight="bold", color=NAVY)
    ax.legend(loc="upper right", fontsize=7.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22)

    # Panel B: scNT-seq KCl Neurons (100% matched pooled shared graph + post-B5 Hodge)
    ax = axes[1]
    scnt = d["scnt_neurons"]
    labels_b = ["PV lab\n(pinv)", "PV lab\n(gene)", "PV spl.\n(pinv)", "PV spl.\n(gene)", "Dynamo\n(stoch)"]
    keys_b = [
        "pathvelo_labeling_pinv",
        "pathvelo_labeling_gene",
        "pathvelo_splicing_pinv",
        "pathvelo_splicing_gene",
        "dynamo_oneshot_stochastic",
    ]
    nets_b = [scnt[k]["net_mean"] for k in keys_b]
    rhos_b = [scnt[k]["pt_spearman"] for k in keys_b]
    x = np.arange(len(labels_b))
    b1 = ax.bar(x - w / 2, nets_b, width=w, color="#1b6ca8", label="Mean net CBDir")
    b2 = ax.bar(x + w / 2, rhos_b, width=w, color="#d95f0e", alpha=0.86, label="Hodge PT vs KCl min (ρ)")
    for idx_b, bars in enumerate((b1, b2)):
        dx = -0.055 if idx_b == 0 else 0.055
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2 + dx, v + (0.014 if v >= 0 else -0.018), f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_b, fontsize=7.6)
    ax.set_ylim(-0.16, 0.52)
    ax.axhline(0, color="#333", lw=0.7)
    ax.set_title("B. scNT-seq KCl Neurons (N = 3,066)", fontsize=9.6, fontweight="bold", color=NAVY)
    ax.legend(loc="upper right", fontsize=7.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22)

    # Panel C: scEU-seq Organoids Pulse-120 (shared ref_pca + post-B5 Hodge; batch & pooled shown honestly)
    ax = axes[2]
    org = d["sceu_organoid"]
    labels_c = ["PV lab\n(batch, g)", "PV lab\n(batch, p)", "PV lab\n(pool, p)", "PV spl.\n(batch, g)", "Dynamo\n(stoch)"]
    keys_c = [
        "pathvelo_labeling_batch_gene",
        "pathvelo_labeling_batch_pinv",
        "pathvelo_labeling_pooled_pinv",
        "pathvelo_splicing_batch_gene",
        "dynamo_oneshot_stochastic",
    ]
    mon = [org[k]["pt_monocle_rho"] for k in keys_c]
    gfp = [org[k]["pt_neg_gfp_rho"] for k in keys_c]
    x = np.arange(len(labels_c))
    b1 = ax.bar(x - w / 2, mon, width=w, color="#1b6ca8", label="Hodge PT vs Monocle (ρ)")
    b2 = ax.bar(x + w / 2, gfp, width=w, color="#756bb1", alpha=0.88, label="Hodge PT vs −Lgr5-GFP (ρ)")
    for idx_c, bars in enumerate((b1, b2)):
        dx = -0.038 if idx_c == 0 else 0.038
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2 + dx, v + (0.016 if v >= 0 else -0.020), f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=6.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_c, fontsize=7.3)
    ax.set_ylim(-0.18, 0.78)
    ax.axhline(0, color="#333", lw=0.7)
    ax.set_title("C. scEU-seq Organoids Pulse-120 (N = 1,373)", fontsize=9.6, fontweight="bold", color=NAVY)
    ax.legend(loc="upper left", fontsize=7.1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22)

    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"v014_labeling_vs_dynamo.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Saved figures/v014_labeling_vs_dynamo.{pdf,png}")


def make_fig7_perturbation():
    crispr = json.loads((RES / "check1_crispr_per_ko.json").read_text())["pigment_per_ko"]
    c19 = json.loads((RES / "check1_crispr_19ko_common.json").read_text())["common_19"]["pathvelo_perturb_prog_clamp_gp"]
    pbio = json.loads((RES / "perturb_biology_showcase.json").read_text())
    p68 = json.loads((RES / "phase2_pancreas_all68_clamps.json").read_text())

    fig = plt.figure(figsize=(16.4, 6.4), dpi=220)
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.05, 1.25, 1.02], wspace=0.40)

    # Panel A: Zebrafish Neural Crest CRISPR (showing elf1, ets1, erf+erfl3, mitfa honestly!)
    ax_a = fig.add_subplot(gs[0, 0])
    xs = np.array([r["exp_neg_log2fc"] for r in crispr], float)
    ys = np.array([r["lvi_gp_depletion"] * 1000.0 for r in crispr], float)
    is_m = np.array([r["is_mitf_tfe"] for r in crispr], bool)
    names = [r["sgRNA_group"] for r in crispr]

    ax_a.axhline(0, color="#94A3B8", linestyle=":", linewidth=0.9)
    ax_a.axvline(0, color="#94A3B8", linestyle=":", linewidth=0.9)
    m_sl, b_int = np.polyfit(xs, ys, 1)
    x_lin = np.linspace(xs.min() - 0.15, xs.max() + 0.15, 50)
    ax_a.plot(x_lin, m_sl * x_lin + b_int, "--", color="#94A3B8", linewidth=1.2, zorder=1)
    ax_a.scatter(xs[~is_m], ys[~is_m], s=46, color=NAVY, alpha=0.82, edgecolor="white", linewidth=0.6, label="Other TF KOs (n=15)", zorder=3)
    ax_a.scatter(xs[is_m], ys[is_m], s=78, color=CORAL, edgecolor="white", linewidth=0.8, marker="D", label="MITF/TFE KOs (n=5)", zorder=4)

    label_offsets = {
        "tfec": (-14, 8),
        "mitfa_tfec": (6, 5),
        "mitfa_tfec_tfeb": (6, 2),
        "tfec_mitfa_bhlhe40": (6, -13),
        "mitfa": (7, -3),
        "elf1": (-30, 5),
        "ets1": (7, -2),
        "erf_erfl3": (-52, -3),
        "elk3": (6, -9),
    }
    for x0, y0, nm, mf in zip(xs, ys, names, is_m):
        if nm in label_offsets:
            dx, dy = label_offsets[nm]
            lbl_txt = nm.replace("_", "+")
            if nm == "elf1":
                lbl_txt = "elf1 (#2)"
            elif nm == "mitfa":
                lbl_txt = "mitfa (#8)"
            ax_a.annotate(
                lbl_txt,
                xy=(x0, y0), xytext=(dx, dy), textcoords="offset points",
                fontsize=7.3, fontweight="bold" if (mf or nm == "elf1") else "normal",
                color=CORAL if mf else ("#B45309" if nm == "elf1" else "#334155"),
            )

    ax_a.text(
        0.03, 0.97,
        "Matched 19 shared KOs (8 s vs 20.1 min):\n"
        f"• Pigment ρ = +{c19['pigment_spearman']:.3f} [95% CI {c19['pigment_rho_ci95'][0]:.2f}–{c19['pigment_rho_ci95'][1]:.2f}]\n"
        f"• MITF/TFE AUROC = {c19['pigment_mitf_tfe_auroc']:.3f} [{c19['mitf_auroc_ci95'][0]:.2f}–{c19['mitf_auroc_ci95'][1]:.2f}] (RegV: 0.886)\n"
        f"• Pooled AUROC = {c19['pooled_auroc']:.3f} (RegV: 0.632)",
        transform=ax_a.transAxes, ha="left", va="top", fontsize=7.1,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8FAFC", edgecolor="#CBD5E1", alpha=0.95),
    )
    ax_a.set_ylim(-8.6, 11.8)
    ax_a.set_xlim(-0.65, 2.55)
    ax_a.set_xlabel("Experimental CRISPR Pigment depletion (−log₂ FC)", fontsize=8.5, fontweight="bold")
    ax_a.set_ylabel("Predicted Pigment depletion score (×10⁻³)", fontsize=8.5, fontweight="bold")
    ax_a.set_title("A. Zebrafish CRISPR validation (20 KOs; 19 matched)", fontsize=9.8, fontweight="bold", color=NAVY, pad=8)
    ax_a.legend(loc="lower right", fontsize=7.5, frameon=True, facecolor="white")
    ax_a.spines[["top", "right"]].set_visible(False)
    ax_a.grid(alpha=0.2, linestyle="--")

    # Panel B: ALL Pancreas perturbations + ALL controls + 68-GP empirical null band (3-seed mean +/- s.d.)
    ax_b = fig.add_subplot(gs[0, 1])
    pan_map = {p["label"]: p for p in pbio["pancreas"]["perturbations"]}
    neg_map = {p["label"]: p for p in pbio["pancreas_single_negctrl"]}
    rows_b = [
        ("KO: Beta Cells (2-GP)", pan_map["KO: Beta Cells"]["delta_prog_fates"], pan_map["KO: Beta Cells"]["delta_prog_fates_sd"]),
        ("KO: Alpha Cells", pan_map["KO: Alpha Cells"]["delta_prog_fates"], pan_map["KO: Alpha Cells"]["delta_prog_fates_sd"]),
        ("KO: Delta Cells", pan_map["KO: Delta Cells"]["delta_prog_fates"], pan_map["KO: Delta Cells"]["delta_prog_fates_sd"]),
        ("KO: Insulin Secretion", pan_map["KO: Insulin Secretion"]["delta_prog_fates"], pan_map["KO: Insulin Secretion"]["delta_prog_fates_sd"]),
        ("KO: Ductal (off ctrl)", pan_map["KO: Ductal Cells"]["delta_prog_fates"], pan_map["KO: Ductal Cells"]["delta_prog_fates_sd"]),
        ("Ctrl: 4-GP non-endo", pan_map["NegCtrl: Myogenesis / Bile Acid"]["delta_prog_fates"], pan_map["NegCtrl: Myogenesis / Bile Acid"]["delta_prog_fates_sd"]),
        ("Ctrl: Coagulation (1-GP)", neg_map["NegCtrl: Coagulation (1-GP)"]["delta_prog_fates"], neg_map["NegCtrl: Coagulation (1-GP)"]["delta_prog_fates_sd"]),
        ("Ctrl: Spermatog. (1-GP)", neg_map["NegCtrl: Spermatogenesis (1-GP)"]["delta_prog_fates"], neg_map["NegCtrl: Spermatogenesis (1-GP)"]["delta_prog_fates_sd"]),
        ("Ctrl: Bile Acid (1-GP)", neg_map["NegCtrl: Bile Acid (1-GP)"]["delta_prog_fates"], neg_map["NegCtrl: Bile Acid (1-GP)"]["delta_prog_fates_sd"]),
    ]
    # Shade empirical 5th–95th percentile of ALL 68 single-GP 3-seed mean downward Beta shifts!
    q5_b = p68["clamp_low_summary"]["beta_pp_quantiles"]["5"]
    q95_b = p68["clamp_low_summary"]["beta_pp_quantiles"]["95"]
    ax_b.axvspan(q5_b, q95_b, color="#E2E8F0", alpha=0.55, zorder=0, label=f"All-68 GP β 5–95% [{q5_b:+.1f}, {q95_b:+.1f}]")

    fates = ["Alpha", "Beta", "Delta", "Epsilon"]
    f_cols = {"Alpha": AMBER, "Beta": NAVY, "Delta": TEAL, "Epsilon": PURPLE}
    yb = np.arange(len(rows_b))
    bh = 0.19
    for fi, fate in enumerate(fates):
        vals = [r[1][fate] * 100.0 for r in rows_b]
        sds = [r[2][fate] * 100.0 for r in rows_b]
        offset = (fi - 1.5) * bh
        ax_b.barh(
            yb + offset, vals, bh, xerr=sds,
            color=f_cols[fate], label=f"ΔP({fate})", zorder=3,
            error_kw=dict(ecolor="#334155", elinewidth=0.7, capsize=1.3, alpha=0.8),
        )

    ax_b.axvline(0, color="#334155", linewidth=0.9, zorder=4)
    ax_b.axhline(4.5, color="#64748B", linewidth=0.9, linestyle="--", zorder=4)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([r[0] for r in rows_b], fontsize=7.9, fontweight="bold")
    ax_b.invert_yaxis()
    ax_b.set_xlim(-27, 27)
    med_b = p68["clamp_low_summary"]["abs_beta_median_pp"]
    ax_b.set_xlabel(f"Progenitor ΔP (pp, 5-seed mean ± s.d.; med |Δβ|={med_b:.2f})", fontsize=7.9, fontweight="bold")
    ax_b.set_title("B. Pancreas clamps & null audit (5-seed mean ± s.d.)", fontsize=9.4, fontweight="bold", color=NAVY, pad=8)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=7.0, ncol=3, frameon=True, facecolor="white", framealpha=0.95)
    ax_b.spines[["top", "right"]].set_visible(False)
    ax_b.grid(axis="x", alpha=0.2, linestyle="--")

    # Panel C: C1 (Pancreas OE G2M+E2F) & C2 (Bone Marrow ALL 5 perturbations, 3-seed mean +/- s.d.)
    ax_c = fig.add_subplot(gs[0, 2])
    ax_c.set_axis_off()
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 2], height_ratios=[1.25, 0.95], hspace=0.46)

    ax_c1 = fig.add_subplot(gs_c[0, 0])
    oe_g2m = pan_map["OE: G2-M + E2F (Proliferation)"]
    g_down_list = oe_g2m["top_down_nonmember_genes"][:5]
    g_up_list = oe_g2m["top_up_nonmember_genes"][:5]
    g_items = [(k, v) for k, v in g_down_list] + [(k, v) for k, v in g_up_list]
    yg = np.arange(len(g_items))
    vals_g = [v for _, v in g_items]
    ax_c1.barh(yg, vals_g, height=0.68, color=[CORAL if v < 0 else TEAL for v in vals_g])
    ax_c1.axvline(0, color="#334155", linewidth=0.9)
    for idx, v in enumerate(vals_g):
        ax_c1.text(v + (-1.4 if v < 0 else 1.4), idx, f"{v:+.1f}", ha="right" if v < 0 else "left", va="center", fontsize=6.6, fontweight="bold", color=CORAL if v < 0 else TEAL)
    ax_c1.set_yticks(yg)
    ax_c1.set_yticklabels([k for k, _ in g_items], fontsize=7.0, fontweight="bold")
    ax_c1.invert_yaxis()
    ax_c1.set_xlim(-55, 29)
    ax_c1.set_xlabel("5-seed mean non-member Δ(u̇+ṡ)", fontsize=7.6, fontweight="bold")
    ax_c1.set_title("C1. Pancreas OE: G2-M + E2F (top-5 down & up)", fontsize=8.8, fontweight="bold", color=NAVY, pad=5)
    ax_c1.spines[["top", "right"]].set_visible(False)
    ax_c1.grid(axis="x", alpha=0.2, linestyle="--")

    # C2: ALL 5 Bone Marrow perturbations on percentage-point scale (pp, 5-seed mean +/- s.d.)!
    ax_c2 = fig.add_subplot(gs_c[1, 0])
    bm_map = {p["label"]: p for p in pbio["bonemarrow"]["perturbations"]}
    bm_base = pbio["bonemarrow"]["base_prog_fates"]
    bm_rows = [
        ("KO: Heme+Ery → Ery_2", bm_map["KO: Heme + Erythroid"]["delta_prog_fates"]["Ery_2"] * 100.0, bm_map["KO: Heme + Erythroid"]["delta_prog_fates_sd"]["Ery_2"] * 100.0, CORAL),
        ("OE: Heme → Ery_2", bm_map["OE: Heme Metabolism"]["delta_prog_fates"]["Ery_2"] * 100.0, bm_map["OE: Heme Metabolism"]["delta_prog_fates_sd"]["Ery_2"] * 100.0, TEAL),
        ("Ctrl: Bile+Sperm → Ery_2", bm_map["NegCtrl: Pancreas / Spermatogenesis"]["delta_prog_fates"]["Ery_2"] * 100.0, bm_map["NegCtrl: Pancreas / Spermatogenesis"]["delta_prog_fates_sd"]["Ery_2"] * 100.0, SLATE),
        ("KO: Mono+Mac → Mono_2", bm_map["KO: Monocytes + Macrophages"]["delta_prog_fates"]["Mono_2"] * 100.0, bm_map["KO: Monocytes + Macrophages"]["delta_prog_fates_sd"]["Mono_2"] * 100.0, AMBER),
        ("KO: DCs → DCs", bm_map["KO: Dendritic Cells"]["delta_prog_fates"]["DCs"] * 100.0, bm_map["KO: Dendritic Cells"]["delta_prog_fates_sd"]["DCs"] * 100.0, AMBER),
    ]
    ym = np.arange(len(bm_rows))
    ax_c2.barh(
        ym, [r[1] for r in bm_rows], height=0.60, xerr=[r[2] for r in bm_rows],
        color=[r[3] for r in bm_rows],
        error_kw=dict(ecolor="#334155", elinewidth=0.95, capsize=2.2, alpha=0.85),
    )
    ax_c2.axvline(0, color="#334155", linewidth=0.9)
    for idx, (_, v, sd, col) in enumerate(bm_rows):
        if v < 0:
            x_txt = v - sd - 0.12
            ha = "right"
        else:
            x_txt = v + sd + 0.12
            ha = "left"
        ax_c2.text(x_txt, idx, f"{v:+.2f}±{sd:.2f}", ha=ha, va="center", fontsize=6.9, fontweight="bold", color=col if col != SLATE else "#444")
    ax_c2.set_yticks(ym)
    ax_c2.set_yticklabels([r[0] for r in bm_rows], fontsize=7.5, fontweight="bold")
    ax_c2.invert_yaxis()
    ax_c2.set_xlim(-2.65, 4.95)
    ax_c2.set_xlabel(f"Target ΔP (pp; base {bm_base['Mono_2']*100:.1f}% Mono, {bm_base['Ery_2']*100:.1f}% Ery)", fontsize=7.5, fontweight="bold")
    ax_c2.set_title("C2. Bone Marrow clamps (all 5, 5-seed mean ± s.d.)", fontsize=8.8, fontweight="bold", color=NAVY, pad=5)
    ax_c2.spines[["top", "right"]].set_visible(False)
    ax_c2.grid(axis="x", alpha=0.2, linestyle="--")

    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"v015_perturbation_biology.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Saved figures/v015_perturbation_biology.{pdf,png}")


def make_fig6_residual():
    d = json.loads((RES / "phase2_residual_fixed_benchmark.json").read_text())
    pa = d["part_a_per_dataset"]
    ps = d["part_a_summary"]
    pb = d["part_b_heldout"]
    pc = d["part_c_hallmark"]

    fig = plt.figure(figsize=(16.0, 10.6), dpi=220)
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.05, 1.10], width_ratios=[1.18, 1.0], hspace=0.50, wspace=0.28)

    # Panel A: 15-dataset zero-leakage held-out bi-CV R^2_val & adaptive r_auto (B7 fixed!)
    ax_a = fig.add_subplot(gs[0, 0])
    ds_order = [
        ("pancreas", "Pancreas"),
        ("erythroid_full", "Erythroid"),
        ("gastrulation_e75", "Gastr. E7.5"),
        ("bonemarrow", "Bone Marrow"),
        ("forebrain", "Forebrain"),
        ("retina", "Retina"),
        ("hindbrain_pons", "Hindbrain"),
        ("small_intestine", "Small Int."),
        ("hematopoiesis", "Hematop."),
        ("dentategyrus", "Dentate G."),
        ("scnt_neurons", "scNT Neur."),
        ("fucci_rpe1", "FUCCI"),
        ("rpe_phase", "RPE Phase"),
        ("gastrulation_atlas", "Atlas 89k"),
    ]
    labels_a = [lbl for _, lbl in ds_order] + ["13-ds Mean"]
    r2_bef = [pa[k]["r2_val_before"] for k, _ in ds_order] + [ps["mean13_r2_val_before"]]
    r2_aft = [pa[k]["r2_val_after"] for k, _ in ds_order] + [ps["mean13_r2_val_after"]]
    net_ann = [pa[k]["pinv_ann"]["net_mean"] for k, _ in ds_order] + [ps["mean13_ann_pinv_net"]]
    net_ful = [pa[k]["pinv_full"]["net_mean"] for k, _ in ds_order] + [ps["mean13_full_pinv_net"]]
    r_autos = [pa[k]["n_residual_auto"] for k, _ in ds_order] + [int(round(ps["median13_n_residual_auto"]))]

    x = np.arange(len(labels_a))
    w = 0.36
    ax_a.bar(x - w / 2, r2_bef, w, color="#94A3B8", label="Annotated held-out $R^2_{\\mathrm{val}}$")
    ax_a.bar(x + w / 2, r2_aft, w, color=TEAL, label="+ Orth. res. held-out $R^2_{\\mathrm{val}}$")
    ax_a.axvline(len(ds_order) - 0.5, color="#475569", linestyle=":", linewidth=1.0)

    ax_a2 = ax_a.twinx()
    ax_a2.plot(x, net_ann, "o--", color="#475569", markersize=4.5, linewidth=1.1, label="Annotated pinv net")
    ax_a2.plot(x, net_ful, "s-", color=CORAL, markersize=4.8, linewidth=1.4, label="Full pinv net")
    ax_a2.set_ylim(-0.02, 0.54)
    ax_a2.set_ylabel("Mean anti-symmetric net CBDir", fontsize=8.6, fontweight="bold", color=CORAL)
    ax_a2.tick_params(axis="y", colors=CORAL, labelsize=8.0)
    ax_a2.spines["top"].set_visible(False)

    ax_a.text(
        0.99, 0.96,
        f"13-ds held-out $R^2_{{\\mathrm{{val}}}}$: {ps['mean13_r2_val_before']:.2f} → {ps['mean13_r2_val_after']:.2f}\n"
        f"13-ds pinv: {ps['mean13_ann_pinv_net']:+.3f} → {ps['mean13_full_pinv_net']:+.3f} (14/14 >0)\n"
        f"Noise & PBMC null: $r_{{\\mathrm{{auto}}}}=0$ (zero FP)\n"
        f"max|$W_{{\\mathrm{{ann}}}}^T W_{{\\mathrm{{res}}}}$| ≤ 1.1e-6",
        transform=ax_a.transAxes, ha="right", va="top", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1", alpha=0.95),
    )
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([f"{l} (r={r})" for l, r in zip(labels_a, r_autos)], fontsize=7.4, rotation=38, ha="right", rotation_mode="anchor")
    ax_a.set_ylim(0, 1.15)
    ax_a.set_ylabel("Bi-CV median gene $R^2_{\\mathrm{val}}$ (smoothed)", fontsize=8.6, fontweight="bold", color=NAVY)
    ax_a.set_title("A. Raw-verified Horn auto-rank residual GPs across 15 datasets", fontsize=10.0, fontweight="bold", color=NAVY, pad=8)
    ax_a.spines["top"].set_visible(False)
    ax_a.grid(axis="y", alpha=0.22, linestyle="--")
    h1, l1 = ax_a.get_legend_handles_labels()
    h2, l2 = ax_a2.get_legend_handles_labels()
    ax_a.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.92, ncol=2)

    # Panel B: Held-out pathway recovery (strict auto rank r=3-5)
    ax_b = fig.add_subplot(gs[0, 1])
    cases_b = [
        ("pancreas_drop_cellcycle", f"Pancreas\nCell Cycle\n(r={pb['pancreas_drop_cellcycle']['n_residual_auto']})"),
        ("erythroid_drop_heme", f"Erythroid\nHeme/Ery.\n(r={pb['erythroid_drop_heme']['n_residual_auto']})"),
        ("bonemarrow_drop_erythroid", f"Bone Marrow\nEryth./Heme\n(r={pb['bonemarrow_drop_erythroid']['n_residual_auto']})"),
        ("pancreas_drop_beta", f"Pancreas\nBeta/Ins.\n(r={pb['pancreas_drop_beta']['n_residual_auto']})"),
    ]
    xb = np.arange(len(cases_b))
    wb = 0.25
    z_recs = [pb[k]["z_recovery"] for k, _ in cases_b]
    v_recs = [pb[k]["v_recovery"] for k, _ in cases_b]
    r2_vals = [pb[k]["r2_val_after"] for k, _ in cases_b]
    ora_notes = [
        "50/50 mitotic\n$p=1.3\\times 10^{-39}$",
        "30/101 heme\n$p=8.3\\times 10^{-28}$",
        "11/93 ANK1/KEL\n$p=1.5\\times 10^{-5}$",
        "Sub-lineage\n(needs r>3)",
    ]
    b1 = ax_b.bar(xb - wb, z_recs, wb, color=NAVY, label="Activity rec. $|r(z_{\\mathrm{res}}, z^*)|$")
    b2 = ax_b.bar(xb, v_recs, wb, color=TEAL, label="Velocity rec. $|r(v_{\\mathrm{res}}, v^*)|$")
    b3 = ax_b.bar(xb + wb, r2_vals, wb, color="#94A3B8", label="Held-out $R^2_{\\mathrm{val}}$ after")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax_b.text(bar.get_x() + bar.get_width() / 2, h + 0.018, f"{h:.2f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    for i, note in enumerate(ora_notes):
        fc = "#FFF1F2" if i < 3 else "#F1F5F9"
        ec = "#FECDD3" if i < 3 else "#CBD5E1"
        col = CORAL if i < 3 else SLATE
        ax_b.text(
            i, 1.12, note, ha="center", va="bottom", fontsize=7.2, color=col, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", facecolor=fc, edgecolor=ec),
        )
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for _, lbl in cases_b], fontsize=8.0)
    ax_b.set_ylim(0, 1.50)
    ax_b.set_ylabel("Correlation $|r|$ / held-out $R^2_{\\mathrm{val}}$", fontsize=8.6, fontweight="bold", color=NAVY)
    ax_b.set_title("B. Held-out pathway recovery at conservative auto rank", fontsize=10.0, fontweight="bold", color=NAVY, pad=8)
    ax_b.legend(loc="upper center", fontsize=7.1, frameon=True, facecolor="white", ncol=3, columnspacing=0.8)
    ax_b.spines[["top", "right"]].set_visible(False)
    ax_b.grid(axis="y", alpha=0.22, linestyle="--")

    # Panel C: Pancreas + generic MSigDB Hallmark (all 4 auto factors — zero cherry-picking!)
    ax_c = fig.add_subplot(gs[1, 0])
    pan_facs = {f["program"]: f for f in pc["pancreas_hallmark"]["factors"]}
    cl_ord = ["Ductal", "Ngn3 low EP", "Ngn3 high EP", "Pre-endocrine", "Alpha", "Beta", "Delta", "Epsilon"]
    cl_short = ["Ductal", "Ngn3\nlow", "Ngn3\nhigh", "Pre-\nendo", "Alpha", "Beta", "Delta", "Epsilon"]
    selected_pan = [
        ("residual_0", "res_0: Pan-Endocrine\n(Rims2, Jazf1, Dnmt3a)"),
        ("residual_1", "res_1: Ngn3 Precursor\n(padj=3.5e-7, Tecpr1)"),
        ("residual_2", "res_2: Pre-endo Fev Wave\n(Fev, Foxp1, Prdm16)"),
        ("residual_3", "res_3: Beta vs Alpha/Eps\n(Insulin sig. padj=6.9e-3)"),
    ]
    mat_z = np.zeros((len(selected_pan), len(cl_ord)))
    mat_v = np.zeros((len(selected_pan), len(cl_ord)))
    for i, (pid, _) in enumerate(selected_pan):
        f = pan_facs[pid]
        zrow = np.array([f["z_by_cluster"][c] for c in cl_ord], float)
        vrow = np.array([f["v_by_cluster"][c] for c in cl_ord], float)
        mat_z[i] = zrow / max(np.max(np.abs(zrow)), 1e-6)
        mat_v[i] = vrow / max(np.max(np.abs(vrow)), 1e-6)

    im = ax_c.imshow(mat_z, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
    for i in range(len(selected_pan)):
        for j in range(len(cl_ord)):
            vn = mat_v[i, j]
            zv = pan_facs[selected_pan[i][0]]["z_by_cluster"][cl_ord[j]]
            vv = pan_facs[selected_pan[i][0]]["v_by_cluster"][cl_ord[j]]
            txt_col = "white" if abs(mat_z[i, j]) > 0.55 else "#0F172A"
            if vn >= 0.45:
                ax_c.text(j, i, f"▲\nV={vv:+.2f}", ha="center", va="center", fontsize=6.9, fontweight="bold", color=txt_col)
            elif vn <= -0.45:
                ax_c.text(j, i, f"▼\nV={vv:+.2f}", ha="center", va="center", fontsize=6.9, fontweight="bold", color=txt_col)
            elif abs(mat_z[i, j]) > 0.72:
                ax_c.text(j, i, f"z={zv:+.2f}", ha="center", va="center", fontsize=7.0, color=txt_col)

    ax_c.set_xticks(np.arange(len(cl_ord)))
    ax_c.set_xticklabels(cl_short, fontsize=8.0)
    ax_c.set_yticks(np.arange(len(selected_pan)))
    ax_c.set_yticklabels([lbl for _, lbl in selected_pan], fontsize=8.0, fontweight="bold")
    ab_p = pc["pancreas_hallmark"]["ablation_pca_nmf"]
    ax_c.set_title(
        f"C. Pancreas + Hallmark (all r=4 auto; val $R^2$=0.71 vs PCA {ab_p['pca_orth']['r2_val_after']:.2f}, NMF {ab_p['nmf_orth']['r2_val_after']:.2f})",
        fontsize=9.3, fontweight="bold", color=NAVY, pad=8,
    )
    cbar = fig.colorbar(im, ax=ax_c, fraction=0.032, pad=0.02)
    cbar.set_label("Row-norm. residual activity $Z_{\\mathrm{res}}$", fontsize=8.0)
    cbar.ax.tick_params(labelsize=7.6)

    # Panel D: scNT-seq 4sU KCl Neurons + generic Hallmark (r_auto=4; residual_0 & residual_2)
    ax_d = fig.add_subplot(gs[1, 1])
    sc_facs = {f["program"]: f for f in pc["scnt_neurons_hallmark"]["factors"]}
    t_str = ["0", "15", "30", "60", "120"]
    t_idx = np.arange(len(t_str))
    f0 = sc_facs["residual_0"]  # rho=+0.829 (Vgf, Erf, Msmo1, Crem)
    f2 = sc_facs["residual_2"]  # Early 0-30 min pulse shutting off at 60 min (V=-2.84)

    z0 = [f0["z_by_time"][t] for t in t_str]
    v0 = [f0["v_by_time"][t] for t in t_str]
    z2 = [f2["z_by_time"][t] for t in t_str]
    v2 = [f2["v_by_time"][t] for t in t_str]

    l_z0 = ax_d.plot(t_idx, z0, "o-", color=NAVY, linewidth=2.3, markersize=6.2, label=f"res_0 activity $Z$ (Vgf, Erf, Crem; $\\rho={f0['rho_z_time']:+.3f}$)")
    l_z2 = ax_d.plot(t_idx, z2, "s-", color=AMBER, linewidth=2.1, markersize=5.6, label="res_2 activity $Z$ (transient 30 min peak)")
    ax_d.axhline(0, color="#94A3B8", linestyle=":", linewidth=0.9)
    ax_d.set_ylabel("Mean residual GP activity $Z_{\\mathrm{res}}$", fontsize=8.6, fontweight="bold", color=NAVY)
    ax_d.set_ylim(-1.15, 2.25)

    ax_d2 = ax_d.twinx()
    l_v0 = ax_d2.plot(t_idx, v0, "o--", color=TEAL, linewidth=1.9, markersize=5.2, label="res_0 velocity $V$ (surges 30→60 min)")
    l_v2 = ax_d2.plot(t_idx, v2, "s--", color=CORAL, linewidth=1.7, markersize=4.8, label="res_2 velocity $V$ (turns off at 60 min)")
    ax_d2.set_ylabel("Mean kinetic velocity $V_{\\mathrm{res}}$ (4sU mode='labeling')", fontsize=8.4, fontweight="bold", color=TEAL)
    ax_d2.set_ylim(-3.6, 5.6)
    ax_d2.tick_params(axis="y", colors=TEAL, labelsize=8.0)
    ax_d2.spines["top"].set_visible(False)

    ax_d2.annotate(
        "Velocity leads\nactivity peak",
        xy=(2.95, v0[3]), xytext=(2.45, 3.45),
        ha="center",
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2),
        fontsize=7.6, fontweight="bold", color=TEAL,
    )
    ax_d2.annotate(
        f"Pulse shutdown\n(V = {v2[3]:+.2f})".replace("-", "−"),
        xy=(3.0, v2[3]), xytext=(1.55, -3.15),
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.2),
        fontsize=7.6, fontweight="bold", color=CORAL,
    )

    ax_d.set_xticks(t_idx)
    ax_d.set_xticklabels([f"{t} min" for t in t_str], fontsize=8.5)
    ax_d.set_xlabel("Experimental KCl stimulation time (physical stopwatch)", fontsize=8.6, fontweight="bold")
    ab_n = pc["scnt_neurons_hallmark"]["ablation_pca_nmf"]
    ax_d.set_title(
        f"D. scNT-seq 4sU + Hallmark (r=4; val $R^2$=0.30 vs PCA {ab_n['pca_orth']['r2_val_after']:.2f}, NMF {ab_n['nmf_orth']['r2_val_after']:.2f})",
        fontsize=9.3, fontweight="bold", color=NAVY, pad=8,
    )
    ax_d.spines["top"].set_visible(False)
    ax_d.grid(axis="y", alpha=0.22, linestyle="--")
    lines = l_z0 + l_v0 + l_z2 + l_v2
    ax_d.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.92)

    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"v015_residual_gp_benchmark.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Saved figures/v015_residual_gp_benchmark.{pdf,png}")


REQUIRED_RESULTS = [
    RES_BL / "stage1_all_summary.json",
    RES_BL / "stage1_rescore_fixed_hodge.json",
    RES / "phase2_fairness_and_shuffled.json",
    RES / "phase2_pbmc_null_expanded.json",
    RES / "phase2_labeling_matched_benchmark.json",
    RES / "check1_crispr_per_ko.json",
    RES / "check1_crispr_19ko_common.json",
    RES / "perturb_biology_showcase.json",
    RES / "phase2_pancreas_all68_clamps.json",
    RES / "phase2_residual_fixed_benchmark.json",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Render publication figures into $PATHVELO_BENCH_ROOT/figures/ from "
            "saved benchmark JSON outputs produced by Steps 1-5 in README.md."
        )
    )
    parser.parse_args()

    missing = [p for p in REQUIRED_RESULTS if not p.exists()]
    if missing:
        rel = "\n".join(f"  - {p.relative_to(ROOT)}" for p in missing)
        raise SystemExit(
            f"Missing {len(missing)} required benchmark summary file(s) under {RES}:\n"
            f"{rel}\n"
            "Run Steps 1-5 in README.md before calling make_figures.py."
        )

    FIG.mkdir(parents=True, exist_ok=True)
    make_fig2_split()
    make_fig3_atlas89k()
    make_fig5_labeling()
    make_fig6_residual()
    make_fig7_perturbation()


if __name__ == "__main__":
    main()
