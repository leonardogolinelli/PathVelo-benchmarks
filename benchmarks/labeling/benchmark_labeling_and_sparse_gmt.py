"""Reproducible PathVelo v0.14.0 upgrade benchmark using the native shipped API:
  1. Sparse GMT rescue (`n_unannotated=16`) on WikiPathways (Pancreas + Bone Marrow)
  2. Native metabolic-labelling mode (`mode='labeling'`, `labeling_time_key`) across
     all 3 real public metabolic-labelling datasets head-to-head against splicing:
       - scEU-seq RPE1-FUCCI (Pulse 2,793 cells + Pulse+Chase 4,495 cells)
       - scNT-seq KCl-stimulated cortical neurons (exact matched 3,066 cells)
       - scEU-seq mouse intestinal organoids (Pulse_120, batch_key='batch_id')
  3. Native pseudotime cycle & backflow diagnostics (`wrap_fraction`, `backflow_fraction`)

Outputs:
  - results/v014_upgrades_summary.json
  - figures/v014_upgrades_summary.png
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
from benchmarks.common.paths import BENCH_ROOT as _BENCH_ROOT, SCRATCH_DIR as _SCRATCH_DIR  # noqa: E402

import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scanpy as sc
import scipy.sparse as sp
import torch
from scipy.stats import mannwhitneyu, spearmanr

import pathvelo as pv
from benchmarks.common.datasets_14 import build_ensg_map, eval_continuous_fucci, filter_present_transitions

warnings.filterwarnings("ignore")

ROOT = _BENCH_ROOT
GMT_GEN = ROOT / "gene_sets/general_panel.gmt"
GMT_WIKI = ROOT / "gene_sets/WikiPathways_2024_Mouse.gmt"
DEV = "cuda" if torch.cuda.is_available() else "cpu"

PAN_TRANS = [
    ("Ductal", "Ngn3 low EP"),
    ("Ngn3 low EP", "Ngn3 high EP"),
    ("Ngn3 high EP", "Pre-endocrine"),
    ("Pre-endocrine", "Alpha"),
    ("Pre-endocrine", "Beta"),
    ("Pre-endocrine", "Delta"),
    ("Pre-endocrine", "Epsilon"),
]
FUCCI_TRANS = [("Q1", "Q2"), ("Q2", "Q3"), ("Q3", "Q4"), ("Q4", "Q1")]
SCNT_TRANS = [("0", "15"), ("15", "30"), ("30", "60"), ("60", "120")]


def bm_transitions(ad: sc.AnnData, key: str = "clusters"):
    lab = ad.obs[key].astype(str).to_numpy()
    nb10 = np.asarray(ad.obsm["knn_indices"])[:, :10]
    pt = ad.obs["palantir_pseudotime"].to_numpy(float)
    med = {c: float(np.median(pt[lab == c])) for c in np.unique(lab)}
    return sorted(
        [
            (a, b)
            for a in med
            for b in med
            if a != b and med[b] - med[a] > 0.02 and (lab[nb10[lab == a]] == b).any(1).sum() >= 30
        ],
        key=lambda ab: (med[ab[0]], med[ab[1]]),
    )


def run_sparse_gmt() -> dict:
    out = {}
    for ds_name, raw_path, trans in [
        ("pancreas_wiki", ROOT / "data/Pancreas/endocrinogenesis_day15.h5ad", PAN_TRANS),
        ("bonemarrow_wiki", ROOT / "data/data/BoneMarrow/human_cd34_bone_marrow.h5ad", None),
    ]:
        out[ds_name] = {}
        for n_un in (0, 16):
            ad = sc.read_h5ad(raw_path)
            ad.var_names_make_unique()
            pv.pp.preprocess(ad, GMT_WIKI, n_top_genes=2000, n_pcs=100, n_unannotated=n_un)
            tr = filter_present_transitions(ad, "clusters", bm_transitions(ad) if trans is None else trans)
            m = pv.PathVelo(ad, seed=0, device=DEV)
            m.fit(batch_size=256, seed=0)
            m.annotate()
            pv.tl.pseudotime(ad, space="program")
            cb_g = pv.metrics.cross_boundary_correctness(ad, "clusters", tr, velocity="velocity")
            cb_p = pv.metrics.cross_boundary_correctness(
                ad, "clusters", tr, state="X_pathvelo", velocity="velocity_gp"
            )
            n_ann = int(ad.uns.get("n_annotated_programs", ad.obsm["X_pathvelo"].shape[1]))
            ad.obsm["X_ann"] = ad.obsm["X_pathvelo"][:, :n_ann]
            ad.obsm["V_ann"] = ad.obsm["velocity_gp"][:, :n_ann]
            cb_a = pv.metrics.cross_boundary_correctness(
                ad, "clusters", tr, state="X_ann", velocity="V_ann"
            )
            outs = m.get_outputs()
            tot = ad.layers["Mu"] + ad.layers["Ms"]
            r2 = float(np.median(1.0 - ((outs["reconstruction"] - tot) ** 2).mean(0) / np.maximum(tot.var(0), 1e-12)))
            rec = {
                "n_vars": int(ad.n_vars),
                "n_prog": int(ad.varm["mask"].shape[1]),
                "n_ann": n_ann,
                "r2": round(r2, 4),
                "gene_fwd": f"{int((cb_g['net']>0.05).sum())}/{len(tr)}",
                "gene_bwd": int((cb_g["net"] < -0.05).sum()),
                "gene_mean": round(float(cb_g["net"].mean()), 4),
                "prog_fwd": f"{int((cb_p['net']>0.05).sum())}/{len(tr)}",
                "prog_bwd": int((cb_p["net"] < -0.05).sum()),
                "prog_mean": round(float(cb_p["net"].mean()), 4),
                "ann_fwd": f"{int((cb_a['net']>0.05).sum())}/{len(tr)}",
                "ann_bwd": int((cb_a["net"] < -0.05).sum()),
                "ann_mean": round(float(cb_a["net"].mean()), 4),
                "pt_meta": {
                    k: round(float(ad.uns["pathvelo_pseudotime"][k]), 4)
                    for k in ("gradient_fraction", "backflow_fraction", "wrap_fraction")
                },
            }
            out[ds_name][f"unann_{n_un}"] = rec
            print(
                f"[Sparse GMT] {ds_name:16s} unann={n_un:2d} | R2={r2:.3f} | "
                f"Gene {rec['gene_fwd']}({rec['gene_bwd']}b) {rec['gene_mean']:+.3f} | "
                f"Prog {rec['prog_fwd']}({rec['prog_bwd']}b) {rec['prog_mean']:+.3f} | "
                f"Ann {rec['ann_fwd']}({rec['ann_bwd']}b) {rec['ann_mean']:+.3f}",
                flush=True,
            )
    return out


def run_labeling_benchmarks() -> dict:
    ensg = build_ensg_map()
    out = {}

    # 1. scEU-seq RPE1-FUCCI Pulse (N=2,793)
    ad_f = sc.read_h5ad(ROOT / "cache/huang/13_mouse_REP1-FUCCI_GSE128365_addUmap.h5ad")
    ad_f.var_names = [ensg.get(str(g).split(".")[0], str(g)) for g in ad_f.var_names]
    ad_f.var_names_make_unique()
    ok = np.isfinite(ad_f.obs["Cell_cycle_relativePos"].astype(float).to_numpy())
    ad_f = ad_f[ok].copy()
    pulse = (ad_f.obs["exp_type"].astype(str) == "Pulse") & (ad_f.obs["time"].astype(str) != "dmso")
    ad_fp = ad_f[pulse.to_numpy()].copy()
    pos = ad_fp.obs["Cell_cycle_relativePos"].astype(float).to_numpy()
    ad_fp.obs["cc_q"] = np.where(pos < 0.25, "Q1", np.where(pos < 0.50, "Q2", np.where(pos < 0.75, "Q3", "Q4")))

    out["fucci_rpe1_pulse"] = {}
    # Splicing on true total s_tot/u_tot
    ad_s = ad_fp.copy()
    ad_s.layers["spliced"] = sp.csr_matrix(ad_fp.layers["spliced"] + ad_fp.layers["su"], dtype=np.float32)
    ad_s.layers["unspliced"] = sp.csr_matrix(ad_fp.layers["unspliced"] + ad_fp.layers["uu"], dtype=np.float32)
    pv.pp.preprocess(ad_s, GMT_GEN, mode="splicing", n_top_genes=2000, n_pcs=100, batch_key="Condition_Id")
    ms = pv.PathVelo(ad_s, mode="splicing", batch_key="Condition_Id", seed=0, device=DEV)
    ms.fit(batch_size=256, seed=0)
    ms.annotate()
    cb_g = pv.metrics.cross_boundary_correctness(ad_s, "cc_q", FUCCI_TRANS, state="Ms", velocity="velocity")
    cb_p = pv.metrics.cross_boundary_correctness(ad_s, "cc_q", FUCCI_TRANS, state="X_pathvelo", velocity="velocity_gp")
    ev = eval_continuous_fucci(ad_s)
    out["fucci_rpe1_pulse"]["splicing"] = {
        "gene_fwd": f"{int((cb_g['net']>0.05).sum())}/4",
        "gene_mean": round(float(cb_g["net"].mean()), 4),
        "prog_fwd": f"{int((cb_p['net']>0.05).sum())}/4",
        "prog_mean": round(float(cb_p["net"].mean()), 4),
        "circ_gene": round(ev["gene_circ_pct_fwd"], 1),
        "circ_prog": round(ev["prog_circ_pct_fwd"], 1),
    }

    # Native Labeling + pulse ODE
    ad_l = ad_fp.copy()
    ad_l.layers["new"] = sp.csr_matrix(ad_fp.layers["spliced"] + ad_fp.layers["unspliced"], dtype=np.float32)
    ad_l.layers["total"] = sp.csr_matrix(
        ad_fp.layers["spliced"] + ad_fp.layers["unspliced"] + ad_fp.layers["su"] + ad_fp.layers["uu"],
        dtype=np.float32,
    )
    pv.pp.preprocess(ad_l, GMT_GEN, mode="labeling", n_top_genes=2000, n_pcs=100, batch_key="Condition_Id")
    ml = pv.PathVelo(ad_l, mode="labeling", batch_key="Condition_Id", labeling_time_key="time", seed=0, device=DEV)
    ml.fit(batch_size=256, seed=0)
    ml.annotate()
    ad_l.layers["Ms"] = ad_l.layers["Mt"]  # for eval_continuous_fucci compatibility
    cb_g = pv.metrics.cross_boundary_correctness(ad_l, "cc_q", FUCCI_TRANS, state="Mt", velocity="velocity")
    cb_p = pv.metrics.cross_boundary_correctness(ad_l, "cc_q", FUCCI_TRANS, state="X_pathvelo", velocity="velocity_gp")
    ev = eval_continuous_fucci(ad_l)
    out["fucci_rpe1_pulse"]["labeling_ode"] = {
        "gene_fwd": f"{int((cb_g['net']>0.05).sum())}/4",
        "gene_mean": round(float(cb_g["net"].mean()), 4),
        "prog_fwd": f"{int((cb_p['net']>0.05).sum())}/4",
        "prog_mean": round(float(cb_p["net"].mean()), 4),
        "circ_gene": round(ev["gene_circ_pct_fwd"], 1),
        "circ_prog": round(ev["prog_circ_pct_fwd"], 1),
    }
    print("[Labeling] FUCCI RPE1 Pulse:", out["fucci_rpe1_pulse"], flush=True)

    # 2. scNT-seq KCl Neurons (exact matched 3,066 cells)
    ad_h = sc.read_h5ad(ROOT / "cache/huang/18_mouse_NeuronGenesis_GSE141851.h5ad")
    ad_4 = sc.read_h5ad(ROOT / "cache/labeling/scnt_neurons_4su.h5ad")
    common = ad_h.obs_names.intersection(ad_4.obs_names)
    out["scnt_neurons"] = {}
    for mode in ("splicing", "labeling"):
        if mode == "splicing":
            ad = ad_h[common].copy()
            ad.var_names_make_unique()
            pv.pp.preprocess(ad, GMT_GEN, mode="splicing", n_top_genes=2000, n_pcs=100)
            m = pv.PathVelo(ad, mode="splicing", seed=0, device=DEV)
        else:
            ad = ad_4[common].copy()
            ad.var_names_make_unique()
            pv.pp.preprocess(ad, GMT_GEN, mode="labeling", n_top_genes=2000, n_pcs=100)
            m = pv.PathVelo(ad, mode="labeling", seed=0, device=DEV)
        m.fit(batch_size=256, seed=0)
        m.annotate()
        st = "Ms" if mode == "splicing" else "Mt"
        cb_g = pv.metrics.cross_boundary_correctness(ad, "cell_type", SCNT_TRANS, state=st, velocity="velocity")
        cb_p = pv.metrics.cross_boundary_correctness(ad, "cell_type", SCNT_TRANS, state="X_pathvelo", velocity="velocity_gp")
        t_num = ad.obs["time"].astype(float).to_numpy()
        df_p = pv.tl.pseudotime(ad, space="program")
        df_g = pv.tl.pseudotime(ad, space="gene", key_added="pt_gene")
        pt_p = df_p["pathvelo_pseudotime"].to_numpy(float)
        pt_g = df_g["pt_gene"].to_numpy(float)
        lab = ad.obs["cell_type"].astype(str).to_numpy()
        aucs = [
            float(mannwhitneyu(pt_p[lab == b], pt_p[lab == a]).statistic / ((lab == a).sum() * (lab == b).sum()))
            for a, b in SCNT_TRANS
        ]
        out["scnt_neurons"][mode] = {
            "gene_mean": round(float(cb_g["net"].mean()), 4),
            "prog_mean": round(float(cb_p["net"].mean()), 4),
            "pt_prog_auc": round(float(np.mean(aucs)), 4),
            "pt_prog_rho": round(float(spearmanr(pt_p, t_num).statistic), 4),
            "pt_gene_rho": round(float(spearmanr(pt_g, t_num).statistic), 4),
        }
    print("[Labeling] scNT-seq Neurons:", out["scnt_neurons"], flush=True)

    # 3. scEU-seq Intestinal Organoids (Pulse_120, batch_key='batch_id')
    org_raw = sc.read_h5ad(ROOT / "cache/labeling/sceu_organoid.h5ad")
    org_p = org_raw[org_raw.obs["treatment_id"].astype(str) == "Pulse_120"].copy()
    true_mp = org_p.obs["monocle_pseudotime"].to_numpy(float)
    neg_gfp = -org_p.obs["log10_gfp"].to_numpy(float)
    out["sceu_organoid"] = {}
    for mode in ("splicing", "labeling_ode"):
        ad = org_p.copy()
        if mode == "splicing":
            pv.pp.preprocess(ad, GMT_GEN, mode="splicing", n_top_genes=2000, n_pcs=100, batch_key="batch_id")
            m = pv.PathVelo(ad, mode="splicing", batch_key="batch_id", seed=0, device=DEV)
        else:
            ad.obs["pulse_min"] = 120.0
            pv.pp.preprocess(ad, GMT_GEN, mode="labeling", n_top_genes=2000, n_pcs=100, batch_key="batch_id")
            m = pv.PathVelo(ad, mode="labeling", batch_key="batch_id", labeling_time_key="pulse_min", seed=0, device=DEV)
        m.fit(batch_size=256, seed=0)
        m.annotate()
        df_p = pv.tl.pseudotime(ad, space="program")
        df_g = pv.tl.pseudotime(ad, space="gene", key_added="pt_gene")
        pt_p = df_p["pathvelo_pseudotime"].to_numpy(float)
        pt_g = df_g["pt_gene"].to_numpy(float)
        ok_m = np.isfinite(true_mp)
        ok_g = np.isfinite(neg_gfp)
        out["sceu_organoid"][mode] = {
            "pt_prog_monocle_rho": round(float(spearmanr(pt_p[ok_m], true_mp[ok_m]).statistic), 4),
            "pt_gene_monocle_rho": round(float(spearmanr(pt_g[ok_m], true_mp[ok_m]).statistic), 4),
            "pt_prog_neg_gfp_rho": round(float(spearmanr(pt_p[ok_g], neg_gfp[ok_g]).statistic), 4),
            "pt_gene_neg_gfp_rho": round(float(spearmanr(pt_g[ok_g], neg_gfp[ok_g]).statistic), 4),
        }
    print("[Labeling] scEU-seq Organoids:", out["sceu_organoid"], flush=True)
    return out


def make_figure(sparse_res: dict, lab_res: dict):
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))
    navy, teal, slate, coral = "#1B365D", "#0D9488", "#94A3B8", "#E11D48"

    # Panel A: Sparse GMT (WikiPathways) rescue
    ax = axes[0]
    cats = ["Pancreas\nGene", "Pancreas\nProg (Ann)", "Pancreas\nVAE R2", "BoneMarrow\nGene", "BoneMarrow\nProg (Ann)", "BoneMarrow\nVAE R2"]
    v0 = [
        sparse_res["pancreas_wiki"]["unann_0"]["gene_mean"],
        sparse_res["pancreas_wiki"]["unann_0"]["ann_mean"],
        sparse_res["pancreas_wiki"]["unann_0"]["r2"],
        sparse_res["bonemarrow_wiki"]["unann_0"]["gene_mean"],
        sparse_res["bonemarrow_wiki"]["unann_0"]["ann_mean"],
        sparse_res["bonemarrow_wiki"]["unann_0"]["r2"],
    ]
    v16 = [
        sparse_res["pancreas_wiki"]["unann_16"]["gene_mean"],
        sparse_res["pancreas_wiki"]["unann_16"]["ann_mean"],
        sparse_res["pancreas_wiki"]["unann_16"]["r2"],
        sparse_res["bonemarrow_wiki"]["unann_16"]["gene_mean"],
        sparse_res["bonemarrow_wiki"]["unann_16"]["ann_mean"],
        sparse_res["bonemarrow_wiki"]["unann_16"]["r2"],
    ]
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax.bar(x - w / 2, v0, w, color=slate, label="v0.13 (n_unannotated=0)")
    b2 = ax.bar(x + w / 2, v16, w, color=navy, label="v0.14 (n_unannotated=16)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.4)
    ax.set_ylim(0, 0.96)
    ax.set_ylabel("Mean CBDir net / Median R2", fontsize=8.5, fontweight="bold")
    ax.set_title("A. Sparse GMT Rescue (WikiPathways)", fontsize=9.8, fontweight="bold", color=navy)
    ax.legend(frameon=False, fontsize=7.8, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22, linestyle="--")

    # Panel B: Metabolic Labelling vs Splicing across 3 real datasets (CBDir & Pseudotime)
    ax = axes[1]
    cats_b = ["FUCCI Pulse\nGene net", "FUCCI Pulse\nProg net", "scNT Neurons\nGene net", "scNT Neurons\nProg net", "scNT Neurons\nHodge rho"]
    sp_b = [
        lab_res["fucci_rpe1_pulse"]["splicing"]["gene_mean"],
        lab_res["fucci_rpe1_pulse"]["splicing"]["prog_mean"],
        lab_res["scnt_neurons"]["splicing"]["gene_mean"],
        lab_res["scnt_neurons"]["splicing"]["prog_mean"],
        lab_res["scnt_neurons"]["splicing"]["pt_prog_rho"],
    ]
    lb_b = [
        lab_res["fucci_rpe1_pulse"]["labeling_ode"]["gene_mean"],
        lab_res["fucci_rpe1_pulse"]["labeling_ode"]["prog_mean"],
        lab_res["scnt_neurons"]["labeling"]["gene_mean"],
        lab_res["scnt_neurons"]["labeling"]["prog_mean"],
        lab_res["scnt_neurons"]["labeling"]["pt_prog_rho"],
    ]
    x = np.arange(len(cats_b))
    b1 = ax.bar(x - w / 2, sp_b, w, color=slate, label="Splicing mode (introns)")
    b2 = ax.bar(x + w / 2, lb_b, w, color=teal, label="v0.14 Labeling mode (new/total)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:+.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats_b, fontsize=7.5)
    ax.set_ylim(0, 0.68)
    ax.set_ylabel("Mean CBDir net / Spearman rho", fontsize=8.5, fontweight="bold")
    ax.set_title("B. Metabolic Labelling: FUCCI & scNT-seq", fontsize=9.8, fontweight="bold", color=navy)
    ax.legend(frameon=False, fontsize=7.8, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22, linestyle="--")

    # Panel C: scEU-seq Intestinal Organoids (Pulse_120, batch_id)
    ax = axes[2]
    cats_c = ["vs Monocle\n(Program)", "vs Monocle\n(Gene)", "vs -Lgr5_GFP\n(Program)", "vs -Lgr5_GFP\n(Gene)"]
    sp_c = [
        lab_res["sceu_organoid"]["splicing"]["pt_prog_monocle_rho"],
        lab_res["sceu_organoid"]["splicing"]["pt_gene_monocle_rho"],
        lab_res["sceu_organoid"]["splicing"]["pt_prog_neg_gfp_rho"],
        lab_res["sceu_organoid"]["splicing"]["pt_gene_neg_gfp_rho"],
    ]
    lb_c = [
        lab_res["sceu_organoid"]["labeling_ode"]["pt_prog_monocle_rho"],
        lab_res["sceu_organoid"]["labeling_ode"]["pt_gene_monocle_rho"],
        lab_res["sceu_organoid"]["labeling_ode"]["pt_prog_neg_gfp_rho"],
        lab_res["sceu_organoid"]["labeling_ode"]["pt_gene_neg_gfp_rho"],
    ]
    x = np.arange(len(cats_c))
    b1 = ax.bar(x - w / 2, sp_c, w, color=slate, label="Splicing [batch_id]")
    b2 = ax.bar(x + w / 2, lb_c, w, color=teal, label="v0.14 Labeling + ODE [batch_id]")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            off = 0.015 if h >= 0 else -0.015
            ax.text(bar.get_x() + bar.get_width() / 2, h + off, f"{h:+.2f}", ha="center", va=va, fontsize=7.2, fontweight="bold")
    ax.axhline(0, color="#334155", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(cats_c, fontsize=7.4)
    ax.set_ylim(-0.32, 0.82)
    ax.set_ylabel("Spearman rho (zero labels)", fontsize=8.5, fontweight="bold")
    ax.set_title("C. scEU-seq Intestinal Organoids (Pulse_120)", fontsize=9.8, fontweight="bold", color=navy)
    ax.legend(frameon=False, fontsize=7.8, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22, linestyle="--")

    fig.suptitle(
        "PathVelo v0.14.0 Validated Upgrades: Opt-in Sparse-GMT Residual Factors & Native Metabolic-Labelling Kinetics",
        fontsize=11.0,
        fontweight="bold",
        color=navy,
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_fig = ROOT / "figures/v014_upgrades_summary.png"
    fig.savefig(out_fig, dpi=200)
    plt.close(fig)
    print(f"Saved {out_fig}", flush=True)


def main():
    print(f"=== LINEAGEVI v{pv.__version__} UPGRADES BENCHMARK ({DEV}) ===", flush=True)
    sparse_res = run_sparse_gmt()
    lab_res = run_labeling_benchmarks()
    summary = {"version": pv.__version__, "sparse_gmt": sparse_res, "metabolic_labeling": lab_res}
    out_json = ROOT / "results/v014_upgrades_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"Saved {out_json}", flush=True)
    make_figure(sparse_res, lab_res)


if __name__ == "__main__":
    main()
