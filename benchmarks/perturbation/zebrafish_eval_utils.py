"""Check 1 (Part B — `velobench-rgv` env): Fit official RegVelo 1.0 (WITH prior `zebrafish_grn`)
on `zebrafish_nc` (697 cells), simulate all 20 CRISPR TF knockouts via `in_silico_block_simulation`,
and evaluate BOTH RegVelo 1.0 and all PathVelo perturbation variants through the EXACT SAME
CellRank GPCCA `depletion_score` pipeline against the 12,393-cell experimental CRISPR Perturb-seq
ground truth (`zebrafish_perturb.h5ad`).
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
from benchmarks.common.paths import BENCH_ROOT as _BENCH_ROOT, SCRATCH_DIR as _SCRATCH_DIR  # noqa: E402

import json
import time
import warnings
from pathlib import Path

import cellrank as cr
import numpy as np
import pandas as pd
import regvelo as rgv
import scanpy as sc
import scipy.sparse as sp
import scvelo as scv
import scvi
import torch
from regvelo import REGVELOVI
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
scv.settings.verbosity = 0
scvi.settings.verbosity = 40
if hasattr(sp, "csr_array") and not hasattr(sp.csr_array, "getnnz"):
    sp.csr_array.getnnz = sp.csr_array._getnnz

ROOT = _BENCH_ROOT
CACHE = ROOT / "cache/regvelo_perturb"
OUT_JSON = ROOT / "results/check1_regvelo_vs_lvi_perturb.json"

LINEAGES = ["Pigment", "mNC_head_mesenchymal", "mNC_arch1", "mNC_arch2", "mNC_vagal", "mNC_hox34"]


def _compute_cr_depletion(
    base_state: np.ndarray,
    base_vel: np.ndarray,
    pert_vels: dict[str, np.ndarray],
    obs_df: pd.DataFrame,
    pca_rep: np.ndarray,
    term_indices: dict[str, list[str]],
) -> pd.DataFrame:
    """Identical CellRank VelocityKernel + GPCCA fate-probability depletion test for any model."""
    def _fate_probs(vel: np.ndarray) -> pd.DataFrame:
        ok = np.isfinite(vel).all(0) & np.isfinite(base_state).all(0) & (np.abs(vel).sum(0) > 0)
        Xs = np.asarray(base_state[:, ok], np.float32)
        Vs = np.asarray(vel[:, ok], np.float32)
        ad = sc.AnnData(X=Xs, obs=obs_df.copy())
        ad.layers["Ms"] = Xs
        ad.layers["velocity"] = Vs
        ad.obsm["X_pca"] = pca_rep
        sc.pp.neighbors(ad, use_rep="X_pca", n_neighbors=20)
        vk = cr.kernels.VelocityKernel(ad, xkey="Ms", vkey="velocity").compute_transition_matrix()
        ck = cr.kernels.ConnectivityKernel(ad).compute_transition_matrix()
        comb = 0.8 * vk + 0.2 * ck
        est = cr.estimators.GPCCA(comb)
        est.set_terminal_states(term_indices)
        est.compute_fate_probabilities(solver="direct")
        df = pd.DataFrame(
            np.asarray(est.fate_probabilities),
            index=ad.obs_names,
            columns=list(est.fate_probabilities.names),
        )[LINEAGES]
        return df

    p_raw = _fate_probs(base_vel)
    rows = []
    for grp, pvel in pert_vels.items():
        p_pert = _fate_probs(pvel)
        stats = rgv.metrics.abundance_test(prob_raw=p_raw, prob_pert=p_pert, method="likelihood")
        # Note: in abundance_test, y=1 is raw and y=0 is pert, so roc_auc_score(y, pred) > 0.5
        # means P_raw > P_pert (i.e. DEPLETION of that lineage under KO!).
        # Higher depletion_auc = stronger predicted depletion!
        for lin in LINEAGES:
            auc = float(stats.loc[lin, "coefficient"])
            rows.append({
                "sgRNA_group": grp,
                "lineage": lin,
                "depletion_auc": auc,
                "depletion_score": 2.0 * (auc - 0.5),  # >0 = depleted, <0 = enriched
                "mean_delta": float(p_raw[lin].mean() - p_pert[lin].mean()),
            })
    return pd.DataFrame(rows)


def _eval_against_crispr(pred_df: pd.DataFrame, gt_df: pd.DataFrame, label: str) -> dict:
    m = pred_df.merge(gt_df, on=["sgRNA_group", "lineage"], how="inner")
    # Experimental depletion = -log2FC (higher = more depleted in real CRISPR KO)
    y_cont = -m["log2fc"].to_numpy(float)
    s_pred = m["depletion_score"].to_numpy(float)
    ok = np.isfinite(y_cont) & np.isfinite(s_pred)
    rho_all = float(spearmanr(s_pred[ok], y_cont[ok]).statistic)

    # Binary AUROC: strongly depleted (log2fc < -0.5) vs non-depleted (log2fc > -0.2)
    mask_bin = ok & ((m["log2fc"].to_numpy(float) < -0.5) | (m["log2fc"].to_numpy(float) > -0.2))
    y_bin = (m["log2fc"].to_numpy(float)[mask_bin] < -0.5).astype(int)
    auroc_all = float(roc_auc_score(y_bin, s_pred[mask_bin])) if len(np.unique(y_bin)) == 2 else np.nan

    # Pigment-specific ranking across all KOs (RegVelo's headline zebrafish neural crest showcase!)
    mp = m[m["lineage"] == "Pigment"]
    yp = -mp["log2fc"].to_numpy(float)
    sp_p = mp["depletion_score"].to_numpy(float)
    rho_pig = float(spearmanr(sp_p, yp).statistic) if np.std(sp_p) > 1e-12 else 0.0
    # True pigment drivers (log2fc <= -0.45: tfec, mitfa_tfec, mitfa_tfec_tfeb, tfec_mitfa_bhlhe40, mitfa, erf, elk3)
    y_pig_bin = (mp["log2fc"].to_numpy(float) <= -0.45).astype(int)
    auroc_pig = float(roc_auc_score(y_pig_bin, sp_p)) if len(np.unique(y_pig_bin)) == 2 else np.nan
    # Strictly MITF/TFE family vs non-MITF/TFE KOs on Pigment!
    is_mitf = mp["sgRNA_group"].apply(lambda g: any(k in g for k in ("mitfa", "tfec", "tfeb"))).astype(int).to_numpy()
    auroc_mitf = float(roc_auc_score(is_mitf, sp_p)) if len(np.unique(is_mitf)) == 2 else np.nan

    # Per-lineage Spearman rho
    per_lin = {}
    for lin in LINEAGES:
        ml = m[m["lineage"] == lin]
        if len(ml) >= 5 and np.std(ml["depletion_score"]) > 1e-12:
            per_lin[lin] = round(float(spearmanr(ml["depletion_score"], -ml["log2fc"]).statistic), 3)
        else:
            per_lin[lin] = 0.0

    print(
        f"  {label:32s}: pooled_rho={rho_all:+.3f}  pooled_AUROC={auroc_all:.3f} | "
        f"Pigment rho={rho_pig:+.3f}  AUROC={auroc_pig:.3f}  MITF/TFE_AUROC={auroc_mitf:.3f} | n_KO={m['sgRNA_group'].nunique()}",
        flush=True,
    )
    return {
        "n_ko": int(m["sgRNA_group"].nunique()),
        "pooled_spearman": round(rho_all, 4),
        "pooled_auroc": round(auroc_all, 4),
        "pigment_spearman": round(rho_pig, 4),
        "pigment_auroc": round(auroc_pig, 4),
        "pigment_mitf_tfe_auroc": round(auroc_mitf, 4),
        "per_lineage_spearman": per_lin,
    }


def main():
    # 1. Build experimental CRISPR ground-truth table from zebrafish_perturb.h5ad
    pert = sc.read_h5ad(CACHE / "zebrafish_perturb.h5ad")
    po = pert.obs.copy()
    po["lineage"] = po["cell_anno"].astype(str).replace({"Pigment_1": "Pigment", "Pigment_gch2_high": "Pigment"})
    ctrl = po[po["sgRNA_group"].isin(["control", "negative"])]
    ctrl_frac = ctrl["lineage"].value_counts(normalize=True)
    gt_rows = []
    for grp, sub in po.groupby("sgRNA_group", observed=False):
        if grp in ("control", "negative", "multiplet"):
            continue
        f = sub["lineage"].value_counts(normalize=True)
        for lin in LINEAGES:
            lfc = float(np.log2((f.get(lin, 0.0) + 1e-4) / (ctrl_frac.get(lin, 0.0) + 1e-4)))
            gt_rows.append({"sgRNA_group": str(grp), "lineage": lin, "log2fc": lfc, "n_cells": int(len(sub))})
    gt_df = pd.DataFrame(gt_rows)

    # 2. Load PathVelo outputs & exact baseline terminal-state cell indices from zebrafish_nc
    ad_raw = sc.read_h5ad(CACHE / "zebrafish_nc.h5ad")
    term_indices = {
        lin: ad_raw.obs_names[ad_raw.obs["cell_type"].astype(str) == lin].tolist()
        for lin in LINEAGES
    }
    print("Terminal state cell counts in zebrafish_nc:", {k: len(v) for k, v in term_indices.items()}, flush=True)

    lz = np.load(CACHE / "lvi_zebrafish_outputs.npz", allow_pickle=True)
    meta_groups = json.loads((CACHE / "lvi_zebrafish_groups.json").read_text())
    lvi_obs = ad_raw.obs.loc[list(lz["obs_names"])].copy()
    lvi_pca = lz["X_pca"]

    results = {"lvi_stage_rho": float(lz["base_stage_rho"])}
    print("\n=== Evaluating PathVelo perturbation variants (exact CellRank GPCCA depletion) ===", flush=True)
    variants = [
        ("lvi_perturb_genes_vs", "base_vs", "Ms", "pgene_vs__"),
        ("lvi_perturb_genes_vtot", "base_vtot", "Ms", "pgene_vtot__"),
        ("lvi_perturb_prog_zero_vs", "base_vs", "Ms", "pprog0_vs__"),
        ("lvi_perturb_prog_clamp_vs", "base_vs", "Ms", "pprogc_vs__"),
        ("lvi_perturb_prog_clamp_vtot", "base_vtot", "Ms", "pprogc_vtot__"),
        ("lvi_perturb_prog_clamp_vs1step", "base_vs", "Ms", "pprogc_vs1step__"),
        ("lvi_perturb_prog_clamp_gp", "base_vgp", "base_z", "pprogc_vgp__"),
    ]
    for vname, bvel_k, bstate_k, pref in variants:
        pvels = {k.split("__", 1)[1]: lz[k] for k in lz.files if k.startswith(pref)}
        if not pvels:
            continue
        df_dep = _compute_cr_depletion(lz[bstate_k], lz[bvel_k], pvels, lvi_obs, lvi_pca, term_indices)
        results[vname] = _eval_against_crispr(df_dep, gt_df, vname)

    # 3. Fit official RegVelo 1.0 WITH the zebrafish_grn prior W!
    print("\n=== Fitting official RegVelo 1.0 WITH zebrafish_grn prior W ===", flush=True)
    t0 = time.time()
    scvi.settings.seed = 0
    np.random.seed(0)
    torch.manual_seed(0)

    ad_rgv = ad_raw.copy()
    grn = pd.read_csv(CACHE / "zebrafish_grn.csv", index_col=0)
    scv.pp.filter_genes(ad_rgv, min_shared_counts=10)
    scv.pp.normalize_per_cell(ad_rgv)
    sc.pp.log1p(ad_rgv)
    sc.pp.highly_variable_genes(ad_rgv, n_top_genes=min(2000, ad_rgv.n_vars))
    # Keep HVGs union all TFs in grn so no CRISPR TF gets dropped!
    tfs_in_grn = set(grn.index[(grn.to_numpy() != 0).sum(1) > 0])
    keep = ad_rgv.var["highly_variable"].to_numpy() | ad_rgv.var_names.isin(tfs_in_grn)
    ad_rgv = ad_rgv[:, keep].copy()
    sc.pp.pca(ad_rgv, n_comps=30)
    sc.pp.neighbors(ad_rgv, n_pcs=30, n_neighbors=20)
    scv.pp.moments(ad_rgv, n_pcs=None, n_neighbors=None)
    ad_rgv = rgv.pp.set_prior_grn(ad_rgv, grn.T, keep_dim=True, cor_filter=True)
    # Keep filter_on_r2=False so all 20/20 CRISPR TFs (which are often lowly expressed) remain in RegVelo!
    ad_rgv = rgv.pp.preprocess_data(ad_rgv, spliced_layer="Ms", unspliced_layer="Mu", filter_on_r2=False)
    ad_rgv.uns["skeleton"] = ad_rgv.uns["skeleton"].loc[ad_rgv.var_names, ad_rgv.var_names]
    W = torch.tensor(ad_rgv.uns["skeleton"].T.to_numpy(), dtype=torch.float32)
    print(f"RegVelo preprocessed: {ad_rgv.n_obs} x {ad_rgv.n_vars}, prior W shape={tuple(W.shape)}, nnz={int((W != 0).sum())}", flush=True)

    REGVELOVI.setup_anndata(ad_rgv, spliced_layer="Ms", unspliced_layer="Mu")
    vae = REGVELOVI(ad_rgv, W=W, soft_constraint=True)
    vae.train(accelerator="gpu" if torch.cuda.is_available() else "cpu", enable_progress_bar=False)
    rgv_rt = time.time() - t0
    print(f"RegVelo 1.0 (prior GRN) trained in {rgv_rt:.1f}s", flush=True)

    rgv_base_vel = np.asarray(vae.get_velocity(n_samples=25, return_numpy=True), dtype=np.float32)
    rgv_state = np.asarray(ad_rgv.layers["Ms"], dtype=np.float32)
    rgv_pca = np.asarray(ad_rgv.obsm["X_pca"], dtype=np.float32)

    # Simulate exact in_silico_block_simulation for every CRISPR KO group!
    orig_w = vae.module.v_encoder.fc1.weight.detach().clone()
    rgv_pvels = {}
    vnames = list(ad_rgv.var_names)
    for grp, info in meta_groups.items():
        tfs = [t for t in info["tfs"] if t in vnames]
        if not tfs:
            continue
        pw = orig_w.clone()
        for tf in tfs:
            c_idx = vnames.index(tf)
            rmask = pw[:, c_idx].abs() > 1e-3
            pw[rmask, c_idx] = 0.0
        vae.module.v_encoder.fc1.weight.data = pw
        rgv_pvels[grp] = np.asarray(vae.get_velocity(n_samples=25, return_numpy=True), dtype=np.float32)
    vae.module.v_encoder.fc1.weight.data = orig_w

    df_rgv = _compute_cr_depletion(rgv_state, rgv_base_vel, rgv_pvels, ad_rgv.obs, rgv_pca, term_indices)
    results["regvelo_prior_grn"] = _eval_against_crispr(df_rgv, gt_df, "regvelo_prior_grn")
    results["regvelo_runtime_s"] = round(rgv_rt, 1)

    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
