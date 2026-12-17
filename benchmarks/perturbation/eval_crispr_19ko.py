"""Standalone reproducible script generating results/check1_crispr_19ko_common.json.

Evaluates ALL 7 PathVelo zebrafish neural crest perturbation variants through the
identical CellRank VelocityKernel + GPCCA fate-depletion pipeline (velobench-rgv env)
on BOTH:
  - all_20: all 20 CRISPR TF knockouts in zebrafish_perturb.h5ad
  - common_19: the exact 19 shared KOs scored by official RegVelo 1.0 (excluding 'etv2')
with 2,000-resample KO-level bootstrap 95% confidence intervals.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
from benchmarks.common.paths import BENCH_ROOT as _BENCH_ROOT, SCRATCH_DIR as _SCRATCH_DIR  # noqa: E402

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from benchmarks.perturbation.zebrafish_eval_utils import CACHE, LINEAGES, ROOT, _compute_cr_depletion

OUT = ROOT / "results/check1_crispr_19ko_common.json"


def _eval_subset(pred_df: pd.DataFrame, gt_df: pd.DataFrame, kos: set[str], n_boot: int = 2000) -> dict:
    m = pred_df.merge(gt_df, on=["sgRNA_group", "lineage"], how="inner")
    m = m[m["sgRNA_group"].isin(kos)].copy()
    y_cont = -m["log2fc"].to_numpy(float)
    s_pred = m["depletion_score"].to_numpy(float)
    ok = np.isfinite(y_cont) & np.isfinite(s_pred)
    rho_all = float(spearmanr(s_pred[ok], y_cont[ok]).statistic)

    mask_bin = ok & ((m["log2fc"].to_numpy(float) < -0.5) | (m["log2fc"].to_numpy(float) > -0.2))
    y_bin = (m["log2fc"].to_numpy(float)[mask_bin] < -0.5).astype(int)
    auroc_all = float(roc_auc_score(y_bin, s_pred[mask_bin])) if len(np.unique(y_bin)) == 2 else float("nan")

    mp = m[m["lineage"] == "Pigment"].reset_index(drop=True)
    yp = -mp["log2fc"].to_numpy(float)
    sp_p = mp["depletion_score"].to_numpy(float)
    rho_pig = float(spearmanr(sp_p, yp).statistic) if np.std(sp_p) > 1e-12 else 0.0
    y_pig_bin = (mp["log2fc"].to_numpy(float) <= -0.45).astype(int)
    auroc_pig = float(roc_auc_score(y_pig_bin, sp_p)) if len(np.unique(y_pig_bin)) == 2 else float("nan")
    is_mitf = mp["sgRNA_group"].apply(lambda g: any(k in g for k in ("mitfa", "tfec", "tfeb"))).astype(int).to_numpy()
    auroc_mitf = float(roc_auc_score(is_mitf, sp_p)) if len(np.unique(is_mitf)) == 2 else float("nan")

    rng = np.random.default_rng(0)
    b_rhos, b_mitf = [], []
    n_p = len(mp)
    for _ in range(n_boot):
        idx = rng.integers(0, n_p, size=n_p)
        if np.std(sp_p[idx]) > 1e-12 and np.std(yp[idx]) > 1e-12:
            b_rhos.append(float(spearmanr(sp_p[idx], yp[idx]).statistic))
        if len(np.unique(is_mitf[idx])) == 2:
            b_mitf.append(float(roc_auc_score(is_mitf[idx], sp_p[idx])))

    per_lin = {}
    for lin in LINEAGES:
        ml = m[m["lineage"] == lin]
        per_lin[lin] = round(float(spearmanr(ml["depletion_score"], -ml["log2fc"]).statistic), 3) if len(ml) >= 5 else None

    return {
        "n_ko": int(mp["sgRNA_group"].nunique()),
        "pooled_spearman": round(rho_all, 4),
        "pooled_auroc": round(auroc_all, 4),
        "pigment_spearman": round(rho_pig, 4),
        "pigment_auroc": round(auroc_pig, 4),
        "pigment_mitf_tfe_auroc": round(auroc_mitf, 4),
        "per_lineage_spearman": per_lin,
        "pigment_rho_ci95": [round(float(np.percentile(b_rhos, 2.5)), 3), round(float(np.percentile(b_rhos, 97.5)), 3)],
        "mitf_auroc_ci95": [round(float(np.percentile(b_mitf, 2.5)), 3), round(float(np.percentile(b_mitf, 97.5)), 3)],
    }


def main():
    ad_raw = sc.read_h5ad(CACHE / "zebrafish_nc.h5ad")
    ad_pert = sc.read_h5ad(CACHE / "zebrafish_perturb.h5ad")
    # Recompute empirical Perturb-seq log2FC per (sgRNA_group, lineage) identically to
    # benchmarks/perturbation/zebrafish_eval_utils.py (merge Pigment_1 / Pigment_gch2_high -> Pigment,
    # pool 'control' + 'negative' controls, +1e-4 pseudocount).
    po = ad_pert.obs.copy()
    po["lineage"] = po["cell_anno"].astype(str).replace(
        {"Pigment_1": "Pigment", "Pigment_gch2_high": "Pigment"}
    )
    ctrl = po[po["sgRNA_group"].isin(["control", "negative"])]
    ctrl_frac = ctrl["lineage"].value_counts(normalize=True)
    gt_rows = []
    for grp, sub in po.groupby("sgRNA_group", observed=False):
        if grp in ("control", "negative", "multiplet"):
            continue
        f = sub["lineage"].value_counts(normalize=True)
        for lin in LINEAGES:
            lfc = float(np.log2((f.get(lin, 0.0) + 1e-4) / (ctrl_frac.get(lin, 0.0) + 1e-4)))
            gt_rows.append({"sgRNA_group": str(grp), "lineage": lin, "log2fc": lfc})
    gt_df = pd.DataFrame(gt_rows)

    term_indices = {lin: ad_raw.obs_names[ad_raw.obs["cell_type"].astype(str) == lin].tolist() for lin in LINEAGES}
    lz = np.load(CACHE / "lvi_zebrafish_outputs.npz", allow_pickle=True)
    lvi_obs = ad_raw.obs.loc[list(lz["obs_names"])].copy()
    lvi_pca = lz["X_pca"]

    all20_kos = sorted(set(gt_df["sgRNA_group"]) & {k.split("__", 1)[1] for k in lz.files if k.startswith("pprogc_vgp__")})
    common19_kos = [k for k in all20_kos if k != "etv2"]

    variants = [
        ("pathvelo_perturb_genes_vs", "base_vs", "Ms", "pgene_vs__"),
        ("pathvelo_perturb_genes_vtot", "base_vtot", "Ms", "pgene_vtot__"),
        ("pathvelo_perturb_prog_zero_vs", "base_vs", "Ms", "pprog0_vs__"),
        ("pathvelo_perturb_prog_clamp_vs", "base_vs", "Ms", "pprogc_vs__"),
        ("pathvelo_perturb_prog_clamp_vtot", "base_vtot", "Ms", "pprogc_vtot__"),
        ("pathvelo_perturb_prog_clamp_vs1step", "base_vs", "Ms", "pprogc_vs1step__"),
        ("pathvelo_perturb_prog_clamp_gp", "base_vgp", "base_z", "pprogc_vgp__"),
    ]
    out = {"common_19_kos": common19_kos, "dropped_ko_by_regvelo": ["etv2"], "all_20": {}, "common_19": {}}
    for vname, bvel_k, bstate_k, pref in variants:
        pvels = {k.split("__", 1)[1]: lz[k] for k in lz.files if k.startswith(pref)}
        df_dep = _compute_cr_depletion(lz[bstate_k], lz[bvel_k], pvels, lvi_obs, lvi_pca, term_indices)
        out["all_20"][vname] = _eval_subset(df_dep, gt_df, set(all20_kos))
        out["common_19"][vname] = _eval_subset(df_dep, gt_df, set(common19_kos))
        print(f"{vname:<36} 19-KO pig_rho={out['common_19'][vname]['pigment_spearman']:+.3f} mitf={out['common_19'][vname]['pigment_mitf_tfe_auroc']:.3f}", flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    print(f"Saved {OUT}", flush=True)


if __name__ == "__main__":
    main()
