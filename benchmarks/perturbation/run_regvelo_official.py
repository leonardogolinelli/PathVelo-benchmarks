"""Run RegVelo 1.0 using its exact official zebrafish neural crest tutorial settings
(`set_prior_grn`, `rgv.pp.filter_genes`, `preprocess_data(filter_on_r2=False)`,
`REGVELOVI(ad, W=skeleton.T, regulators=TF_list, soft_constraint=False)`) and evaluate
through the exact same CellRank GPCCA CRISPR depletion benchmark as Check 1.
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
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import regvelo as rgv
import scanpy as sc
import scipy.sparse as sp
import scvelo as scv
import scvi
import torch
from regvelo import REGVELOVI

from benchmarks.perturbation.zebrafish_eval_utils import LINEAGES, _compute_cr_depletion, _eval_against_crispr

warnings.filterwarnings("ignore")
scv.settings.verbosity = 0
scvi.settings.verbosity = 40
if hasattr(sp, "csr_array") and not hasattr(sp.csr_array, "getnnz"):
    sp.csr_array.getnnz = sp.csr_array._getnnz

ROOT = _BENCH_ROOT
CACHE = ROOT / "cache/regvelo_perturb"
OUT_JSON = ROOT / "results/check1_regvelo_vs_lvi_perturb.json"


def main():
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

    meta_groups = json.loads((CACHE / "lvi_zebrafish_groups.json").read_text())
    ad = sc.read_h5ad(CACHE / "zebrafish_nc.h5ad")
    grn = pd.read_csv(CACHE / "zebrafish_grn.csv", index_col=0)
    term_indices = {
        lin: ad.obs_names[ad.obs["cell_type"].astype(str) == lin].tolist()
        for lin in LINEAGES
    }

    t0 = time.time()
    scvi.settings.seed = 0
    np.random.seed(0)
    torch.manual_seed(0)

    # Exact official RegVelo zebrafish tutorial preprocessing
    sc.pp.neighbors(ad, n_neighbors=30, n_pcs=50)
    scv.pp.moments(ad, n_pcs=None, n_neighbors=None)
    ad = rgv.pp.set_prior_grn(ad, grn.T)
    ad = rgv.pp.filter_genes(ad)
    ad = rgv.pp.preprocess_data(ad, spliced_layer="Ms", unspliced_layer="Mu", filter_on_r2=False)
    ad.uns["skeleton"] = ad.uns["skeleton"].loc[ad.var_names, ad.var_names]
    W = torch.tensor(ad.uns["skeleton"].T.to_numpy(), dtype=torch.float32)
    tfs = list(ad.var_names[ad.var["is_tf"]])
    print(f"Official RegVelo zebrafish: {ad.shape}, n_tfs={len(tfs)}, W nnz={int((W != 0).sum())}", flush=True)

    REGVELOVI.setup_anndata(ad, spliced_layer="Ms", unspliced_layer="Mu")
    vae = REGVELOVI(ad, W=W, regulators=tfs, soft_constraint=False)
    vae.train(accelerator="gpu" if torch.cuda.is_available() else "cpu", enable_progress_bar=False)
    rt = time.time() - t0
    print(f"Official RegVelo (hard GRN, regulators=TF_list) trained in {rt:.1f}s", flush=True)

    base_vel = np.asarray(vae.get_velocity(n_samples=25, return_numpy=True), dtype=np.float32)
    state = np.asarray(ad.layers["Ms"], dtype=np.float32)
    pca = np.asarray(ad.obsm["X_pca"], dtype=np.float32)

    orig_w = vae.module.v_encoder.fc1.weight.detach().clone()
    pvels = {}
    vnames = list(ad.var_names)
    for grp, info in meta_groups.items():
        present = [t for t in info["tfs"] if t in vnames]
        if not present:
            continue
        pw = orig_w.clone()
        for tf in present:
            c_idx = vnames.index(tf)
            rmask = pw[:, c_idx].abs() > 1e-3
            pw[rmask, c_idx] = 0.0
        vae.module.v_encoder.fc1.weight.data = pw
        pvels[grp] = np.asarray(vae.get_velocity(n_samples=25, return_numpy=True), dtype=np.float32)
    vae.module.v_encoder.fc1.weight.data = orig_w

    df_rgv = _compute_cr_depletion(state, base_vel, pvels, ad.obs, pca, term_indices)
    res_off = _eval_against_crispr(df_rgv, gt_df, "regvelo_official_hard_grn")
    res_off["runtime_s"] = round(rt, 1)

    cur = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
    cur["regvelo_official_hard_grn"] = res_off
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(cur, indent=2))
    print(f"Updated {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
