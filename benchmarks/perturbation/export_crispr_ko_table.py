"""Export exact per-KO Zebrafish CRISPR Pigment depletion table (8 s on CPU) for Fig. 7 Panel A."""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

warnings.filterwarnings("ignore")
if hasattr(sp, "csr_array") and not hasattr(sp.csr_array, "getnnz"):
    sp.csr_array.getnnz = sp.csr_array._getnnz

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.common.paths import RESULTS_DIR  # noqa: E402
from benchmarks.perturbation.zebrafish_eval_utils import (  # noqa: E402
    CACHE,
    LINEAGES,
    _compute_cr_depletion,
)

OUT = RESULTS_DIR / "check1_crispr_per_ko.json"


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

    ad_raw = sc.read_h5ad(CACHE / "zebrafish_nc.h5ad")
    term_indices = {
        lin: ad_raw.obs_names[ad_raw.obs["cell_type"].astype(str) == lin].tolist()
        for lin in LINEAGES
    }
    lz = np.load(CACHE / "lvi_zebrafish_outputs.npz", allow_pickle=True)
    lvi_obs = ad_raw.obs.loc[list(lz["obs_names"])].copy()
    lvi_pca = lz["X_pca"]

    pvels_gp = {k.split("__", 1)[1]: lz[k] for k in lz.files if k.startswith("pprogc_vgp__")}
    df_gp = _compute_cr_depletion(lz["base_z"], lz["base_vgp"], pvels_gp, lvi_obs, lvi_pca, term_indices)
    pvels_vt = {k.split("__", 1)[1]: lz[k] for k in lz.files if k.startswith("pprogc_vtot__")}
    df_vt = _compute_cr_depletion(lz["Ms"], lz["base_vtot"], pvels_vt, lvi_obs, lvi_pca, term_indices)

    mg = df_gp[df_gp["lineage"] == "Pigment"].merge(
        gt_df[gt_df["lineage"] == "Pigment"], on=["sgRNA_group", "lineage"]
    ).merge(
        df_vt[df_vt["lineage"] == "Pigment"][["sgRNA_group", "depletion_score"]].rename(
            columns={"depletion_score": "depletion_vtot"}
        ),
        on="sgRNA_group",
    )
    records = []
    for _, r in mg.sort_values("log2fc").iterrows():
        grp = str(r["sgRNA_group"])
        records.append({
            "sgRNA_group": grp,
            "exp_neg_log2fc": round(float(-r["log2fc"]), 4),
            "lvi_gp_depletion": round(float(r["depletion_score"]), 4),
            "lvi_vtot_depletion": round(float(r["depletion_vtot"]), 4),
            "is_mitf_tfe": any(k in grp for k in ("mitfa", "tfec", "tfeb")),
            "n_cells": int(r["n_cells"]),
        })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"pigment_per_ko": records}, indent=2))
    print(f"Saved {len(records)} Pigment KO records to {OUT}", flush=True)
    for rec in records[:8]:
        print(" ", rec, flush=True)


if __name__ == "__main__":
    main()
