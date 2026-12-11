"""CPU-only fixed-Hodge (B5) rescoring of:
  1. All 5 saved 89,267-cell mouse gastrulation atlas .npz runs
     (PathVelo gene/pinv/jvp, veloVI, scVelo stochastic) on the unified 29-edge evaluator.
  2. Standalone Table S5 (pv.tl.pseudotime) rows on saved PathVelo .npz outputs so
     every non-PBMC row reports post-B5 antisymmetric R^2_grad and fixed Hodge AUCs.

Outputs:
  results/baselines/atlas89k_fixed_hodge.json
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
from benchmarks.common.paths import BENCH_ROOT as _BENCH_ROOT, SCRATCH_DIR as _SCRATCH_DIR  # noqa: E402

import gc
import json
import sys
import time
from pathlib import Path

import anndata as ad_mod
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

from benchmarks.common import eval_common
import pathvelo as pv

ROOT = _BENCH_ROOT
RES = ROOT / "results/baselines"
OUT = RES / "atlas89k_fixed_hodge.json"


def _rescore_atlas_fixed_hodge() -> dict:
    t0 = time.time()
    print("Loading gastrulation_atlas (89,267 cells)...", flush=True)
    ds = eval_common.load_raw_stage1("gastrulation_atlas")
    ds["adata"] = None  # free raw counts after ref_knn/ref_pca are built
    methods = [
        ("lineagevi_gene", "gene"),
        ("lineagevi_pinv", "program"),
        ("lineagevi_jvp", "program"),
        ("velovi", "gene"),
        ("scvelo_stochastic", "gene"),
    ]
    out = {}
    for m, sp_lbl in methods:
        npz_path = RES / "gastrulation_atlas" / f"{m}_seed0.npz"
        if not npz_path.exists():
            continue
        t1 = time.time()
        z = np.load(npz_path, allow_pickle=True)
        res = eval_common.evaluate_velocity(
            ds,
            z["state"],
            z["velocity"],
            space_label=sp_lbl,
        )
        # Drop large per_trans for compact summary, keep exact metrics
        out[m] = {
            "n_trans": res["n_trans"],
            "fwd": res["fwd"],
            "bwd": res["bwd"],
            "net_mean": res["net_mean"],
            "cbdir_mean": res["cbdir_mean"],
            "icvcoh": res["icvcoh"],
            "pt_fwd": res.get("pt_fwd"),
            "pt_auc": res.get("pt_auc"),
            "pt_spearman": res.get("pt_spearman"),
            "root50_purity": res.get("root50_purity"),
            "hodge_r2_grad": res.get("hodge_r2_grad"),
            "rescore_s": round(time.time() - t1, 1),
        }
        del z, res
        gc.collect()
        print(
            f"  [atlas] {m:<20} fwd={out[m]['fwd']}/{out[m]['n_trans']} net={out[m]['net_mean']:+.4f} "
            f"pt_auc={out[m]['pt_auc']} rho={out[m]['pt_spearman']} "
            f"r50={out[m]['root50_purity']} r2g={out[m]['hodge_r2_grad']} ({out[m]['rescore_s']}s)",
            flush=True,
        )
    out["_total_s"] = round(time.time() - t0, 1)
    return out, ds


def _rescore_table_s5_native(atlas_ds: dict | None = None) -> dict:
    """Rescore Table S5 datasets using native pv.tl.pseudotime (own program/gene kNN, fixed B5)."""
    specs = [
        ("pancreas", "lineagevi_pinv", "program"),
        ("erythroid_full", "lineagevi_pinv", "program"),
        ("bonemarrow", "lineagevi_pinv", "program"),
        ("retina", "lineagevi_pinv", "program"),
        ("gastrulation_e75", "lineagevi_pinv", "program"),
        ("forebrain", "lineagevi_pinv", "program"),
        ("scnt_neurons", "lineagevi_pinv", "program"),
        ("rpe_phase", "lineagevi_pinv", "program"),
        ("pbmc68k_ctrl", "lineagevi_gene", "gene"),
        ("gastrulation_atlas", "lineagevi_pinv", "program"),
        ("gastrulation_atlas", "lineagevi_gene", "gene"),
    ]
    out = {}
    for dname, m, space in specs:
        key = f"{dname}__{space}"
        if dname == "gastrulation_atlas" and atlas_ds is not None:
            ds = atlas_ds
        else:
            ds = eval_common.load_raw_stage1(dname)
            if dname == "gastrulation_atlas":
                ds["adata"] = None
        z = np.load(RES / dname / f"{m}_seed0.npz", allow_pickle=True)
        X = np.asarray(z["state"], np.float32)
        V = np.asarray(z["velocity"], np.float32)
        del z
        valid = np.isfinite(V).all(0) & (np.abs(V).sum(0) > 0)
        Xv, Vv = X[:, valid], V[:, valid]
        del X, V
        labels = ds["labels"]
        tmp = ad_mod.AnnData(
            X=Xv,
            obs=pd.DataFrame({"label": labels}),
            layers={"Ms": Xv, "velocity": Vv},
            obsm={"X_pathvelo": Xv, "velocity_gp": Vv},
        )
        t0 = time.time()
        if space == "program":
            df = pv.tl.pseudotime(tmp, space="program", n_neighbors=30)
        else:
            tmp.obsm["X_pca"] = ds["ref_pca"]
            df = pv.tl.pseudotime(tmp, space="gene", n_neighbors=30)
        dt = round(time.time() - t0, 2)
        meta = tmp.uns["pathvelo_pseudotime"]
        pt = df["pathvelo_pseudotime"].to_numpy(float)
        pr = df["root_prob"].to_numpy(float)
        del tmp, Xv, Vv
        gc.collect()
        row = {
            "runtime_s": dt,
            "r2_grad": round(float(meta["gradient_fraction"]), 3),
        }
        if ds["kind"] != "control":
            aucs, pf = [], 0
            for a, b in ds["transitions"]:
                ta, tb = pt[labels == a], pt[labels == b]
                if len(ta) and len(tb):
                    aucs.append(float(mannwhitneyu(tb, ta).statistic / (len(ta) * len(tb))))
                    if np.median(tb) > np.median(ta):
                        pf += 1
            row["pt_fwd"] = f"{pf}/{len(aucs)}"
            row["pt_auc"] = round(float(np.mean(aucs)), 3) if aucs else None
            if ds["true_num"] is not None:
                ok = np.isfinite(ds["true_num"]) & np.isfinite(pt)
                row["pt_spearman"] = round(float(spearmanr(pt[ok], ds["true_num"][ok]).statistic), 3)
            if ds["true_roots"]:
                top50 = np.argsort(-pr)[:50]
                row["root50_purity"] = round(
                    float(np.mean([labels[i] in ds["true_roots"] for i in top50])) * 100.0, 1
                )
        out[key] = row
        print(f"  [Table S5] {key:<28} {row}", flush=True)
    return out


def _rescore_forebrain_pinned_fixed_hodge() -> dict:
    """Rescore pinned-root forebrain (root_groupby='cell_type', root_group='Radial glia') under fixed B5."""
    ds = eval_common.load_raw_stage1("forebrain")
    labels = ds["labels"]
    omap = {"Radial glia": 0, "Neuroblast": 1, "Immature neuron": 2, "Neuron": 3}
    true_num = np.array([omap.get(str(x), np.nan) for x in labels], float)
    out = {}
    for space, m in (("program", "lineagevi_pinv"), ("gene", "lineagevi_gene")):
        z = np.load(RES / "forebrain" / f"{m}_seed0.npz", allow_pickle=True)
        X = np.asarray(z["state"], np.float32)
        V = np.asarray(z["velocity"], np.float32)
        valid = np.isfinite(V).all(0) & (np.abs(V).sum(0) > 0)
        Xv, Vv = X[:, valid], V[:, valid]
        tmp = ad_mod.AnnData(
            X=Xv,
            obs=pd.DataFrame({"cell_type": labels}),
            layers={"Ms": Xv, "velocity": Vv},
            obsm={"X_pathvelo": Xv, "velocity_gp": Vv},
        )
        if space == "gene":
            tmp.obsm["X_pca"] = ds["ref_pca"]
        df = pv.tl.pseudotime(
            tmp,
            space=space,
            n_neighbors=30,
            root_groupby="cell_type",
            root_group="Radial glia",
        )
        pt = df["pathvelo_pseudotime"].to_numpy(float)
        aucs, pf = [], 0
        for a, b in ds["transitions"]:
            ta, tb = pt[labels == a], pt[labels == b]
            aucs.append(float(mannwhitneyu(tb, ta).statistic / (len(ta) * len(tb))))
            if np.median(tb) > np.median(ta):
                pf += 1
        ok = np.isfinite(true_num) & np.isfinite(pt)
        rho = float(spearmanr(pt[ok], true_num[ok]).statistic)
        out[space] = {
            "pt_fwd": f"{pf}/{len(aucs)}",
            "pt_auc": round(float(np.mean(aucs)), 4),
            "pt_spearman": round(rho, 4),
            "r2_grad": round(float(tmp.uns["pathvelo_pseudotime"]["gradient_fraction"]), 4),
        }
        print(f"  [forebrain pinned] {space:<10} {out[space]}", flush=True)
    return out


def main():
    atlas_res, atlas_ds = _rescore_atlas_fixed_hodge()
    res = {
        "atlas89k_unified29_fixed_hodge": atlas_res,
        "table_s5_native_fixed_hodge": _rescore_table_s5_native(atlas_ds),
        "forebrain_pinned_fixed_hodge": _rescore_forebrain_pinned_fixed_hodge(),
    }
    OUT.write_text(json.dumps(res, indent=2))
    print(f"Saved {OUT}", flush=True)


if __name__ == "__main__":
    main()
