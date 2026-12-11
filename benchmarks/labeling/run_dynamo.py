"""Stage 3 Metabolic-Labelling Benchmark (`velobench` env, Dynamo 1.4.1 vs PathVelo v0.14.0):

Compares Dynamo (Qiu et al. Cell 2022, official metabolic-labelling kinetics defaults)
head-to-head against PathVelo v0.14.0 (`mode='labeling'`) and splicing on ALL 3 real
metabolic-labelling datasets:
  1. scEU-seq RPE1-FUCCI Pulse (N=2,793, multi-duration EU pulse 15..180 min)
  2. scNT-seq KCl-stimulated Cortical Neurons (N=3,066 matched cells, 4sU 120-min one-shot)
  3. scEU-seq Mouse Intestinal Organoids (Pulse_120, N=1,373, 120-min EU one-shot)

Evaluated identically with fixed reference kNN CBDir, continuous FUCCI circular % forward,
and shared-manifold Hodge pseudotime AUC / Spearman rho.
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

import anndata as ad_mod
import dynamo as dyn
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.neighbors import NearestNeighbors

import pathvelo as pv
from benchmarks.common.eval_common import OUT_DIR, _cosine_cbdir, _icvcoh
from benchmarks.common.datasets_14 import build_ensg_map

warnings.filterwarnings("ignore")

# Compatibility shim for dynamo 1.4.1 indexing pandas 2.x Series with [None, :] / [:, None]
_orig_series_getitem = pd.Series.__getitem__


def _compat_series_getitem(self, key):
    if isinstance(key, tuple) and any(k is None for k in key):
        return self.to_numpy()[key]
    return _orig_series_getitem(self, key)


pd.Series.__getitem__ = _compat_series_getitem

ROOT = _BENCH_ROOT
FUCCI_TRANS = [("Q1", "Q2"), ("Q2", "Q3"), ("Q3", "Q4"), ("Q4", "Q1")]
SCNT_TRANS = [("0", "15"), ("15", "30"), ("30", "60"), ("60", "120")]


def _ref_graph_total(ad_raw: sc.AnnData, total_layer: str = "total", k: int = 20):
    ad = ad_raw.copy()
    x = ad.layers[total_layer]
    tot = np.asarray(x.sum(axis=1)).ravel()
    fac = np.median(tot) / np.where(tot > 0, tot, 1.0)
    ad.X = (sp.diags(fac) @ x).tocsr().astype(np.float32) if sp.issparse(x) else (x * fac[:, None]).astype(np.float32)
    sc.pp.log1p(ad)
    sc.pp.highly_variable_genes(ad, n_top_genes=min(2000, ad.n_vars))
    ad = ad[:, ad.var["highly_variable"]].copy()
    sc.pp.pca(ad, n_comps=min(50, ad.n_vars - 1, ad.n_obs - 1))
    xpca = np.asarray(ad.obsm["X_pca"], np.float32)
    _, idx = NearestNeighbors(n_neighbors=k + 1, n_jobs=-1).fit(xpca).kneighbors(xpca)
    out = np.empty((ad.n_obs, k), dtype=np.int64)
    for i in range(ad.n_obs):
        row = idx[i][idx[i] != i]
        out[i] = row[:k] if len(row) >= k else np.pad(row, (0, k - len(row)), mode="edge")
    return out, xpca


def _eval_fucci_circ(state: np.ndarray, vel: np.ndarray, pos: np.ndarray, knn: np.ndarray) -> float:
    valid = np.isfinite(vel).all(0) & (np.abs(vel).sum(0) > 0)
    X, V = np.asarray(state[:, valid], np.float32), np.asarray(vel[:, valid], np.float32)
    vn = np.linalg.norm(V, axis=1, keepdims=True)
    vh = np.divide(V, np.maximum(vn, 1e-12))
    fwd, tot = 0, 0
    for i in range(len(pos)):
        nbrs = knn[i]
        d = X[nbrs] - X[i]
        dn = np.linalg.norm(d, axis=1)
        ok = dn > 1e-12
        if not np.any(ok):
            continue
        cos = (d[ok] @ vh[i]) / dn[ok]
        w = np.maximum(cos, 0.0)
        if w.sum() <= 1e-12:
            continue
        dp = (pos[nbrs[ok]] - pos[i] + 0.5) % 1.0 - 0.5
        if float(np.sum(w * dp) / w.sum()) > 0:
            fwd += 1
        tot += 1
    return round(100.0 * fwd / max(tot, 1), 1)


def _hodge_pt(state: np.ndarray, vel: np.ndarray, ref_pca: np.ndarray):
    valid = np.isfinite(vel).all(0) & (np.abs(vel).sum(0) > 0)
    Xv = np.asarray(state[:, valid], np.float32)
    Vv = np.asarray(vel[:, valid], np.float32)
    tmp = ad_mod.AnnData(X=Xv, layers={"Ms": Xv, "velocity": Vv}, obsm={"X_pca": ref_pca})
    df = pv.tl.pseudotime(tmp, space="gene", n_neighbors=30)
    return df["pathvelo_pseudotime"].to_numpy(float), tmp.uns["pathvelo_pseudotime"]


def _extract_dynamo_vel(ad: sc.AnnData) -> tuple[np.ndarray, np.ndarray, list[str]]:
    # Dynamo stores total-RNA velocity in velocity_T (or velocity_N / velocity_S) and smoothed state in M_t
    vkey = "velocity_T" if "velocity_T" in ad.layers else ("velocity_S" if "velocity_S" in ad.layers else "velocity_N")
    skey = "M_t" if "M_t" in ad.layers else ("M_s" if "M_s" in ad.layers else "X_total")
    V = ad.layers[vkey]
    S = ad.layers[skey] if skey in ad.layers else ad.X
    V = V.toarray() if sp.issparse(V) else np.asarray(V)
    S = S.toarray() if sp.issparse(S) else np.asarray(S)
    V = np.asarray(V, dtype=np.float32)
    S = np.asarray(S, dtype=np.float32)
    if "use_for_dynamics" in ad.var:
        use = np.asarray(ad.var["use_for_dynamics"].fillna(False), dtype=bool)
        if use.sum() >= 5:
            V, S = V[:, use], S[:, use]
            genes = list(ad.var_names[use])
        else:
            genes = list(ad.var_names)
    else:
        genes = list(ad.var_names)
    return S, V, genes


def run_dynamo_on(ad_in: sc.AnnData, tkey: str, experiment_type: str, model: str = "deterministic") -> tuple[np.ndarray, np.ndarray, list[str], float]:
    ad = ad_in.copy()
    ad.X = ad.layers["total"].copy()
    t0 = time.time()
    pp = dyn.pp.Preprocessor(cell_cycle_score_enable=False)
    pp.preprocess_adata(ad, recipe="monocle", tkey=tkey, experiment_type=experiment_type)
    dyn.tl.dynamics(ad, model=model, cores=8)
    rt = time.time() - t0
    S, V, genes = _extract_dynamo_vel(ad)
    return S, V, genes, rt


def main():
    ensg = build_ensg_map()
    out = {}

    # 1. scEU-seq RPE1-FUCCI Pulse (N=2,793, multi-duration EU pulse: 15, 30, 45, 60, 120, 180 min)
    print("\n=== [Stage 3] scEU-seq RPE1-FUCCI Pulse (Dynamo) ===", flush=True)
    ad_f = sc.read_h5ad(ROOT / "cache/huang/13_mouse_REP1-FUCCI_GSE128365_addUmap.h5ad")
    ad_f.var_names = [ensg.get(str(g).split(".")[0], str(g)) for g in ad_f.var_names]
    ad_f.var_names_make_unique()
    ok = np.isfinite(ad_f.obs["Cell_cycle_relativePos"].astype(float).to_numpy())
    ad_f = ad_f[ok].copy()
    pulse = (ad_f.obs["exp_type"].astype(str) == "Pulse") & (ad_f.obs["time"].astype(str) != "dmso")
    ad_fp = ad_f[pulse.to_numpy()].copy()
    pos = ad_fp.obs["Cell_cycle_relativePos"].astype(float).to_numpy()
    labels_f = np.where(pos < 0.25, "Q1", np.where(pos < 0.50, "Q2", np.where(pos < 0.75, "Q3", "Q4")))
    ad_fp.layers["new"] = sp.csr_matrix(ad_fp.layers["spliced"] + ad_fp.layers["unspliced"], dtype=np.float32)
    ad_fp.layers["total"] = sp.csr_matrix(
        ad_fp.layers["spliced"] + ad_fp.layers["unspliced"] + ad_fp.layers["su"] + ad_fp.layers["uu"],
        dtype=np.float32,
    )
    # Keep only new/total so Dynamo uses metabolic-labelling kinetics cleanly (in hours)
    ad_fp_dyn = sc.AnnData(
        X=ad_fp.layers["total"].copy(),
        obs=ad_fp.obs.copy(),
        var=ad_fp.var.copy(),
        layers={"new": ad_fp.layers["new"].copy(), "total": ad_fp.layers["total"].copy()},
    )
    ad_fp_dyn.obs["time_hr"] = ad_fp_dyn.obs["time"].astype(float) / 60.0
    knn_f, pca_f = _ref_graph_total(ad_fp_dyn, "total", k=20)
    out["fucci_rpe1_pulse"] = {}
    for model in ("deterministic", "stochastic"):
        try:
            S, V, genes, rt = run_dynamo_on(ad_fp_dyn, tkey="time_hr", experiment_type="kin", model=model)
            per_t, cb, net = _cosine_cbdir(S, V, labels_f, knn_f, FUCCI_TRANS)
            valid_g = int((np.isfinite(V).all(0) & (np.abs(V).sum(0) > 0)).sum())
            rec = {
                "n_valid_genes": valid_g,
                "fwd": f"{sum(1 for r in per_t.values() if r['net'] > 0.05)}/{len(per_t)}",
                "bwd": sum(1 for r in per_t.values() if r["net"] < -0.05),
                "cbdir_mean": round(cb, 4),
                "net_mean": round(net, 4),
                "icvcoh": round(_icvcoh(S, V, labels_f, knn_f), 4),
                "circ_pct_fwd": _eval_fucci_circ(S, V, pos, knn_f),
                "runtime_s": round(rt, 2),
            }
            out["fucci_rpe1_pulse"][f"dynamo_kin_{model}"] = rec
            print(f"  dynamo_kin_{model:13s}: {rec}", flush=True)
        except Exception as e:
            out["fucci_rpe1_pulse"][f"dynamo_kin_{model}"] = {"error": repr(e)}
            print(f"  dynamo_kin_{model:13s}: ERROR {e!r}", flush=True)

    # 2. scNT-seq KCl Neurons (exact matched 3,066 cells, 4sU one-shot labeling = 2h)
    print("\n=== [Stage 3] scNT-seq KCl Neurons (Dynamo) ===", flush=True)
    ad_h = sc.read_h5ad(ROOT / "cache/huang/18_mouse_NeuronGenesis_GSE141851.h5ad")
    ad_4 = sc.read_h5ad(ROOT / "cache/labeling/scnt_neurons_4su.h5ad")
    common = ad_h.obs_names.intersection(ad_4.obs_names)
    ad_n = ad_4[common].copy()
    ad_n.var_names_make_unique()
    labels_n = ad_n.obs["cell_type"].astype(str).to_numpy()
    t_num = ad_n.obs["time"].astype(float).to_numpy()
    ad_n_dyn = sc.AnnData(
        X=ad_n.layers["total"].copy(),
        obs=ad_n.obs.copy(),
        var=ad_n.var.copy(),
        layers={"new": ad_n.layers["new"].copy(), "total": ad_n.layers["total"].copy()},
    )
    ad_n_dyn.obs["label_time"] = 2.0  # 2h 4sU pulse per Qiu et al. Nat Methods 2020
    knn_n, pca_n = _ref_graph_total(ad_n_dyn, "total", k=20)
    out["scnt_neurons"] = {}
    for model in ("deterministic", "stochastic"):
        try:
            S, V, genes, rt = run_dynamo_on(ad_n_dyn, tkey="label_time", experiment_type="one-shot", model=model)
            per_t, cb, net = _cosine_cbdir(S, V, labels_n, knn_n, SCNT_TRANS)
            pt, meta = _hodge_pt(S, V, pca_n)
            aucs = [
                float(mannwhitneyu(pt[labels_n == b], pt[labels_n == a]).statistic / ((labels_n == a).sum() * (labels_n == b).sum()))
                for a, b in SCNT_TRANS
            ]
            valid_g = int((np.isfinite(V).all(0) & (np.abs(V).sum(0) > 0)).sum())
            rec = {
                "n_valid_genes": valid_g,
                "fwd": f"{sum(1 for r in per_t.values() if r['net'] > 0.05)}/{len(per_t)}",
                "bwd": sum(1 for r in per_t.values() if r["net"] < -0.05),
                "cbdir_mean": round(cb, 4),
                "net_mean": round(net, 4),
                "icvcoh": round(_icvcoh(S, V, labels_n, knn_n), 4),
                "pt_auc": round(float(np.mean(aucs)), 4),
                "pt_spearman": round(float(spearmanr(pt, t_num).statistic), 4),
                "runtime_s": round(rt, 2),
            }
            out["scnt_neurons"][f"dynamo_oneshot_{model}"] = rec
            print(f"  dynamo_oneshot_{model:13s}: {rec}", flush=True)
        except Exception as e:
            out["scnt_neurons"][f"dynamo_oneshot_{model}"] = {"error": repr(e)}
            print(f"  dynamo_oneshot_{model:13s}: ERROR {e!r}", flush=True)

    # 3. scEU-seq Intestinal Organoids (Pulse_120, N=1,373, 2h EU pulse)
    print("\n=== [Stage 3] scEU-seq Intestinal Organoids Pulse_120 (Dynamo) ===", flush=True)
    org_raw = sc.read_h5ad(ROOT / "cache/labeling/sceu_organoid.h5ad")
    org_p = org_raw[org_raw.obs["treatment_id"].astype(str) == "Pulse_120"].copy()
    true_mp = org_p.obs["monocle_pseudotime"].to_numpy(float)
    neg_gfp = -org_p.obs["log10_gfp"].to_numpy(float)
    ad_o_dyn = sc.AnnData(
        X=org_p.layers["total"].copy(),
        obs=org_p.obs.copy(),
        var=org_p.var.copy(),
        layers={"new": org_p.layers["new"].copy(), "total": org_p.layers["total"].copy()},
    )
    ad_o_dyn.obs["pulse_hr"] = 2.0
    _, pca_o = _ref_graph_total(ad_o_dyn, "total", k=20)
    out["sceu_organoid"] = {}
    for model in ("deterministic", "stochastic"):
        try:
            S, V, genes, rt = run_dynamo_on(ad_o_dyn, tkey="pulse_hr", experiment_type="one-shot", model=model)
            pt, meta = _hodge_pt(S, V, pca_o)
            ok_m, ok_g = np.isfinite(true_mp), np.isfinite(neg_gfp)
            valid_g = int((np.isfinite(V).all(0) & (np.abs(V).sum(0) > 0)).sum())
            rec = {
                "n_valid_genes": valid_g,
                "pt_monocle_rho": round(float(spearmanr(pt[ok_m], true_mp[ok_m]).statistic), 4),
                "pt_neg_gfp_rho": round(float(spearmanr(pt[ok_g], neg_gfp[ok_g]).statistic), 4),
                "hodge_r2_grad": round(float(meta["gradient_fraction"]), 4),
                "runtime_s": round(rt, 2),
            }
            out["sceu_organoid"][f"dynamo_oneshot_{model}"] = rec
            print(f"  dynamo_oneshot_{model:13s}: {rec}", flush=True)
        except Exception as e:
            out["sceu_organoid"][f"dynamo_oneshot_{model}"] = {"error": repr(e)}
            print(f"  dynamo_oneshot_{model:13s}: ERROR {e!r}", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "stage3_dynamo_summary.json").write_text(json.dumps(out, indent=2))
    print("\nSaved stage3_dynamo_summary.json", flush=True)


if __name__ == "__main__":
    main()
