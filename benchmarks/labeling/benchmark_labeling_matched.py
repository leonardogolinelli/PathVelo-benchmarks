"""Unified post-B5 matched metabolic-labeling benchmark (PathVelo v0.15.0 vs. Dynamo 1.4.1).

Evaluates PathVelo (`mode='labeling'` + matched intron `mode='splicing'`, both `gene` and `pinv`,
with and without `batch_key` on multi-plate assays) AND official `Dynamo 1.4.1` (deterministic +
stochastic) across all three real physical-clock assays under ONE shared post-B5 harness:
  1. Identical reference kNN graph `_ref_graph_total` (50-PC total-RNA HVG, k=20)
  2. Identical anti-symmetric net CBDir, one-way CBDir, and ICVCoh (`eval_common.py`)
  3. Identical continuous FUCCI circular alignment formula (`mean(cos * sign(dtheta)) > 0` on
     `ref_knn[:, :10]`, matching `eval_common.py`)
  4. Identical shipped post-B5 antisymmetric Helmholtz-Hodge pseudotime (`pv.tl.pseudotime`
     with `knn_rep='X_pca'` on the shared `ref_pca` manifold, plus `space='program'` vs `'gene'`)

Usage (run in order):
  pathvelo-gpu/bin/python benchmarks/labeling/benchmark_labeling_matched.py --step pathvelo
  velobench/bin/python    benchmarks/labeling/benchmark_labeling_matched.py --step dynamo
  pathvelo-gpu/bin/python benchmarks/labeling/benchmark_labeling_matched.py --step score

Output:
  results/phase2_labeling_matched_benchmark.json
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
import sys
import time
import warnings
from pathlib import Path

import anndata as ad_mod
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.neighbors import NearestNeighbors


warnings.filterwarnings("ignore")

ROOT = _BENCH_ROOT
GMT_GEN = ROOT / "gene_sets/general_panel.gmt"
CACHE_DIR = ROOT / "results/baselines/stage3_labeling_matched"
OUT_JSON = ROOT / "results/phase2_labeling_matched_benchmark.json"

FUCCI_TRANS = [("Q1", "Q2"), ("Q2", "Q3"), ("Q3", "Q4"), ("Q4", "Q1")]
SCNT_TRANS = [("0", "15"), ("15", "30"), ("30", "60"), ("60", "120")]


def _ref_graph_total(ad_raw: sc.AnnData, total_layer: str = "total", k: int = 20) -> tuple[np.ndarray, np.ndarray]:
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


def _load_datasets() -> dict:
    from benchmarks.common.datasets_14 import build_ensg_map

    ensg = build_ensg_map()

    # 1. scEU-seq RPE1-FUCCI Pulse (N=2,793)
    ad_f = sc.read_h5ad(ROOT / "cache/huang/13_mouse_REP1-FUCCI_GSE128365_addUmap.h5ad")
    ad_f.var_names = [ensg.get(str(g).split(".")[0], str(g)) for g in ad_f.var_names]
    ad_f.var_names_make_unique()
    ok = np.isfinite(ad_f.obs["Cell_cycle_relativePos"].astype(float).to_numpy())
    ad_f = ad_f[ok].copy()
    pulse = (ad_f.obs["exp_type"].astype(str) == "Pulse") & (ad_f.obs["time"].astype(str) != "dmso")
    ad_fp = ad_f[pulse.to_numpy()].copy()
    pos = ad_fp.obs["Cell_cycle_relativePos"].astype(float).to_numpy()
    labels_f = np.where(pos < 0.25, "Q1", np.where(pos < 0.50, "Q2", np.where(pos < 0.75, "Q3", "Q4")))
    ad_fp.obs["cc_q"] = labels_f
    ad_fp.obs["time_hr"] = ad_fp.obs["time"].astype(float) / 60.0
    ad_fp.layers["s_tot"] = sp.csr_matrix(ad_fp.layers["spliced"] + ad_fp.layers["su"], dtype=np.float32)
    ad_fp.layers["u_tot"] = sp.csr_matrix(ad_fp.layers["unspliced"] + ad_fp.layers["uu"], dtype=np.float32)
    ad_fp.layers["new"] = sp.csr_matrix(ad_fp.layers["spliced"] + ad_fp.layers["unspliced"], dtype=np.float32)
    ad_fp.layers["total"] = sp.csr_matrix(ad_fp.layers["s_tot"] + ad_fp.layers["u_tot"], dtype=np.float32)

    # 2. scNT-seq KCl Neurons (exact matched 3,066 cells)
    ad_h = sc.read_h5ad(ROOT / "cache/huang/18_mouse_NeuronGenesis_GSE141851.h5ad")
    ad_4 = sc.read_h5ad(ROOT / "cache/labeling/scnt_neurons_4su.h5ad")
    common = ad_h.obs_names.intersection(ad_4.obs_names)
    ad_n_sp = ad_h[common].copy()
    ad_n_sp.var_names_make_unique()
    ad_n_lb = ad_4[common].copy()
    ad_n_lb.var_names_make_unique()
    ad_n_lb.obs["label_time"] = 2.0

    # 3. scEU-seq Mouse Intestinal Organoids (Pulse_120, N=1,373)
    org_raw = sc.read_h5ad(ROOT / "cache/labeling/sceu_organoid.h5ad")
    org_p = org_raw[org_raw.obs["treatment_id"].astype(str) == "Pulse_120"].copy()
    org_p.obs["pulse_hr"] = 2.0
    org_p.obs["pulse_min"] = 120.0

    return {
        "fucci_rpe1_pulse": {"ad": ad_fp, "labels": labels_f, "pos": pos},
        "scnt_neurons": {
            "ad_sp": ad_n_sp,
            "ad_lb": ad_n_lb,
            "labels": ad_n_lb.obs["cell_type"].astype(str).to_numpy(),
            "t_num": ad_n_lb.obs["time"].astype(float).to_numpy(),
        },
        "sceu_organoid": {
            "ad": org_p,
            "monocle": org_p.obs["monocle_pseudotime"].to_numpy(float),
            "neg_gfp": -org_p.obs["log10_gfp"].to_numpy(float),
        },
    }


def step_pathvelo() -> None:
    import torch
    import pathvelo as pv

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dsets = _load_datasets()
    meta: dict[str, dict] = {}

    # Save shared reference graphs (computed once on total RNA counts for all 3 assays)
    for ds_name, ad_ref in (
        ("fucci_rpe1_pulse", dsets["fucci_rpe1_pulse"]["ad"]),
        ("scnt_neurons", dsets["scnt_neurons"]["ad_lb"]),
        ("sceu_organoid", dsets["sceu_organoid"]["ad"]),
    ):
        knn, pca = _ref_graph_total(ad_ref, "total", k=20)
        np.savez_compressed(CACHE_DIR / f"{ds_name}__ref.npz", ref_knn=knn, ref_pca=pca)
        print(f"[ref] {ds_name}: knn={knn.shape}, pca={pca.shape}", flush=True)

    # 1. FUCCI RPE1 Pulse: splicing & labeling_ode (both with batch_key='Condition_Id' and pooled batch_key=None)
    ad_fp = dsets["fucci_rpe1_pulse"]["ad"]
    meta["fucci_rpe1_pulse"] = {}
    for variant, mode, bkey, tkey in (
        ("pathvelo_splicing_batch", "splicing", "Condition_Id", None),
        ("pathvelo_labeling_batch", "labeling", "Condition_Id", "time"),
        ("pathvelo_splicing_pooled", "splicing", None, None),
        ("pathvelo_labeling_pooled", "labeling", None, "time"),
    ):
        t0 = time.time()
        ad = ad_fp.copy()
        if mode == "splicing":
            ad.layers["spliced"] = ad.layers["s_tot"].copy()
            ad.layers["unspliced"] = ad.layers["u_tot"].copy()
        pv.pp.preprocess(ad, GMT_GEN, mode=mode, n_top_genes=2000, n_pcs=100, batch_key=bkey)
        m = pv.PathVelo(ad, mode=mode, batch_key=bkey, labeling_time_key=tkey, seed=0, device=dev)
        m.fit(batch_size=256, seed=0, verbose=False)
        m.annotate()
        rt = round(time.time() - t0, 2)
        st = "Ms" if mode == "splicing" else "Mt"
        np.savez_compressed(
            CACHE_DIR / f"fucci_rpe1_pulse__{variant}_gene.npz",
            state=np.asarray(ad.layers[st], np.float32),
            velocity=np.asarray(ad.layers["velocity"], np.float32),
        )
        np.savez_compressed(
            CACHE_DIR / f"fucci_rpe1_pulse__{variant}_pinv.npz",
            state=np.asarray(ad.obsm["X_pathvelo"], np.float32),
            velocity=np.asarray(ad.obsm["velocity_gp"], np.float32),
        )
        meta["fucci_rpe1_pulse"][variant] = {"runtime_s": rt, "n_genes": int(ad.n_vars), "n_prog": int(ad.obsm["X_pathvelo"].shape[1]), "batch_key": bkey}
        print(f"[PathVelo] fucci {variant}: rt={rt}s, G={ad.n_vars}, K={ad.obsm['X_pathvelo'].shape[1]}", flush=True)

    # 2. scNT-seq KCl Neurons (no technical batch_key; 100% matched pooled cells)
    meta["scnt_neurons"] = {}
    for variant, mode, ad_src in (
        ("pathvelo_splicing", "splicing", dsets["scnt_neurons"]["ad_sp"]),
        ("pathvelo_labeling", "labeling", dsets["scnt_neurons"]["ad_lb"]),
    ):
        t0 = time.time()
        ad = ad_src.copy()
        pv.pp.preprocess(ad, GMT_GEN, mode=mode, n_top_genes=2000, n_pcs=100)
        m = pv.PathVelo(ad, mode=mode, seed=0, device=dev)
        m.fit(batch_size=256, seed=0, verbose=False)
        m.annotate()
        rt = round(time.time() - t0, 2)
        st = "Ms" if mode == "splicing" else "Mt"
        np.savez_compressed(
            CACHE_DIR / f"scnt_neurons__{variant}_gene.npz",
            state=np.asarray(ad.layers[st], np.float32),
            velocity=np.asarray(ad.layers["velocity"], np.float32),
        )
        np.savez_compressed(
            CACHE_DIR / f"scnt_neurons__{variant}_pinv.npz",
            state=np.asarray(ad.obsm["X_pathvelo"], np.float32),
            velocity=np.asarray(ad.obsm["velocity_gp"], np.float32),
        )
        meta["scnt_neurons"][variant] = {"runtime_s": rt, "n_genes": int(ad.n_vars), "n_prog": int(ad.obsm["X_pathvelo"].shape[1]), "batch_key": None}
        print(f"[PathVelo] scnt {variant}: rt={rt}s, G={ad.n_vars}, K={ad.obsm['X_pathvelo'].shape[1]}", flush=True)

    # 3. scEU-seq Organoids Pulse_120 (both batch_key='batch_id' and pooled batch_key=None)
    ad_org = dsets["sceu_organoid"]["ad"]
    meta["sceu_organoid"] = {}
    for variant, mode, bkey, tkey in (
        ("pathvelo_splicing_batch", "splicing", "batch_id", None),
        ("pathvelo_labeling_batch", "labeling", "batch_id", "pulse_min"),
        ("pathvelo_splicing_pooled", "splicing", None, None),
        ("pathvelo_labeling_pooled", "labeling", None, "pulse_min"),
    ):
        t0 = time.time()
        ad = ad_org.copy()
        pv.pp.preprocess(ad, GMT_GEN, mode=mode, n_top_genes=2000, n_pcs=100, batch_key=bkey)
        m = pv.PathVelo(ad, mode=mode, batch_key=bkey, labeling_time_key=tkey, seed=0, device=dev)
        m.fit(batch_size=256, seed=0, verbose=False)
        m.annotate()
        rt = round(time.time() - t0, 2)
        st = "Ms" if mode == "splicing" else "Mt"
        np.savez_compressed(
            CACHE_DIR / f"sceu_organoid__{variant}_gene.npz",
            state=np.asarray(ad.layers[st], np.float32),
            velocity=np.asarray(ad.layers["velocity"], np.float32),
        )
        np.savez_compressed(
            CACHE_DIR / f"sceu_organoid__{variant}_pinv.npz",
            state=np.asarray(ad.obsm["X_pathvelo"], np.float32),
            velocity=np.asarray(ad.obsm["velocity_gp"], np.float32),
        )
        meta["sceu_organoid"][variant] = {"runtime_s": rt, "n_genes": int(ad.n_vars), "n_prog": int(ad.obsm["X_pathvelo"].shape[1]), "batch_key": bkey}
        print(f"[PathVelo] organoid {variant}: rt={rt}s, G={ad.n_vars}, K={ad.obsm['X_pathvelo'].shape[1]}", flush=True)

    (CACHE_DIR / "meta_pathvelo.json").write_text(json.dumps(meta, indent=2))
    print("Saved PathVelo matched labeling artifacts.", flush=True)


def step_dynamo() -> None:
    import dynamo as dyn

    # Compatibility shim for dynamo 1.4.1 indexing pandas 2.x Series with [None, :] / [:, None]
    _orig_getitem = pd.Series.__getitem__

    def _compat_getitem(self, key):
        if isinstance(key, tuple) and any(k is None for k in key):
            return self.to_numpy()[key]
        return _orig_getitem(self, key)

    pd.Series.__getitem__ = _compat_getitem

    def _extract_dynamo(ad: sc.AnnData) -> tuple[np.ndarray, np.ndarray]:
        vkey = "velocity_T" if "velocity_T" in ad.layers else ("velocity_S" if "velocity_S" in ad.layers else "velocity_N")
        skey = "M_t" if "M_t" in ad.layers else ("M_s" if "M_s" in ad.layers else "X_total")
        V = ad.layers[vkey]
        S = ad.layers[skey] if skey in ad.layers else ad.X
        V = np.asarray(V.toarray() if sp.issparse(V) else V, dtype=np.float32)
        S = np.asarray(S.toarray() if sp.issparse(S) else S, dtype=np.float32)
        if "use_for_dynamics" in ad.var:
            use = np.asarray(ad.var["use_for_dynamics"].fillna(False), dtype=bool)
            if use.sum() >= 5:
                V, S = V[:, use], S[:, use]
        return S, V

    def _run_one(ad_in: sc.AnnData, tkey: str, exp_type: str, model: str) -> tuple[np.ndarray, np.ndarray, float]:
        ad = sc.AnnData(
            X=ad_in.layers["total"].copy(),
            obs=ad_in.obs.copy(),
            var=ad_in.var.copy(),
            layers={"new": ad_in.layers["new"].copy(), "total": ad_in.layers["total"].copy()},
        )
        t0 = time.time()
        pp = dyn.pp.Preprocessor(cell_cycle_score_enable=False)
        pp.preprocess_adata(ad, recipe="monocle", tkey=tkey, experiment_type=exp_type)
        dyn.tl.dynamics(ad, model=model, cores=8)
        rt = round(time.time() - t0, 2)
        S, V = _extract_dynamo(ad)
        return S, V, rt

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dsets = _load_datasets()
    meta: dict[str, dict] = {}

    specs = [
        ("fucci_rpe1_pulse", dsets["fucci_rpe1_pulse"]["ad"], "time_hr", "kin"),
        ("scnt_neurons", dsets["scnt_neurons"]["ad_lb"], "label_time", "one-shot"),
        ("sceu_organoid", dsets["sceu_organoid"]["ad"], "pulse_hr", "one-shot"),
    ]
    for ds_name, ad_in, tkey, exp_type in specs:
        meta[ds_name] = {}
        for model in ("deterministic", "stochastic"):
            mname = f"dynamo_{exp_type.replace('-', '')}_{model}"
            try:
                S, V, rt = _run_one(ad_in, tkey, exp_type, model)
                np.savez_compressed(CACHE_DIR / f"{ds_name}__{mname}.npz", state=S, velocity=V)
                meta[ds_name][mname] = {"runtime_s": rt, "n_genes": int(V.shape[1]), "status": "ok"}
                print(f"[Dynamo] {ds_name} {mname}: rt={rt}s, G={V.shape[1]}", flush=True)
            except Exception as exc:
                meta[ds_name][mname] = {"status": "error", "error": repr(exc)}
                print(f"[Dynamo] {ds_name} {mname}: ERROR {exc!r}", flush=True)

    (CACHE_DIR / "meta_dynamo.json").write_text(json.dumps(meta, indent=2))
    print("Saved Dynamo matched labeling artifacts.", flush=True)


def _eval_fucci_circ_matched(state: np.ndarray, vel: np.ndarray, pos: np.ndarray, knn: np.ndarray) -> dict[str, float]:
    """Identical FUCCI circular-alignment evaluation on shared knn for all methods.

    Computes BOTH:
      - circ_pct_signed: eval_common.py formula mean(cos(v, dx) * sign(dtheta)) > 0 on knn[:, :10]
      - circ_pct_poscos: positive-cosine-weighted mean(max(cos, 0) * dtheta) > 0 on knn[:, :20]
    """
    valid = np.isfinite(vel).all(0) & (np.abs(vel).sum(0) > 0)
    Xv = np.asarray(state[:, valid], np.float32)
    Vv = np.asarray(vel[:, valid], np.float32)
    theta = 2.0 * np.pi * pos
    nb10 = knn[:, :10]
    dth = np.arctan2(np.sin(theta[nb10] - theta[:, None]), np.cos(theta[nb10] - theta[:, None]))
    diff = Xv[nb10] - Xv[:, None, :]
    dn = np.linalg.norm(diff, axis=-1)
    vn = np.linalg.norm(Vv, axis=-1, keepdims=True)
    cos = (diff * Vv[:, None, :]).sum(-1) / np.maximum(dn * vn, 1e-12)
    scores_signed = (cos * np.sign(dth)).mean(-1)
    pct_signed = round(float((scores_signed > 0).mean() * 100.0), 1)

    # Positive-cosine weighted formula on k=20
    vh = np.divide(Vv, np.maximum(vn, 1e-12))
    fwd, tot = 0, 0
    for i in range(len(pos)):
        nbrs = knn[i]
        d = Xv[nbrs] - Xv[i]
        dn2 = np.linalg.norm(d, axis=1)
        ok = dn2 > 1e-12
        if not np.any(ok):
            continue
        c2 = (d[ok] @ vh[i]) / dn2[ok]
        w = np.maximum(c2, 0.0)
        if w.sum() <= 1e-12:
            continue
        dp = (pos[nbrs[ok]] - pos[i] + 0.5) % 1.0 - 0.5
        if float(np.sum(w * dp) / w.sum()) > 0:
            fwd += 1
        tot += 1
    pct_poscos = round(100.0 * fwd / max(tot, 1), 1)
    return {"circ_pct_signed_k10": pct_signed, "circ_pct_poscos_k20": pct_poscos}


def step_score() -> None:
    import pathvelo as pv
    from benchmarks.common.eval_common import _cosine_cbdir, _icvcoh

    dsets = _load_datasets()
    meta_pv = json.loads((CACHE_DIR / "meta_pathvelo.json").read_text())
    meta_dyn = json.loads((CACHE_DIR / "meta_dynamo.json").read_text())

    def _hodge(state: np.ndarray, vel: np.ndarray, ref_pca: np.ndarray, space: str):
        valid = np.isfinite(vel).all(0) & (np.abs(vel).sum(0) > 0)
        Xv = np.asarray(state[:, valid], np.float32)
        Vv = np.asarray(vel[:, valid], np.float32)
        tmp = ad_mod.AnnData(
            X=Xv,
            layers={"Ms": Xv, "velocity": Vv},
            obsm={"X_pathvelo": Xv, "velocity_gp": Vv, "X_pca": ref_pca},
        )
        df = pv.tl.pseudotime(tmp, space=space, knn_rep="X_pca", n_neighbors=30)
        return df["pathvelo_pseudotime"].to_numpy(float), tmp.uns["pathvelo_pseudotime"]

    out: dict[str, dict] = {"evaluator": "shared_total_ref_pca_k20_post_B5_antisymmetric_hodge", "datasets": {}}

    # 1. FUCCI RPE1 Pulse
    ref_f = np.load(CACHE_DIR / "fucci_rpe1_pulse__ref.npz")
    knn_f = ref_f["ref_knn"]
    labels_f = dsets["fucci_rpe1_pulse"]["labels"]
    pos_f = dsets["fucci_rpe1_pulse"]["pos"]
    res_f = {}
    for variant, mrec in meta_pv["fucci_rpe1_pulse"].items():
        for sp_lbl in ("gene", "pinv"):
            z = np.load(CACHE_DIR / f"fucci_rpe1_pulse__{variant}_{sp_lbl}.npz")
            S, V = z["state"], z["velocity"]
            per_t, cb, net = _cosine_cbdir(S, V, labels_f, knn_f, FUCCI_TRANS)
            circ = _eval_fucci_circ_matched(S, V, pos_f, knn_f)
            res_f[f"{variant}_{sp_lbl}"] = {
                "space": "program" if sp_lbl == "pinv" else "gene",
                "batch_key": mrec["batch_key"],
                "runtime_s": mrec["runtime_s"],
                "fwd": f"{sum(1 for r in per_t.values() if r['net'] > 0.05)}/4",
                "bwd": sum(1 for r in per_t.values() if r["net"] < -0.05),
                "cbdir_mean": round(cb, 4),
                "net_mean": round(net, 4),
                "icvcoh": round(_icvcoh(S, V, labels_f, knn_f), 4),
                **circ,
            }
    for mname, mrec in meta_dyn["fucci_rpe1_pulse"].items():
        if mrec["status"] != "ok":
            res_f[mname] = mrec
            continue
        z = np.load(CACHE_DIR / f"fucci_rpe1_pulse__{mname}.npz")
        S, V = z["state"], z["velocity"]
        per_t, cb, net = _cosine_cbdir(S, V, labels_f, knn_f, FUCCI_TRANS)
        circ = _eval_fucci_circ_matched(S, V, pos_f, knn_f)
        res_f[mname] = {
            "space": "gene",
            "batch_key": None,
            "runtime_s": mrec["runtime_s"],
            "n_valid_genes": int((np.isfinite(V).all(0) & (np.abs(V).sum(0) > 0)).sum()),
            "fwd": f"{sum(1 for r in per_t.values() if r['net'] > 0.05)}/4",
            "bwd": sum(1 for r in per_t.values() if r["net"] < -0.05),
            "cbdir_mean": round(cb, 4),
            "net_mean": round(net, 4),
            "icvcoh": round(_icvcoh(S, V, labels_f, knn_f), 4),
            **circ,
        }
    out["datasets"]["fucci_rpe1_pulse"] = res_f

    # 2. scNT-seq KCl Neurons
    ref_n = np.load(CACHE_DIR / "scnt_neurons__ref.npz")
    knn_n, pca_n = ref_n["ref_knn"], ref_n["ref_pca"]
    labels_n = dsets["scnt_neurons"]["labels"]
    t_num = dsets["scnt_neurons"]["t_num"]
    res_n = {}
    for variant, mrec in meta_pv["scnt_neurons"].items():
        for sp_lbl in ("gene", "pinv"):
            z = np.load(CACHE_DIR / f"scnt_neurons__{variant}_{sp_lbl}.npz")
            S, V = z["state"], z["velocity"]
            per_t, cb, net = _cosine_cbdir(S, V, labels_n, knn_n, SCNT_TRANS)
            pt, pmeta = _hodge(S, V, pca_n, "program" if sp_lbl == "pinv" else "gene")
            aucs = [
                float(mannwhitneyu(pt[labels_n == b], pt[labels_n == a]).statistic / ((labels_n == a).sum() * (labels_n == b).sum()))
                for a, b in SCNT_TRANS
            ]
            res_n[f"{variant}_{sp_lbl}"] = {
                "space": "program" if sp_lbl == "pinv" else "gene",
                "runtime_s": mrec["runtime_s"],
                "fwd": f"{sum(1 for r in per_t.values() if r['net'] > 0.05)}/4",
                "bwd": sum(1 for r in per_t.values() if r["net"] < -0.05),
                "cbdir_mean": round(cb, 4),
                "net_mean": round(net, 4),
                "icvcoh": round(_icvcoh(S, V, labels_n, knn_n), 4),
                "pt_auc": round(float(np.mean(aucs)), 4),
                "pt_spearman": round(float(spearmanr(pt, t_num).statistic), 4),
                "hodge_r2_grad": round(float(pmeta["gradient_fraction"]), 4),
            }
    for mname, mrec in meta_dyn["scnt_neurons"].items():
        if mrec["status"] != "ok":
            res_n[mname] = mrec
            continue
        z = np.load(CACHE_DIR / f"scnt_neurons__{mname}.npz")
        S, V = z["state"], z["velocity"]
        per_t, cb, net = _cosine_cbdir(S, V, labels_n, knn_n, SCNT_TRANS)
        pt, pmeta = _hodge(S, V, pca_n, "gene")
        aucs = [
            float(mannwhitneyu(pt[labels_n == b], pt[labels_n == a]).statistic / ((labels_n == a).sum() * (labels_n == b).sum()))
            for a, b in SCNT_TRANS
        ]
        res_n[mname] = {
            "space": "gene",
            "runtime_s": mrec["runtime_s"],
            "n_valid_genes": int((np.isfinite(V).all(0) & (np.abs(V).sum(0) > 0)).sum()),
            "fwd": f"{sum(1 for r in per_t.values() if r['net'] > 0.05)}/4",
            "bwd": sum(1 for r in per_t.values() if r["net"] < -0.05),
            "cbdir_mean": round(cb, 4),
            "net_mean": round(net, 4),
            "icvcoh": round(_icvcoh(S, V, labels_n, knn_n), 4),
            "pt_auc": round(float(np.mean(aucs)), 4),
            "pt_spearman": round(float(spearmanr(pt, t_num).statistic), 4),
            "hodge_r2_grad": round(float(pmeta["gradient_fraction"]), 4),
        }
    out["datasets"]["scnt_neurons"] = res_n

    # 3. scEU-seq Organoids Pulse_120
    ref_o = np.load(CACHE_DIR / "sceu_organoid__ref.npz")
    pca_o = ref_o["ref_pca"]
    true_mp = dsets["sceu_organoid"]["monocle"]
    neg_gfp = dsets["sceu_organoid"]["neg_gfp"]
    ok_m, ok_g = np.isfinite(true_mp), np.isfinite(neg_gfp)
    res_o = {}
    for variant, mrec in meta_pv["sceu_organoid"].items():
        for sp_lbl in ("gene", "pinv"):
            z = np.load(CACHE_DIR / f"sceu_organoid__{variant}_{sp_lbl}.npz")
            S, V = z["state"], z["velocity"]
            pt, pmeta = _hodge(S, V, pca_o, "program" if sp_lbl == "pinv" else "gene")
            res_o[f"{variant}_{sp_lbl}"] = {
                "space": "program" if sp_lbl == "pinv" else "gene",
                "batch_key": mrec["batch_key"],
                "runtime_s": mrec["runtime_s"],
                "pt_monocle_rho": round(float(spearmanr(pt[ok_m], true_mp[ok_m]).statistic), 4),
                "pt_neg_gfp_rho": round(float(spearmanr(pt[ok_g], neg_gfp[ok_g]).statistic), 4),
                "hodge_r2_grad": round(float(pmeta["gradient_fraction"]), 4),
            }
    for mname, mrec in meta_dyn["sceu_organoid"].items():
        if mrec["status"] != "ok":
            res_o[mname] = mrec
            continue
        z = np.load(CACHE_DIR / f"sceu_organoid__{mname}.npz")
        S, V = z["state"], z["velocity"]
        pt, pmeta = _hodge(S, V, pca_o, "gene")
        res_o[mname] = {
            "space": "gene",
            "batch_key": None,
            "runtime_s": mrec["runtime_s"],
            "n_valid_genes": int((np.isfinite(V).all(0) & (np.abs(V).sum(0) > 0)).sum()),
            "pt_monocle_rho": round(float(spearmanr(pt[ok_m], true_mp[ok_m]).statistic), 4),
            "pt_neg_gfp_rho": round(float(spearmanr(pt[ok_g], neg_gfp[ok_g]).statistic), 4),
            "hodge_r2_grad": round(float(pmeta["gradient_fraction"]), 4),
        }
    out["datasets"]["sceu_organoid"] = res_o

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSaved unified post-B5 labeling benchmark -> {OUT_JSON}", flush=True)
    for ds_k, block in out["datasets"].items():
        print(f"\n=== {ds_k} ===")
        for mk, mv in block.items():
            print(f"  {mk:<34} {mv}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=("pathvelo", "dynamo", "score"), required=True)
    args = ap.parse_args()
    if args.step == "pathvelo":
        step_pathvelo()
    elif args.step == "dynamo":
        step_dynamo()
    else:
        step_score()


if __name__ == "__main__":
    main()
