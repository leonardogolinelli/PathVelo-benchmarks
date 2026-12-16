"""Unified Huang et al. / VeloBench evaluation harness for PathVelo vs external baselines.

Every model (PathVelo, scVelo, veloVI, cellDancer, DeepVelo, UniTVelo, cell2fate,
TopicVelo, Dynamo) reads the EXACT SAME raw dataset, cell ordering, cluster labels,
and reference boundary graph, runs with its own official documented defaults (zero
per-dataset tuning), and writes standardized outputs to:
    results/baselines/<dataset>/<method>_seed<seed>.npz

This module provides:
  - `load_raw_stage1(dataset)`: exact raw counts, cluster key, canonical transitions,
    true root set, optional continuous truth, batch_key, and fixed reference kNN
    boundary indices (so all methods are evaluated on identical boundary cells!).
  - `evaluate_velocity(...)`: computes all 6 Huang/VeloBench axes identically:
      1. CBDir (`score`, `reverse`, anti-symmetric `net`, `fwd`, `bwd`, `mean_net`)
      2. ICVCoh (Huang et al. In-Cluster Velocity Coherence)
      3. Velocity pseudotime ordering (`fwd`, Mann-Whitney `AUC`, continuous Spearman
         rho, top-50 progenitor root purity, Hodge `gradient_fraction` & `backflow`)
      4. Mature negative control (`pbmc68k_ctrl`: mean |net|, max |net|, R2_grad)
      5. Cross-seed velocity agreement (3 independent seeds)
      6. Runtime (s) and peak RAM/VRAM (MB)
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
from benchmarks.common.paths import BENCH_ROOT as _BENCH_ROOT, SCRATCH_DIR as _SCRATCH_DIR  # noqa: E402

import itertools
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.neighbors import NearestNeighbors

import pathvelo as pv
from benchmarks.common.gastrulation_atlas import CANONICAL_TRANS as ATLAS_TRANS, RAW as ATLAS_RAW
from benchmarks.common.datasets_14 import build_ensg_map

warnings.filterwarnings("ignore")

ROOT = _BENCH_ROOT
DATA = ROOT / "data"
HUANG = ROOT / "cache/huang"
OUT_DIR = ROOT / "results/baselines"

PANCREAS_TRANS = [
    ("Ductal", "Ngn3 low EP"),
    ("Ngn3 low EP", "Ngn3 high EP"),
    ("Ngn3 high EP", "Pre-endocrine"),
    ("Pre-endocrine", "Alpha"),
    ("Pre-endocrine", "Beta"),
    ("Pre-endocrine", "Delta"),
    ("Pre-endocrine", "Epsilon"),
]
ERY_TRANS = [
    ("Blood progenitors 1", "Blood progenitors 2"),
    ("Blood progenitors 2", "Erythroid1"),
    ("Erythroid1", "Erythroid2"),
    ("Erythroid2", "Erythroid3"),
]
G75_TRANS = [
    ("Epiblast", "Primitive Streak"),
    ("Primitive Streak", "Nascent mesoderm"),
    ("Epiblast", "Rostral neurectoderm"),
    ("Haematoendothelial progenitors", "Blood progenitors 1"),
    ("Blood progenitors 1", "Blood progenitors 2"),
]


def _ref_knn(ad_raw: sc.AnnData, k: int = 20, batch_key: str | None = None) -> np.ndarray:
    """Deterministic reference kNN (k=20) on log1p total expression PCA (50 PCs).

    Used ONLY to define a shared, method-independent cell boundary & in-cluster
    neighborhood for CBDir and ICVCoh evaluation so no baseline can game boundary
    cell definitions.
    """
    ad = ad_raw.copy()
    x = ad.layers["unspliced"] + ad.layers["spliced"]
    totals = np.asarray(x.sum(axis=1)).ravel()
    factors = np.median(totals) / np.where(totals > 0, totals, 1.0)
    ad.X = (sp.diags(factors) @ x).tocsr().astype(np.float32) if sp.issparse(x) else (x * factors[:, None]).astype(np.float32)
    sc.pp.log1p(ad)
    sc.pp.highly_variable_genes(ad, n_top_genes=min(2000, ad.n_vars))
    ad = ad[:, ad.var["highly_variable"]].copy()
    n_pcs = min(50, ad.n_vars - 1, ad.n_obs - 1)
    sc.pp.pca(ad, n_comps=n_pcs)
    xpca = np.asarray(ad.obsm["X_pca"], np.float32)
    _, idx = NearestNeighbors(n_neighbors=min(k + 1, ad.n_obs), n_jobs=-1).fit(xpca).kneighbors(xpca)
    out = np.empty((ad.n_obs, k), dtype=np.int64)
    for i in range(ad.n_obs):
        row = idx[i][idx[i] != i]
        out[i] = row[:k] if len(row) >= k else np.pad(row, (0, k - len(row)), mode="edge")
    return out, xpca


from benchmarks.common.huang_loader import ALL_DATASETS, CORE_DATASETS, HUANG_HELDOUT_DATASETS, load_raw_dataset


def load_raw_stage1(name: str) -> dict:
    """Return raw AnnData + fixed evaluation metadata for any of the 15 benchmark datasets."""
    ad, key, bkey = load_raw_dataset(name)
    true_roots: set[str] = set()
    true_num: np.ndarray | None = None
    gmt = ROOT / "gene_sets/general_panel.gmt"
    kind = "lineage"

    if name == "pancreas":
        trans = PANCREAS_TRANS
        true_roots = {"Ductal"}
        gmt = ROOT / "gene_sets/pancreas_panel.gmt"
    elif name in ("erythroid_full", "erythroid_batch2"):
        trans = ERY_TRANS
        true_roots = {"Blood progenitors 1"}
        omap = {"Blood progenitors 1": 0, "Blood progenitors 2": 1, "Erythroid1": 2, "Erythroid2": 3, "Erythroid3": 4}
        true_num = np.array([omap.get(str(x), np.nan) for x in ad.obs[key]], float)
    elif name == "gastrulation_e75":
        trans = G75_TRANS
        true_roots = {"Epiblast"}
    elif name == "bonemarrow":
        trans = None
        true_roots = {"HSC_1", "HSC_2"}
        true_num = ad.obs["palantir_pseudotime"].to_numpy(float)
    elif name == "pbmc68k_ctrl":
        trans = []
        kind = "control"
    elif name == "gastrulation_atlas":
        trans = ATLAS_TRANS
        true_roots = {"Epiblast"}
        smap = {f"E{v}": float(v) for v in ["6.5", "6.75", "7.0", "7.25", "7.5", "7.75", "8.0", "8.25", "8.5"]}
        true_num = np.array([smap.get(str(x), np.nan) for x in ad.obs["stage"].astype(str)], float)
    elif name == "forebrain":
        trans = [
            ("Radial glia", "Neuroblast"),
            ("Neuroblast", "Immature neuron"),
            ("Immature neuron", "Neuron"),
        ]
        true_roots = {"Radial glia"}
    elif name == "retina":
        trans = [
            ("Progenitor", "Neuroblast"),
            ("Neuroblast", "RGC"),
            ("Neuroblast", "AC/HC"),
            ("Neuroblast", "PR"),
        ]
        true_roots = {"Progenitor"}
    elif name == "hindbrain_pons":
        trans = [("OPCs", "COPs"), ("COPs", "NFOLs"), ("NFOLs", "MFOLs")]
        true_roots = {"OPCs"}
    elif name == "small_intestine":
        trans = [
            ("Stem", "TA.Early"),
            ("TA.Early", "Enterocyte.Progenitor.Early"),
            ("Enterocyte.Progenitor.Early", "Enterocyte.Progenitor.Late"),
            ("Enterocyte.Progenitor.Late", "Enterocyte.Immature.Proximal"),
            ("Enterocyte.Progenitor.Late", "Enterocyte.Immature.Distal"),
            ("Enterocyte.Immature.Proximal", "Enterocyte.Mature.Proximal"),
            ("Enterocyte.Immature.Distal", "Enterocyte.Mature.Distal"),
            ("Stem", "Goblet"),
            ("Stem", "Paneth"),
            ("Stem", "Endocrine"),
            ("Stem", "Tuft"),
        ]
        true_roots = {"Stem"}
    elif name == "hematopoiesis":
        trans = [
            ("Undifferentiated", "Neutrophil"),
            ("Undifferentiated", "Neu-like-monocyte"),
            ("Undifferentiated", "DC-like-monocyte"),
            ("Undifferentiated", "Baso"),
            ("Undifferentiated", "Meg"),
            ("Undifferentiated", "Mast"),
            ("Undifferentiated", "Erythroid"),
        ]
        true_roots = {"Undifferentiated"}
    elif name == "dentategyrus":
        trans = [
            ("nIPC", "Neuroblast"),
            ("Neuroblast", "Granule immature"),
            ("Granule immature", "Granule mature"),
            ("Radial Glia-like", "Astrocytes"),
            ("OPC", "OL"),
        ]
        true_roots = {"nIPC", "Radial Glia-like"}
    elif name == "scnt_neurons":
        trans = [("0", "15"), ("15", "30"), ("30", "60"), ("60", "120")]
        true_roots = {"0"}
        true_num = pd.to_numeric(ad.obs[key].astype(str), errors="coerce").to_numpy(float)
        kind = "timecourse"
    elif name == "fucci_rpe1":
        trans = [("Q1", "Q2"), ("Q2", "Q3"), ("Q3", "Q4"), ("Q4", "Q1")]
        kind = "cycle"
    elif name == "rpe_phase":
        trans = [("G1", "S"), ("S", "G2M"), ("G2M", "G1")]
        kind = "cycle"
    else:
        raise ValueError(f"Unknown Stage-1 dataset: {name}")

    ad.var_names_make_unique()
    ad.obs_names_make_unique()
    ref_knn, ref_pca = _ref_knn(ad, k=20, batch_key=bkey)
    labels = ad.obs[key].astype(str).to_numpy()

    if trans is None and name == "bonemarrow":
        nb10 = ref_knn[:, :10]
        pt = ad.obs["palantir_pseudotime"].to_numpy(float)
        med = {c: float(np.median(pt[labels == c])) for c in np.unique(labels)}
        trans = sorted(
            [
                (a, b)
                for a in med
                for b in med
                if a != b and med[b] - med[a] > 0.02 and (labels[nb10[labels == a]] == b).any(1).sum() >= 30
            ],
            key=lambda ab: (med[ab[0]], med[ab[1]]),
        )
    elif kind != "control":
        trans = [
            (a, b)
            for a, b in trans
            if np.any(labels == a)
            and int((labels[ref_knn[labels == a]] == b).any(1).sum()) >= 10
        ]

    return {
        "name": name,
        "adata": ad,
        "cluster_key": key,
        "labels": labels,
        "transitions": trans,
        "batch_key": bkey,
        "true_roots": true_roots,
        "true_num": true_num,
        "gmt": gmt,
        "kind": kind,
        "ref_knn": ref_knn,
        "ref_pca": ref_pca,
    }


def _cosine_cbdir(
    state: np.ndarray,
    velocity: np.ndarray,
    labels: np.ndarray,
    knn: np.ndarray,
    transitions: list[tuple[str, str]],
) -> tuple[dict, float, float]:
    """Compute Huang CBDir (`score`), reverse control, and anti-symmetric `net` on fixed knn."""
    X = np.asarray(state, np.float32)
    V = np.asarray(velocity, np.float32)
    # Replace NaNs (e.g., scVelo dynamical unfitted genes) with 0 so valid genes still contribute cleanly
    valid_cols = np.isfinite(V).all(axis=0) & (np.abs(V).sum(axis=0) > 0)
    if valid_cols.sum() == 0:
        return {}, 0.0, 0.0
    X = X[:, valid_cols]
    V = V[:, valid_cols]
    v_norm = np.linalg.norm(V, axis=1, keepdims=True)
    v_hat = np.divide(V, np.maximum(v_norm, 1e-12))

    def one_way(src_cl: str, dst_cl: str) -> float:
        idx = np.flatnonzero(labels == src_cl)
        if len(idx) == 0:
            return np.nan
        scores = []
        for i in idx:
            nbrs = knn[i]
            hit = nbrs[labels[nbrs] == dst_cl]
            if len(hit) == 0:
                continue
            d = X[hit] - X[i]
            dn = np.linalg.norm(d, axis=1)
            ok = dn > 1e-12
            if not np.any(ok):
                continue
            cos = (d[ok] @ v_hat[i]) / dn[ok]
            scores.append(float(np.mean(cos)))
        return float(np.mean(scores)) if scores else np.nan

    per_t = {}
    for a, b in transitions:
        sc_fwd = one_way(a, b)
        sc_rev = one_way(b, a)
        if np.isfinite(sc_fwd) and np.isfinite(sc_rev):
            per_t[f"{a}->{b}"] = {
                "score": round(sc_fwd, 4),
                "reverse": round(sc_rev, 4),
                "net": round(0.5 * (sc_fwd - sc_rev), 4),
            }
    if not per_t:
        return {}, 0.0, 0.0
    mean_cbdir = float(np.mean([r["score"] for r in per_t.values()]))
    mean_net = float(np.mean([r["net"] for r in per_t.values()]))
    return per_t, mean_cbdir, mean_net


def _icvcoh(state: np.ndarray, velocity: np.ndarray, labels: np.ndarray, knn: np.ndarray) -> float:
    """Huang et al. In-Cluster Velocity Coherence (ICVCoh)."""
    V = np.asarray(velocity, np.float32)
    valid_cols = np.isfinite(V).all(axis=0) & (np.abs(V).sum(axis=0) > 0)
    if valid_cols.sum() == 0:
        return 0.0
    V = V[:, valid_cols]
    vn = np.linalg.norm(V, axis=1, keepdims=True)
    vh = np.divide(V, np.maximum(vn, 1e-12))
    # Subsample up to 10,000 cells for atlas speed
    n = len(labels)
    idx = np.arange(n) if n <= 10_000 else np.linspace(0, n - 1, 10_000, dtype=int)
    vals = []
    for i in idx:
        nbrs = knn[i]
        same = nbrs[labels[nbrs] == labels[i]]
        if len(same) > 0:
            vals.append(float(np.mean(vh[same] @ vh[i])))
    return float(np.mean(vals)) if vals else 0.0


def evaluate_velocity(
    ds: dict,
    state: np.ndarray,
    velocity: np.ndarray,
    *,
    space_label: str = "gene",
    runtime_s: float = np.nan,
    peak_mem_mb: float = np.nan,
) -> dict:
    """Evaluate one (state, velocity) pair across all Huang/VeloBench axes."""
    labels = ds["labels"]
    knn = ds["ref_knn"]
    ref_pca = ds["ref_pca"]
    kind = ds["kind"]

    valid_cols = np.isfinite(velocity).all(axis=0) & (np.abs(velocity).sum(axis=0) > 0)
    n_valid_genes = int(valid_cols.sum())

    if kind == "control":
        # Adjacent mature cell-type pairs (>= 15 boundary cells)
        uniq = np.unique(labels)
        pairs = [
            (a, b)
            for a, b in itertools.combinations(uniq, 2)
            if int((labels[knn[labels == a]] == b).any(1).sum()) >= 15
            and int((labels[knn[labels == b]] == a).any(1).sum()) >= 15
        ]
        per_t, mean_cbdir, _ = _cosine_cbdir(state, velocity, labels, knn, pairs)
        abs_nets = [abs(r["net"]) for r in per_t.values()]
        res = {
            "space": space_label,
            "n_valid_features": n_valid_genes,
            "n_pairs": len(per_t),
            "null_mean_abs_net": round(float(np.mean(abs_nets)), 4) if abs_nets else np.nan,
            "null_max_abs_net": round(float(np.max(abs_nets)), 4) if abs_nets else np.nan,
            "icvcoh": round(_icvcoh(state, velocity, labels, knn), 4),
            "runtime_s": round(float(runtime_s), 2) if np.isfinite(runtime_s) else None,
            "peak_mem_mb": round(float(peak_mem_mb), 1) if np.isfinite(peak_mem_mb) else None,
        }
    else:
        per_t, mean_cbdir, mean_net = _cosine_cbdir(state, velocity, labels, knn, ds["transitions"])
        fwd = sum(1 for r in per_t.values() if r["net"] > 0.05)
        bwd = sum(1 for r in per_t.values() if r["net"] < -0.05)
        res = {
            "space": space_label,
            "n_valid_features": n_valid_genes,
            "n_trans": len(per_t),
            "fwd": fwd,
            "bwd": bwd,
            "cbdir_mean": round(mean_cbdir, 4),
            "net_mean": round(mean_net, 4),
            "net_min": round(min(r["net"] for r in per_t.values()), 4) if per_t else np.nan,
            "icvcoh": round(_icvcoh(state, velocity, labels, knn), 4),
            "runtime_s": round(float(runtime_s), 2) if np.isfinite(runtime_s) else None,
            "peak_mem_mb": round(float(peak_mem_mb), 1) if np.isfinite(peak_mem_mb) else None,
            "per_trans": per_t,
        }

    # Global Hodge pseudotime on the shared ref_pca manifold using this model's velocity!
    if n_valid_genes >= 2:
        import anndata as ad_mod

        Xv = np.asarray(state[:, valid_cols], np.float32)
        Vv = np.asarray(velocity[:, valid_cols], np.float32)
        tmp = ad_mod.AnnData(
            X=Xv,
            obs=pd.DataFrame({"label": labels}),
            layers={"Ms": Xv, "velocity": Vv},
            obsm={"X_pathvelo": Xv, "velocity_gp": Vv, "X_pca": ref_pca},
        )
        # Note: space_label == "program" uses unstandardized program coordinates (matching
        # rescore_hodge_stats.py / Table 1), whereas "program_pinv" / "program_full" uses
        # per-dimension variance-standardized Hodge scoring (space="gene", Table S6 top block).
        pt_space = "program" if space_label == "program" else "gene"
        df_pt = pv.tl.pseudotime(tmp, space=pt_space, knn_rep="X_pca", n_neighbors=30)
        meta = tmp.uns["pathvelo_pseudotime"]
        pt = df_pt["pathvelo_pseudotime"].to_numpy(float)
        pr = df_pt["root_prob"].to_numpy(float)
        res["hodge_r2_grad"] = round(float(meta["gradient_fraction"]), 4)
        res["hodge_backflow"] = round(float(meta["backflow_fraction"]), 4)
        res["hodge_wrap"] = round(float(meta.get("wrap_fraction", 0.0)), 4)
        if kind == "cycle" and ds["name"] == "fucci_rpe1" and "Cell_cycle_relativePos" in ds["adata"].obs:
            pos = ds["adata"].obs["Cell_cycle_relativePos"].to_numpy(float)
            theta = 2.0 * np.pi * pos
            nb10 = knn[:, :10]
            dth = np.arctan2(np.sin(theta[nb10] - theta[:, None]), np.cos(theta[nb10] - theta[:, None]))
            diff = Xv[nb10] - Xv[:, None, :]
            dn = np.linalg.norm(diff, axis=-1)
            vn = np.linalg.norm(Vv, axis=-1, keepdims=True)
            cos = (diff * Vv[:, None, :]).sum(-1) / np.maximum(dn * vn, 1e-12)
            scores_c = (cos * np.sign(dth)).mean(-1)
            res["circ_pct_fwd"] = round(float((scores_c > 0).mean() * 100.0), 1)
        elif kind not in ("control", "cycle"):
            aucs, pf = [], 0
            for a, b in ds["transitions"]:
                ta, tb = pt[labels == a], pt[labels == b]
                if len(ta) and len(tb):
                    aucs.append(float(mannwhitneyu(tb, ta).statistic / (len(ta) * len(tb))))
                    if np.median(tb) > np.median(ta):
                        pf += 1
            res["pt_fwd"] = f"{pf}/{len(aucs)}"
            res["pt_auc"] = round(float(np.mean(aucs)), 4) if aucs else np.nan
            if ds["true_num"] is not None:
                ok = np.isfinite(ds["true_num"]) & np.isfinite(pt)
                res["pt_spearman"] = round(float(spearmanr(pt[ok], ds["true_num"][ok]).statistic), 4)
            if ds["true_roots"]:
                top50 = np.argsort(-pr)[:50]
                res["root50_purity"] = round(float(np.mean([labels[i] in ds["true_roots"] for i in top50])), 4)
    return res


def cross_seed_agreement(runs: list[tuple[np.ndarray, list[str]]]) -> float | None:
    """Mean per-cell cosine similarity between pairs of independent seeds on shared valid genes."""
    if len(runs) < 2:
        return None
    pair_vals = []
    for (v1, g1), (v2, g2) in itertools.combinations(runs, 2):
        idx2 = {g: i for i, g in enumerate(g2)}
        shared_1, shared_2 = [], []
        for i, g in enumerate(g1):
            if g in idx2:
                shared_1.append(i)
                shared_2.append(idx2[g])
        if len(shared_1) < 5:
            continue
        a = np.asarray(v1[:, shared_1], np.float32)
        b = np.asarray(v2[:, shared_2], np.float32)
        ok = np.isfinite(a).all(0) & np.isfinite(b).all(0) & (np.abs(a).sum(0) > 0) & (np.abs(b).sum(0) > 0)
        if ok.sum() < 5:
            continue
        a, b = a[:, ok], b[:, ok]
        num = (a * b).sum(1)
        den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        valid_c = den > 1e-12
        if np.any(valid_c):
            pair_vals.append(float(np.mean(num[valid_c] / den[valid_c])))
    return round(float(np.mean(pair_vals)), 4) if pair_vals else None


def save_run(dataset: str, method: str, seed: int, state: np.ndarray, velocity: np.ndarray, var_names: list[str], runtime_s: float, peak_mem_mb: float, extra_metrics: dict | None = None):
    d = OUT_DIR / dataset
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        d / f"{method}_seed{seed}.npz",
        state=np.asarray(state, np.float32),
        velocity=np.asarray(velocity, np.float32),
        var_names=np.asarray(var_names, dtype=object),
        runtime_s=np.float64(runtime_s),
        peak_mem_mb=np.float64(peak_mem_mb),
    )
    if extra_metrics is not None:
        (d / f"{method}_seed{seed}.json").write_text(json.dumps(extra_metrics, indent=2))
