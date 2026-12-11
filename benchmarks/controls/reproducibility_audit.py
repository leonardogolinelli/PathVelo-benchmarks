"""Standalone reproducible audits saving permanent JSONs for:
  1. Mouse pancreas pinv non-member |contribution| share across all 68 programs.
  2. Full 3-batch Erythroid Erythroid3 Heme Metabolism velocity breakdown by sequencing.batch.
  3. True separate-kNN-graph held-out R^2_val check (zero shared train/test smoothing)
     on BOTH pure i.i.d. Poisson noise (r=12 & r='auto') and real Mouse Pancreas (r='auto').

Outputs:
  results/audit_nonmember_and_erythroid_lobes.json
  results/audit_separate_knn_r2_val.json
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
from pathlib import Path

import anndata as ad_mod
import numpy as np
import torch

from benchmarks.common.eval_common import load_raw_stage1
import pathvelo as pv

ROOT = _BENCH_ROOT
OUT_AUDIT = ROOT / "results/audit_nonmember_and_erythroid_lobes.json"
OUT_SEPKNN = ROOT / "results/audit_separate_knn_r2_val.json"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def audit_pancreas_nonmember() -> dict:
    ds = load_raw_stage1("pancreas")
    ad = ds["adata"].copy()
    pv.pp.preprocess(ad, ds["gmt"], batch_key=ds["batch_key"], n_unannotated=0)
    m = pv.PathVelo(ad, batch_key=ds["batch_key"], seed=0, device=DEV)
    m.fit(seed=0, verbose=False)
    m.annotate()
    shares = []
    for pname in m.program_names:
        df = m.program_contributions(pname)
        tot = float(df["contribution"].abs().sum())
        nonmem = float(df.loc[~df["member"], "contribution"].abs().sum())
        shares.append(nonmem / tot if tot > 1e-12 else 0.0)
    arr = np.asarray(shares, dtype=float)
    res = {
        "n_programs": len(shares),
        "median_pct": round(float(np.median(arr) * 100.0), 1),
        "q25_pct": round(float(np.percentile(arr, 25) * 100.0), 1),
        "q75_pct": round(float(np.percentile(arr, 75) * 100.0), 1),
        "min_pct": round(float(arr.min() * 100.0), 1),
        "max_pct": round(float(arr.max() * 100.0), 1),
    }
    print("Pancreas pinv non-member |contribution| share:", res, flush=True)
    return res


def audit_erythroid3_lobes() -> dict:
    ds = load_raw_stage1("erythroid_full")
    ad = ds["adata"].copy()
    pv.pp.preprocess(ad, ds["gmt"], batch_key=ds["batch_key"], n_unannotated=0)
    m = pv.PathVelo(ad, batch_key=ds["batch_key"], seed=0, device=DEV)
    m.fit(seed=0, verbose=False)
    m.annotate()
    heme_idx = [i for i, p in enumerate(m.program_names) if "heme" in p.lower()][0]
    heme_name = m.program_names[heme_idx]
    v_heme = np.asarray(ad.obsm["velocity_gp"][:, heme_idx], dtype=float)
    labels = ds["labels"]
    batches = ad.obs["sequencing.batch"].astype(str).to_numpy()
    ery3 = labels == "Erythroid3"
    by_batch = {}
    for b in sorted(np.unique(batches[ery3])):
        vals = v_heme[ery3 & (batches == b)]
        by_batch[b] = {
            "n_cells": int(len(vals)),
            "mean": round(float(vals.mean()), 3),
            "median": round(float(np.median(vals)), 3),
            "q25": round(float(np.percentile(vals, 25)), 3),
            "q75": round(float(np.percentile(vals, 75)), 3),
        }
    res = {"program": heme_name, "ery3_n_total": int(ery3.sum()), "by_batch": by_batch}
    print("Erythroid3 Heme velocity by batch:", res, flush=True)
    return res


def _separate_knn_bi_cv(
    ad_raw: ad_mod.AnnData,
    gene_sets,
    *,
    n_residual: int | str,
    min_shared_counts: int = 20,
    n_top_genes: int = 2000,
    epochs_vae: int = 80,
    epochs_velocity: int = 40,
    seed: int = 0,
) -> dict:
    """Split raw counts 80/20 BEFORE any kNN smoothing, preprocess train & val separately."""
    N = ad_raw.n_obs
    perm = np.random.default_rng(seed + 31).permutation(N)
    n_val = max(50, int(0.2 * N))
    val_idx = np.sort(perm[:n_val])
    tr_idx = np.sort(perm[n_val:])

    # 1. Shared-kNN (standard PathVelo API) for direct comparison
    ad_sh = ad_raw.copy()
    pv.pp.preprocess(ad_sh, gene_sets=gene_sets, min_shared_counts=min_shared_counts, n_top_genes=n_top_genes)
    m_sh = pv.PathVelo(ad_sh, seed=seed, device=DEV)
    m_sh.fit(epochs_vae=epochs_vae, epochs_velocity=epochs_velocity, seed=seed, verbose=False)
    m_sh.annotate()
    res_sh = m_sh.fit_residual_programs(n_residual=n_residual, seed=seed, annotate=False)

    # 2. Separate-kNN: filter/select genes on TRAIN ONLY, smooth TRAIN and VAL independently!
    ad_tr = ad_raw[tr_idx].copy()
    pv.pp.preprocess(ad_tr, gene_sets=gene_sets, min_shared_counts=min_shared_counts, n_top_genes=n_top_genes)
    sel_genes = list(ad_tr.var_names)

    ad_val = ad_raw[val_idx, sel_genes].copy()
    # Apply identical shared (u+s) library-size normalization & independent within-val kNN smoothing
    u_v = np.asarray(ad_val.layers["unspliced"].toarray() if hasattr(ad_val.layers["unspliced"], "toarray") else ad_val.layers["unspliced"], dtype=np.float32)
    s_v = np.asarray(ad_val.layers["spliced"].toarray() if hasattr(ad_val.layers["spliced"], "toarray") else ad_val.layers["spliced"], dtype=np.float32)
    tot_v = u_v.sum(1) + s_v.sum(1)
    med_v = float(np.median(tot_v[tot_v > 0])) if (tot_v > 0).any() else 1.0
    fac_v = np.where(tot_v > 0, med_v / np.maximum(tot_v, 1e-8), 1.0).astype(np.float32)
    import scanpy as sc

    ad_val.layers["unspliced"] = u_v * fac_v[:, None]
    ad_val.layers["spliced"] = s_v * fac_v[:, None]
    ad_val.X = np.log1p(ad_val.layers["unspliced"] + ad_val.layers["spliced"])
    n_pcs = min(100, ad_val.n_obs - 1, ad_val.n_vars - 1)
    sc.pp.pca(ad_val, n_comps=n_pcs)
    pv.pp.neighbor_graph(ad_val, n_neighbors=30)
    pv.pp.moments(ad_val)
    pv.pp.knn_indices(ad_val, k=20)
    ad_val.varm["mask"] = ad_tr.varm["mask"].copy()
    ad_val.uns["terms"] = list(ad_tr.uns["terms"])

    m_tr = pv.PathVelo(ad_tr, seed=seed, device=DEV)
    m_tr.fit(epochs_vae=epochs_vae, epochs_velocity=epochs_velocity, seed=seed, verbose=False)
    m_tr.annotate()
    res_tr = m_tr.fit_residual_programs(n_residual=n_residual, seed=seed, annotate=False)

    r = int(res_tr["n_residual"])
    gscale = m_tr.gene_scale.astype(np.float32)
    x_val = (np.asarray(ad_val.layers["Mu"], np.float32) + np.asarray(ad_val.layers["Ms"], np.float32)) / gscale[None, :]
    out_val = m_tr.get_outputs(ad_val)
    w_ann = m_tr.module.decoder.weight.detach().cpu().numpy().astype(np.float32)
    b_ann = m_tr.module.decoder.linear.bias.detach().cpu().numpy().astype(np.float32)
    r_val_full = x_val - b_ann[None, :] - out_val["latent"] @ w_ann.T
    x_var_val = np.maximum(x_val.var(axis=0), 1e-12)
    mse_before = (r_val_full ** 2).mean(axis=0)
    r2_sep_before = float(np.median(1.0 - mse_before / x_var_val))

    if r == 0:
        r2_sep_after = r2_sep_before
    else:
        w_res = np.asarray(res_tr["loadings"], np.float32)
        x_tr = (np.asarray(ad_tr.layers["Mu"], np.float32) + np.asarray(ad_tr.layers["Ms"], np.float32)) / gscale[None, :]
        out_tr = m_tr.get_outputs(ad_tr)
        r_tr_full = x_tr - b_ann[None, :] - out_tr["latent"] @ w_ann.T
        u_q, s_q, _ = np.linalg.svd(w_ann, full_matrices=False)
        q_b = u_q[:, s_q > 1e-6 * max(float(s_q[0]), 1.0)]
        r_tr_orth = r_tr_full - (r_tr_full @ q_b) @ q_b.T if q_b.shape[1] > 0 else r_tr_full
        r_tr_mean = r_tr_orth.mean(axis=0, keepdims=True)
        r_val_centered = r_val_full - r_tr_mean
        g_idx = np.arange(len(sel_genes))
        pred = np.zeros_like(r_val_full)
        eye_r = np.eye(r, dtype=np.float32)
        for fold in (0, 1):
            obs_g = (g_idx % 2) == fold
            pred_g = ~obs_g
            wo = w_res[obs_g]
            z_hat = r_val_centered[:, obs_g] @ wo @ np.linalg.inv(wo.T @ wo + 1e-2 * eye_r)
            pred[:, pred_g] = z_hat @ w_res[pred_g].T
        mse_after = ((r_val_full - pred) ** 2).mean(axis=0)
        r2_sep_after = float(np.median(1.0 - mse_after / x_var_val))

    return {
        "n_residual_shared": int(res_sh["n_residual"]),
        "shared_knn_r2_val_before": round(float(res_sh["r2_val_before"]), 4),
        "shared_knn_r2_val_after": round(float(res_sh["r2_val_after"]), 4),
        "shared_knn_delta": round(float(res_sh["r2_val_after"] - res_sh["r2_val_before"]), 4),
        "n_residual_separate": r,
        "separate_knn_r2_val_before": round(r2_sep_before, 4),
        "separate_knn_r2_val_after": round(r2_sep_after, 4),
        "separate_knn_delta": round(r2_sep_after - r2_sep_before, 4),
    }


def audit_separate_knn() -> dict:
    # 1. Pure i.i.d. Poisson noise (N=2500, G=400)
    rng = np.random.default_rng(0)
    N, G = 2500, 400
    u = rng.poisson(2.0, size=(N, G)).astype(np.float32)
    s = rng.poisson(4.0, size=(N, G)).astype(np.float32)
    ad_noise = ad_mod.AnnData(X=(u + s).copy(), layers={"unspliced": u, "spliced": s})
    ad_noise.var_names = [f"G{i}" for i in range(G)]
    gs_noise = {f"P{k}": [f"G{i}" for i in range(k * 25, min(G, k * 25 + 40))] for k in range(12)}
    noise_r12 = _separate_knn_bi_cv(
        ad_noise, gs_noise, n_residual=12, min_shared_counts=1, n_top_genes=G, epochs_vae=40, epochs_velocity=15
    )
    noise_auto = _separate_knn_bi_cv(
        ad_noise, gs_noise, n_residual="auto", min_shared_counts=1, n_top_genes=G, epochs_vae=40, epochs_velocity=15
    )
    print("Separate-kNN noise r=12:", noise_r12, flush=True)
    print("Separate-kNN noise auto:", noise_auto, flush=True)

    # 2. Real Mouse Pancreas (pancreas_panel.gmt)
    ds_p = load_raw_stage1("pancreas")
    panc_auto = _separate_knn_bi_cv(
        ds_p["adata"].copy(), ds_p["gmt"], n_residual="auto", min_shared_counts=20, n_top_genes=2000, epochs_vae=80, epochs_velocity=40
    )
    print("Separate-kNN Pancreas auto:", panc_auto, flush=True)
    return {
        "pure_poisson_noise_r12": noise_r12,
        "pure_poisson_noise_auto": noise_auto,
        "pancreas_auto": panc_auto,
    }


def main():
    t0 = time.time()
    audit_res = {
        "pancreas_pinv_nonmember_share": audit_pancreas_nonmember(),
        "erythroid3_heme_velocity_by_batch": audit_erythroid3_lobes(),
        "runtime_s": round(time.time() - t0, 1),
    }
    OUT_AUDIT.write_text(json.dumps(audit_res, indent=2))
    print(f"Saved {OUT_AUDIT}", flush=True)

    t1 = time.time()
    sep_res = audit_separate_knn()
    sep_res["runtime_s"] = round(time.time() - t1, 1)
    OUT_SEPKNN.write_text(json.dumps(sep_res, indent=2))
    print(f"Saved {OUT_SEPKNN}", flush=True)


if __name__ == "__main__":
    main()
