"""Phase 2 (3): Fixed residual-program benchmark (B7 unsmoothed-Horn + zero-leakage bi-CV R^2)
plus rank-matched PCA/NMF ablation on Hallmark residuals and pure Poisson noise verification.

Addresses Code Review B7 & Peer Reviews 1 (M5), 2 (B4), 3 (O8):
  Part 0 — Pure Poisson noise (2,500 cells x 400 genes, smoothed through preprocess):
           verifies r_auto == 0 under fixed centered + unsmoothed-residual Horn gating.
  Part A — All 15 benchmark datasets (14 non-atlas + 89,267-cell atlas, seed=0) plus 3-seed
           stability on Core 4 through fixed `fit_residual_programs("auto", max_residual=12)`,
           recording r_auto, in-sample r2_before/r2_after, held-out bi-CV r2_val_before/after,
           and fixed Hodge R^2_grad & PT AUC.
  Part B — 4 canonical held-out pathway recoveries with fixed auto rank & held-out r2_val.
  Part C — Hallmark de novo discovery (Pancreas + scNT-seq 4sU KCl Neurons) with fixed auto rank,
           held-out r2_val, in-panel r2_before, AND rank-matched PCA & NMF baselines on the exact
           same orthogonal residual matrix R_perp (comparing ORA hits, velocity coherence, and
           held-out bi-CV R^2).

Saves results/phase2_residual_fixed_benchmark.json (~12-15 min GPU, ~2-3 GB VRAM).
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
from benchmarks.common.paths import BENCH_ROOT as _BENCH_ROOT, SCRATCH_DIR as _SCRATCH_DIR  # noqa: E402

import gc
import itertools
import json
import sys
import time
import warnings
from pathlib import Path

import anndata as ad_mod
import numpy as np
import scanpy as sc
import torch
from scipy.stats import hypergeom, spearmanr
from sklearn.decomposition import NMF
from sklearn.metrics import roc_auc_score

import pathvelo as pv

from benchmarks.common.eval_common import evaluate_velocity, load_raw_stage1

warnings.filterwarnings("ignore")

ROOT = _BENCH_ROOT
OUT = ROOT / "results/phase2_residual_fixed_benchmark.json"
GMT_DIR = ROOT / "gene_sets"
DEV = "cuda" if torch.cuda.is_available() else "cpu"

NON_ATLAS_14 = [
    "pancreas",
    "erythroid_full",
    "gastrulation_e75",
    "bonemarrow",
    "forebrain",
    "retina",
    "hindbrain_pons",
    "small_intestine",
    "hematopoiesis",
    "dentategyrus",
    "scnt_neurons",
    "fucci_rpe1",
    "rpe_phase",
    "pbmc68k_ctrl",
]
STAB_DS = ["pancreas", "erythroid_full", "gastrulation_e75", "bonemarrow"]


def _dense(x) -> np.ndarray:
    return np.asarray(x.toarray() if hasattr(x, "toarray") else x, dtype=np.float32)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(p)
    out[order] = np.clip(ranked, 0.0, 1.0)
    return out


def _pack_ev(ev: dict, kind: str) -> dict:
    if kind == "control":
        return {
            "null_mean_abs_net": ev.get("null_mean_abs_net"),
            "null_max_abs_net": ev.get("null_max_abs_net"),
            "icvcoh": ev.get("icvcoh"),
            "hodge_r2_grad": ev.get("hodge_r2_grad"),
        }
    return {
        "net_mean": ev.get("net_mean"),
        "fwd": ev.get("fwd"),
        "bwd": ev.get("bwd"),
        "n_trans": ev.get("n_trans"),
        "icvcoh": ev.get("icvcoh"),
        "pt_auc": ev.get("pt_auc"),
        "pt_spearman": ev.get("pt_spearman"),
        "root50_purity": ev.get("root50_purity"),
        "hodge_r2_grad": ev.get("hodge_r2_grad"),
        "circ_pct_fwd": ev.get("circ_pct_fwd"),
    }


def _median_cosine(v1: np.ndarray, v2: np.ndarray) -> float:
    m = min(v1.shape[1], v2.shape[1])
    a, b = v1[:, :m].astype(np.float64), v2[:, :m].astype(np.float64)
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    ok = (na > 1e-12) & (nb > 1e-12)
    if not np.any(ok):
        return 0.0
    return float(np.median((a[ok] * b[ok]).sum(axis=1) / (na[ok] * nb[ok])))


def _save(payload: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))


def run_part_0_poisson_noise(payload: dict) -> None:
    if "part_0_poisson_noise" in payload:
        print("PART 0 already saved, resuming...", flush=True)
        return
    print("\n" + "=" * 80)
    print("PART 0: PURE POISSON NOISE RANK-SELECTION CHECK (2,500 x 400)")
    print("=" * 80, flush=True)
    rng = np.random.default_rng(0)
    n_cells, n_genes = 2500, 400
    s_raw = rng.poisson(lam=2.5, size=(n_cells, n_genes)).astype(np.float32)
    u_raw = rng.poisson(lam=1.0, size=(n_cells, n_genes)).astype(np.float32)
    genes = [f"G{i}" for i in range(n_genes)]
    ad = ad_mod.AnnData(X=s_raw.copy(), layers={"spliced": s_raw, "unspliced": u_raw})
    ad.var_names = genes
    gs = {f"P{k}": genes[k * 20 : (k + 1) * 20] for k in range(12)}
    pv.pp.preprocess(ad, gs, min_shared_counts=1, n_top_genes=n_genes, min_genes_per_program=5, n_unannotated=1)
    n_ann = int(ad.uns["n_annotated_programs"])
    ad.varm["mask"] = ad.varm["mask"][:, :n_ann].copy()
    ad.uns["terms"] = list(ad.uns["terms"][:n_ann])
    del ad.uns["n_annotated_programs"]

    m = pv.PathVelo(ad, seed=0, device=DEV)
    m.fit(epochs_vae=80, epochs_velocity=40, verbose=False)
    m.annotate()
    res = m.fit_residual_programs("auto", max_residual=12, seed=0)
    out0 = {
        "n_cells": int(ad.n_obs),
        "n_genes": int(ad.n_vars),
        "n_ann_programs": n_ann,
        "n_residual_auto": int(res["n_residual"]),
        "r2_before": round(float(res["r2_before"]), 4),
        "r2_after": round(float(res["r2_after"]), 4),
        "r2_val_before": round(float(res["r2_val_before"]), 4),
        "r2_val_after": round(float(res["r2_val_after"]), 4),
        "sigma_null": round(float(res["sigma_null"]), 3) if res["sigma_null"] is not None else None,
    }
    payload["part_0_poisson_noise"] = out0
    _save(payload)
    print("  Pure Poisson noise result:", out0, flush=True)


def run_part_a_15datasets(payload: dict) -> None:
    print("\n" + "=" * 80)
    print("PART A: FIXED fit_residual_programs('auto', max_residual=12) ACROSS 15 DATASETS")
    print("=" * 80, flush=True)
    per_ds = payload.setdefault("part_a_per_dataset", {})
    seed_vels: dict[str, dict[int, dict[str, np.ndarray]]] = {}

    for ds_name in NON_ATLAS_14 + ["gastrulation_atlas"]:
        if ds_name in per_ds and (ds_name not in STAB_DS or "stab3_res_subspace" in per_ds[ds_name]):
            print(f"  [{ds_name:18s}] already saved, resuming...", flush=True)
            continue
        ds = load_raw_stage1(ds_name)
        kind = ds["kind"]
        gmt = ds["gmt"]
        bkey = ds["batch_key"]
        seeds = (0, 1, 2) if ds_name in STAB_DS else (0,)
        seed_vels[ds_name] = {}

        for seed in seeds:
            t0 = time.perf_counter()
            ad = ds["adata"] if len(seeds) == 1 else ds["adata"].copy()
            if len(seeds) == 1 and ds_name == "gastrulation_atlas":
                ds["adata"] = None
            pv.pp.preprocess(ad, gmt, batch_key=bkey, n_unannotated=0)
            m = pv.PathVelo(ad, batch_key=bkey, seed=seed, device=DEV)
            m.fit(verbose=False)
            m.annotate()
            base_s = time.perf_counter() - t0

            t_r = time.perf_counter()
            res = m.fit_residual_programs("auto", max_residual=12, seed=seed)
            res_s = time.perf_counter() - t_r

            if ds_name in STAB_DS:
                seed_vels[ds_name][seed] = {
                    "ann_pinv": np.asarray(ad.obsm["velocity_gp"], np.float32),
                    "gene": np.asarray(ad.layers["velocity"], np.float32),
                    "w_res": np.asarray(res["loadings"], np.float32),
                    "v_res": np.asarray(res["velocity_gp"], np.float32),
                }

            if seed == 0:
                ev_g = evaluate_velocity(ds, _dense(ad.layers["Ms"]), ad.layers["velocity"], space_label="gene")
                ev_p = evaluate_velocity(ds, ad.obsm["X_pathvelo"], ad.obsm["velocity_gp"], space_label="program_pinv")
                ev_f = evaluate_velocity(ds, ad.obsm["X_pathvelo_full"], ad.obsm["velocity_gp_full"], space_label="program_full")
                vcoh = np.asarray(res["velocity_coherence"], float)
                vexp = np.asarray(res["variance_explained"], float)
                per_ds[ds_name] = {
                    "kind": kind,
                    "n_cells": int(ad.n_obs),
                    "n_vars": int(ad.n_vars),
                    "n_ann_programs": int(ad.obsm["X_pathvelo"].shape[1]),
                    "n_residual_auto": int(res["n_residual"]),
                    "r2_before": round(float(res["r2_before"]), 4),
                    "r2_after": round(float(res["r2_after"]), 4),
                    "r2_val_before": round(float(res["r2_val_before"]), 4),
                    "r2_val_after": round(float(res["r2_val_after"]), 4),
                    "max_orth_err": float(res["max_orth_err"]),
                    "sigma_null": round(float(res["sigma_null"]), 3) if res["sigma_null"] is not None else None,
                    "mean_vel_coherence": round(float(vcoh.mean()), 4) if len(vcoh) else 0.0,
                    "max_vel_coherence": round(float(vcoh.max()), 4) if len(vcoh) else 0.0,
                    "sum_var_explained": round(float(vexp.sum()), 4) if len(vexp) else 0.0,
                    "base_runtime_s": round(base_s, 2),
                    "residual_runtime_s": round(res_s, 2),
                    "total_runtime_s": round(base_s + res_s, 2),
                    "gene": _pack_ev(ev_g, kind),
                    "pinv_ann": _pack_ev(ev_p, kind),
                    "pinv_full": _pack_ev(ev_f, kind),
                }
                if kind == "control":
                    print(
                        f"  [{ds_name:18s}] r_auto={res['n_residual']:2d} | R2 {res['r2_before']:.2f}->{res['r2_after']:.2f} "
                        f"(val {res['r2_val_before']:.2f}->{res['r2_val_after']:.2f}) | "
                        f"gene |net|={ev_g['null_mean_abs_net']:.3f} full_pinv |net|={ev_f['null_mean_abs_net']:.3f} | t={base_s:.1f}s+{res_s:.1f}s",
                        flush=True,
                    )
                else:
                    print(
                        f"  [{ds_name:18s}] r_auto={res['n_residual']:2d} | R2 {res['r2_before']:.2f}->{res['r2_after']:.2f} "
                        f"(val {res['r2_val_before']:.2f}->{res['r2_val_after']:.2f}) | "
                        f"ann={ev_p['net_mean']:+.3f} -> full={ev_f['net_mean']:+.3f} PT={ev_f.get('pt_auc')} | t={base_s:.1f}s+{res_s:.1f}s",
                        flush=True,
                    )
                _save(payload)

        if ds_name in STAB_DS:
            pairs_ann, pairs_res, pairs_gene = [], [], []
            for s1, s2 in itertools.combinations(seeds, 2):
                d1, d2 = seed_vels[ds_name][s1], seed_vels[ds_name][s2]
                pairs_gene.append(_median_cosine(d1["gene"], d2["gene"]))
                pairs_ann.append(_median_cosine(d1["ann_pinv"], d2["ann_pinv"]))
                vr1 = d1["v_res"] @ d1["w_res"].T
                vr2 = d2["v_res"] @ d2["w_res"].T
                c_res = _median_cosine(vr1, vr2) if vr1.size and vr2.size else 1.0
                pairs_res.append(c_res)
            per_ds[ds_name]["stab3_gene"] = round(float(np.mean(pairs_gene)), 4)
            per_ds[ds_name]["stab3_ann_pinv"] = round(float(np.mean(pairs_ann)), 4)
            per_ds[ds_name]["stab3_res_subspace"] = round(float(np.mean(pairs_res)), 4)
            _save(payload)
        seed_vels.pop(ds_name, None)
        del ds
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    dir13 = [d for d in NON_ATLAS_14 if d != "pbmc68k_ctrl"]
    acyc11 = [d for d in dir13 if per_ds[d]["kind"] != "cycle"]
    summary = {
        "mean13_ann_pinv_net": round(float(np.mean([per_ds[d]["pinv_ann"]["net_mean"] for d in dir13])), 4),
        "mean13_full_pinv_net": round(float(np.mean([per_ds[d]["pinv_full"]["net_mean"] for d in dir13])), 4),
        "mean11_ann_pt_auc": round(float(np.mean([per_ds[d]["pinv_ann"]["pt_auc"] for d in acyc11])), 4),
        "mean11_full_pt_auc": round(float(np.mean([per_ds[d]["pinv_full"]["pt_auc"] for d in acyc11])), 4),
        "mean13_r2_before": round(float(np.mean([per_ds[d]["r2_before"] for d in dir13])), 4),
        "mean13_r2_after": round(float(np.mean([per_ds[d]["r2_after"] for d in dir13])), 4),
        "mean13_r2_val_before": round(float(np.mean([per_ds[d]["r2_val_before"] for d in dir13])), 4),
        "mean13_r2_val_after": round(float(np.mean([per_ds[d]["r2_val_after"] for d in dir13])), 4),
        "r_auto_per_dataset": {d: per_ds[d]["n_residual_auto"] for d in NON_ATLAS_14 + ["gastrulation_atlas"]},
        "median13_n_residual_auto": float(np.median([per_ds[d]["n_residual_auto"] for d in dir13])),
        "max15_orth_err": float(max(per_ds[d]["max_orth_err"] for d in per_ds)),
    }
    payload["part_a_summary"] = summary
    _save(payload)
    print("\n--- PART A SUMMARY ---", json.dumps(summary, indent=2), flush=True)


def _gene_rec(var_names: list[str], weights: np.ndarray, target_upper: set[str]) -> dict:
    scores = np.abs(np.asarray(weights, float))
    y = np.array([1 if g.upper() in target_upper else 0 for g in var_names], dtype=int)
    M, K = len(y), int(y.sum())
    if K == 0 or K == M:
        return {"n_bg": M, "n_target": K, "auroc": None, "top50_hits": 0, "ora_pval": 1.0}
    auroc = float(roc_auc_score(y, scores))
    n_top = min(50, M)
    hits = int(y[np.argsort(-scores)[:n_top]].sum())
    pval = float(hypergeom.sf(hits - 1, M, K, n_top)) if hits > 0 else 1.0
    return {"n_bg": M, "n_target": K, "auroc": round(auroc, 4), "top50_hits": hits, "ora_pval": pval}


def run_part_b_heldout(payload: dict) -> None:
    print("\n" + "=" * 80)
    print("PART B: HELD-OUT PATHWAY RECOVERY VIA FIXED fit_residual_programs('auto')")
    print("=" * 80, flush=True)
    cases = [
        ("pancreas_drop_beta", "pancreas", ["beta cells", "insulin secretion"], "beta cells"),
        ("pancreas_drop_cellcycle", "pancreas", ["g2-m", "g2m", "e2f", "mitotic", "cell cycle", "dna replication"], "g2-m"),
        ("erythroid_drop_heme", "erythroid_full", ["heme metabolism", "hemangioblast", "erythroid", "erythrocyte"], "heme metabolism"),
        ("bonemarrow_drop_erythroid", "bonemarrow", ["heme metabolism", "hemangioblast", "erythroid", "erythrocyte"], "heme metabolism"),
    ]
    out_b = payload.setdefault("part_b_heldout", {})
    for cid, ds_name, drop_subs, prim_sub in cases:
        ds = load_raw_stage1(ds_name)
        full_gs = pv.pp.read_gmt(ds["gmt"])
        ad_full = ds["adata"].copy()
        pv.pp.preprocess(ad_full, full_gs, batch_key=ds["batch_key"], n_unannotated=0)
        m_full = pv.PathVelo(ad_full, batch_key=ds["batch_key"], seed=0, device=DEV)
        m_full.fit(verbose=False)
        of = m_full.get_outputs()

        active_terms = list(m_full.program_names)
        dropped_active = [k for k in active_terms if any(s in k.lower() for s in drop_subs)]
        dropped_all = [k for k in full_gs if any(s in k.lower() for s in drop_subs)]
        primary_name = ([k for k in active_terms if prim_sub in k.lower()] or dropped_active)[0]
        prim_genes = {g.upper() for g in full_gs[primary_name]}
        all_drop_genes = {g.upper() for k in dropped_all for g in full_gs[k]}
        p_idx = m_full.program_names.index(primary_name)
        z_star, v_star = of["latent"][:, p_idx], of["velocity_gp"][:, p_idx]

        ad_drop = ad_full.copy()
        keep_cols = [i for i, t in enumerate(m_full.program_names) if t not in set(dropped_active)]
        ad_drop.varm["mask"] = ad_full.varm["mask"][:, keep_cols].copy()
        ad_drop.uns["terms"] = [m_full.program_names[i] for i in keep_cols]
        m_drop = pv.PathVelo(ad_drop, batch_key=ds["batch_key"], seed=0, device=DEV)
        m_drop.fit(verbose=False)
        m_drop.annotate()
        res = m_drop.fit_residual_programs("auto", max_residual=12, seed=0)

        Z_res, V_res, W_res = res["latent"], res["velocity_gp"], res["loadings"]
        if Z_res.shape[1] > 0:
            corrs = [abs(_corr(Z_res[:, j], z_star)) for j in range(Z_res.shape[1])]
            bj = int(np.argmax(corrs))
            z_rec = corrs[bj]
            v_rec = abs(_corr(V_res[:, bj], v_star))
            g_prim = _gene_rec(list(m_drop.var_names), W_res[:, bj], prim_genes)
            g_all = _gene_rec(list(m_drop.var_names), W_res[:, bj], all_drop_genes)
            top10 = [f"{m_drop.var_names[i]}({W_res[i, bj]:+.2f})" for i in np.argsort(-np.abs(W_res[:, bj]))[:10]]
        else:
            z_rec, v_rec, g_prim, g_all, top10 = 0.0, 0.0, {}, {}, []

        ev_full = evaluate_velocity(ds, ad_drop.obsm["X_pathvelo_full"], ad_drop.obsm["velocity_gp_full"], space_label="program_full")
        out_b[cid] = {
            "dataset": ds_name,
            "primary_target": primary_name,
            "n_residual_auto": int(res["n_residual"]),
            "full_pinv_net": ev_full["net_mean"],
            "full_pt_auc": ev_full["pt_auc"],
            "z_recovery": round(z_rec, 4),
            "v_recovery": round(v_rec, 4),
            "gene_rec_primary": g_prim,
            "gene_rec_all_dropped": g_all,
            "r2_before": round(float(res["r2_before"]), 4),
            "r2_after": round(float(res["r2_after"]), 4),
            "r2_val_before": round(float(res["r2_val_before"]), 4),
            "r2_val_after": round(float(res["r2_val_after"]), 4),
            "top10_genes": top10,
        }
        print(
            f"  [{cid:26s}] r_auto={res['n_residual']:2d} | z_rec={z_rec:.3f} v_rec={v_rec:.3f} | "
            f"prim AUROC={g_prim.get('auroc')} | val R2 {res['r2_val_before']:.2f}->{res['r2_val_after']:.2f}",
            flush=True,
        )
        _save(payload)


def _load_ref_libs() -> dict[str, dict[str, set[str]]]:
    libs = {}
    for label, fname in [
        ("PanglaoDB", "PanglaoDB_Augmented_2021.gmt"),
        ("CellMarker", "CellMarker_2024.gmt"),
        ("GO_BP", "GO_Biological_Process_2025.gmt"),
        ("Reactome", "Reactome_Pathways_2024.gmt"),
        ("KEGG", "KEGG_2019_Mouse.gmt"),
    ]:
        gs = pv.pp.read_gmt(GMT_DIR / fname)
        libs[label] = {k: {g.upper() for g in v} for k, v in gs.items() if len(v) >= 5}
    return libs


def _enrich(var_names: list[str], w: np.ndarray, ref_libs: dict, top_n: int = 40) -> dict:
    bg_set = {g.upper() for g in var_names}
    M = len(bg_set)
    pos_idx = np.argsort(-w)[:top_n]
    pos_set = {var_names[i].upper() for i in pos_idx if w[i] > 0}
    hits = []
    for lib_name, lib in ref_libs.items():
        pvals, names, ovs, ks = [], [], [], []
        for term, gset in lib.items():
            g_bg = gset & bg_set
            K = len(g_bg)
            if K < 5:
                continue
            ov = len(pos_set & g_bg)
            if ov < 3:
                continue
            pvals.append(float(hypergeom.sf(ov - 1, M, K, len(pos_set))))
            names.append(term)
            ovs.append(ov)
            ks.append(K)
        if not pvals:
            continue
        fdrs = _bh_fdr(np.array(pvals))
        for idx in np.argsort(pvals)[:3]:
            hits.append({"lib": lib_name, "term": names[idx], "overlap": f"{ovs[idx]}/{ks[idx]}", "pval": float(pvals[idx]), "padj": float(fdrs[idx])})
    hits.sort(key=lambda x: x["pval"])
    return {
        "top12_pos": [f"{var_names[i]}({w[i]:+.2f})" for i in pos_idx[:12]],
        "top_ora": hits[:5],
    }


def _rank_matched_pca_nmf_ablation(
    model: pv.PathVelo,
    res: dict,
    ref_libs: dict,
    *,
    seed: int = 0,
) -> dict:
    """Compare PathVelo orthogonal sparse residual factors vs rank-matched PCA & NMF on R_perp."""
    r = int(res["n_residual"])
    if r == 0:
        return {"rank": 0}
    ad = model.adata
    out = model.get_outputs()
    gscale = model.gene_scale.astype(np.float64)
    if model.module.mode == "labeling":
        x_tot = _dense(ad.layers[model._hparams["spliced_layer"]]).astype(np.float64) / gscale[None, :]
    else:
        x_tot = (
            _dense(ad.layers[model._hparams["unspliced_layer"]]).astype(np.float64)
            + _dense(ad.layers[model._hparams["spliced_layer"]]).astype(np.float64)
        ) / gscale[None, :]
    x_hat_ann = out["reconstruction"].astype(np.float64) / gscale[None, :]
    W_ann = model.program_weights().to_numpy().astype(np.float64)
    q_basis, _ = np.linalg.qr(W_ann, mode="reduced")
    R_raw = x_tot - x_hat_ann
    R_perp = R_raw - (R_raw @ q_basis) @ q_basis.T

    # Same 80/20 cell split & 2-fold gene split as model.fit_residual_programs (03c1257)
    n_cells, n_genes = x_tot.shape
    perm_cells = np.random.default_rng(seed + 31).permutation(n_cells)
    n_val = max(10, int(0.2 * n_cells))
    val_idx = np.sort(perm_cells[:n_val])
    train_idx = np.sort(perm_cells[n_val:])
    g_a = np.arange(0, n_genes, 2)
    g_b = np.arange(1, n_genes, 2)

    r_mean = R_perp[train_idx].mean(axis=0, keepdims=True)
    R_c = R_perp - r_mean

    # Normalized total expression on val cells & un-orthogonalized baseline residual
    x_val = x_tot[val_idx]
    tot_var_val = np.maximum(x_val.var(axis=0), 1e-12)
    r_val_full = R_raw[val_idx]
    r_val_centered = r_val_full - r_mean

    # Precompute orthogonal gene velocity for velocity coherence (median |cos(v_k, dx_k)| proxy: kNN local coherence)
    v_gene_s = out["velocity_total"].astype(np.float64) / gscale[None, :]
    v_perp = v_gene_s - (v_gene_s @ q_basis) @ q_basis.T
    knn = np.asarray(ad.obsm["knn_indices"], dtype=np.int64)

    def _eval_basis(W_cand: np.ndarray, Z_all: np.ndarray, name: str) -> dict:
        # Project velocity onto basis via ridge pseudoinverse
        ridge = 1e-3
        pinv = W_cand @ np.linalg.inv(W_cand.T @ W_cand + ridge * np.eye(W_cand.shape[1]))
        V_cand = v_perp @ pinv
        # kNN velocity coherence matching PathVelo's residual velocity_coherence metric
        vcohs = []
        for k in range(W_cand.shape[1]):
            vk = V_cand[:, k]
            vn = vk[knn]
            # correlation with kNN mean velocity
            vcohs.append(round(float(_corr(vk, vn.mean(axis=1))), 4))

        # Held-out 2-fold bi-CV R^2 using un-orthogonalized residuals (exact match to model.py)
        reg_cv = 1e-2
        pred_val = np.zeros_like(r_val_full)
        for g_in, g_out in ((g_a, g_b), (g_b, g_a)):
            Win = W_cand[g_in]
            Wout = W_cand[g_out]
            gram = Win.T @ Win + reg_cv * np.eye(Win.shape[1])
            z_fold = np.linalg.solve(gram, Win.T @ r_val_centered[:, g_in].T).T
            pred_val[:, g_out] = z_fold @ Wout.T
        err_val = r_val_full - pred_val
        r2_val = float(np.median(1.0 - (err_val**2).mean(axis=0) / tot_var_val))

        # ORA hits across ref_libs (count factors with padj < 0.01 & best padj)
        var_names = list(model.var_names)
        n_sig_ora = 0
        best_terms = []
        for k in range(W_cand.shape[1]):
            # Check positive pole (for NMF W>=0; for PCA check both poles since sign is arbitrary)
            e_pos = _enrich(var_names, W_cand[:, k], ref_libs)
            e_neg = _enrich(var_names, -W_cand[:, k], ref_libs) if name != "nmf" else {"top_ora": []}
            best_pos = e_pos["top_ora"][0] if e_pos["top_ora"] else None
            best_neg = e_neg["top_ora"][0] if e_neg["top_ora"] else None
            cand_hits = [h for h in (best_pos, best_neg) if h is not None]
            best_h = min(cand_hits, key=lambda h: h["padj"]) if cand_hits else None
            if best_h and best_h["padj"] < 0.01:
                n_sig_ora += 1
            best_terms.append(
                f"{best_h['lib']}:{best_h['term']} (padj={best_h['padj']:.1e})" if best_h else "none"
            )
        # Sparsity: fraction of loadings with |w| < 5% of column max
        col_max = np.maximum(np.abs(W_cand).max(axis=0, keepdims=True), 1e-12)
        sparsity_5pct = float((np.abs(W_cand) < 0.05 * col_max).mean())
        return {
            "rank": int(W_cand.shape[1]),
            "r2_val_after": round(r2_val, 4),
            "n_factors_ora_padj_lt_0p01": n_sig_ora,
            "mean_vel_coherence": round(float(np.mean(vcohs)), 4),
            "sparsity_lt_5pct_max": round(sparsity_5pct, 4),
            "top_ora_per_factor": best_terms,
        }

    # 1. Rank-matched PCA (SVD on train_idx centered R_perp)
    R_tr_c = R_c[train_idx]
    _, s_p, vt_p = np.linalg.svd(R_tr_c, full_matrices=False)
    W_pca = vt_p[:r].T  # (G, r)
    Z_pca = R_c @ W_pca
    pca_res = _eval_basis(W_pca, Z_pca, "pca")

    # 2. Rank-matched NMF on non-negative clipped R_perp[train_idx]
    nmf = NMF(n_components=r, init="nndsvda", max_iter=300, random_state=seed)
    nmf.fit(np.maximum(R_perp[train_idx], 0.0))
    W_nmf_raw = nmf.components_.T  # (G, r)
    # Orthogonalize NMF loadings against W_ann to evaluate fair orthogonal residual subspace
    W_nmf_orth = W_nmf_raw - q_basis @ (q_basis.T @ W_nmf_raw)
    W_nmf_orth /= np.maximum(np.linalg.norm(W_nmf_orth, axis=0, keepdims=True), 1e-8)
    Z_nmf = R_c @ W_nmf_orth
    nmf_res = _eval_basis(W_nmf_orth, Z_nmf, "nmf")

    # 3. PathVelo sparse orthogonal residual loadings (same evaluator)
    pv_res = _eval_basis(np.asarray(res["loadings"], np.float64), np.asarray(res["latent"], np.float64), "pathvelo")
    return {"pathvelo_sparse_orth": pv_res, "pca_orth": pca_res, "nmf_orth": nmf_res}


def run_part_c_hallmark_discovery(payload: dict) -> None:
    print("\n" + "=" * 80)
    print("PART C: HALLMARK DE NOVO DISCOVERY + RANK-MATCHED PCA/NMF ABLATION")
    print("=" * 80, flush=True)
    hallmark = pv.pp.read_gmt(GMT_DIR / "MSigDB_Hallmark_2020.gmt")
    ref_libs = _load_ref_libs()
    out_c = payload.setdefault("part_c_hallmark", {})

    # C1. Pancreas + MSigDB Hallmark (2,000 HVGs)
    ds_p = load_raw_stage1("pancreas")
    ad_p = ds_p["adata"].copy()
    pv.pp.preprocess(ad_p, hallmark, n_top_genes=2000, n_unannotated=1)
    n_ann = int(ad_p.uns["n_annotated_programs"])
    ad_p.varm["mask"] = ad_p.varm["mask"][:, :n_ann].copy()
    ad_p.uns["terms"] = list(ad_p.uns["terms"][:n_ann])
    del ad_p.uns["n_annotated_programs"]
    in_panel_p = ad_p.varm["mask"].sum(axis=1) > 0
    m_p = pv.PathVelo(ad_p, seed=0, device=DEV)
    m_p.fit(verbose=False)
    m_p.annotate()
    out_p = m_p.get_outputs()
    tot_p = _dense(ad_p.layers["Mu"]) + _dense(ad_p.layers["Ms"])
    r2_in_panel_p = float(
        np.median(
            1.0
            - ((out_p["reconstruction"][:, in_panel_p] - tot_p[:, in_panel_p]) ** 2).mean(0)
            / np.maximum(tot_p[:, in_panel_p].var(0), 1e-12)
        )
    )
    res_p = m_p.fit_residual_programs("auto", max_residual=12, l1=0.04, decorr=0.03, seed=0)
    ev_p = evaluate_velocity(ds_p, ad_p.obsm["X_pathvelo_full"], ad_p.obsm["velocity_gp_full"], space_label="program_full")
    ablation_p = _rank_matched_pca_nmf_ablation(m_p, res_p, ref_libs, seed=0)
    cl_p = ds_p["labels"]
    cl_ord_p = ["Ductal", "Ngn3 low EP", "Ngn3 high EP", "Pre-endocrine", "Alpha", "Beta", "Delta", "Epsilon"]
    facs_p = []
    for k in range(res_p["n_residual"]):
        enr = _enrich(list(m_p.var_names), res_p["loadings"][:, k], ref_libs)
        zc = {c: round(float(res_p["latent"][cl_p == c, k].mean()), 3) for c in cl_ord_p if (cl_p == c).any()}
        vc = {c: round(float(res_p["velocity_gp"][cl_p == c, k].mean()), 3) for c in cl_ord_p if (cl_p == c).any()}
        facs_p.append({"program": f"residual_{k}", "vcoh": round(float(res_p["velocity_coherence"][k]), 4), "z_by_cluster": zc, "v_by_cluster": vc, **enr})
    out_c["pancreas_hallmark"] = {
        "n_ann": n_ann,
        "n_in_panel_genes": int(in_panel_p.sum()),
        "n_total_hvgs": int(ad_p.n_vars),
        "r2_in_panel_before": round(r2_in_panel_p, 4),
        "n_residual_auto": int(res_p["n_residual"]),
        "r2_before": round(float(res_p["r2_before"]), 4),
        "r2_after": round(float(res_p["r2_after"]), 4),
        "r2_val_before": round(float(res_p["r2_val_before"]), 4),
        "r2_val_after": round(float(res_p["r2_val_after"]), 4),
        "pinv_full_net": ev_p["net_mean"],
        "pt_auc": ev_p["pt_auc"],
        "ablation_pca_nmf": ablation_p,
        "factors": facs_p,
    }
    print(
        f"  [Pancreas+Hallmark] r_auto={res_p['n_residual']} | in_panel R2={r2_in_panel_p:.3f} | "
        f"all-HVG R2 {res_p['r2_before']:.2f}->{res_p['r2_after']:.2f} (val {res_p['r2_val_before']:.2f}->{res_p['r2_val_after']:.2f}) | "
        f"ORA<0.01: PV={ablation_p['pathvelo_sparse_orth']['n_factors_ora_padj_lt_0p01']}/{res_p['n_residual']} "
        f"PCA={ablation_p['pca_orth']['n_factors_ora_padj_lt_0p01']}/{res_p['n_residual']} "
        f"NMF={ablation_p['nmf_orth']['n_factors_ora_padj_lt_0p01']}/{res_p['n_residual']}",
        flush=True,
    )

    # C2. scNT-seq 4sU KCl Neurons (0->120 min) + MSigDB Hallmark
    ad_h = sc.read_h5ad(ROOT / "cache/huang/18_mouse_NeuronGenesis_GSE141851.h5ad")
    ad_4 = sc.read_h5ad(ROOT / "cache/labeling/scnt_neurons_4su.h5ad")
    common = ad_h.obs_names.intersection(ad_4.obs_names)
    ad_n = ad_4[common].copy()
    ad_n.var_names_make_unique()
    pv.pp.preprocess(ad_n, hallmark, mode="labeling", n_top_genes=2000, n_unannotated=1)
    n_ann_n = int(ad_n.uns["n_annotated_programs"])
    ad_n.varm["mask"] = ad_n.varm["mask"][:, :n_ann_n].copy()
    ad_n.uns["terms"] = list(ad_n.uns["terms"][:n_ann_n])
    del ad_n.uns["n_annotated_programs"]
    in_panel_n = ad_n.varm["mask"].sum(axis=1) > 0
    m_n = pv.PathVelo(ad_n, mode="labeling", seed=0, device=DEV)
    m_n.fit(verbose=False)
    m_n.annotate()
    out_n = m_n.get_outputs()
    tot_n = _dense(ad_n.layers["Mt"])
    r2_in_panel_n = float(
        np.median(
            1.0
            - ((out_n["reconstruction"][:, in_panel_n] - tot_n[:, in_panel_n]) ** 2).mean(0)
            / np.maximum(tot_n[:, in_panel_n].var(0), 1e-12)
        )
    )
    res_n = m_n.fit_residual_programs("auto", max_residual=12, l1=0.04, decorr=0.03, seed=0)
    ablation_n = _rank_matched_pca_nmf_ablation(m_n, res_n, ref_libs, seed=0)
    t_str = ad_n.obs["cell_type"].astype(str).to_numpy()
    t_num = ad_n.obs["time"].astype(float).to_numpy()
    t_ord = ["0", "15", "30", "60", "120"]
    scnt_tr = [("0", "15"), ("15", "30"), ("30", "60"), ("60", "120")]
    cb_nf = pv.metrics.cross_boundary_correctness(ad_n, "cell_type", scnt_tr, state="X_pathvelo_full", velocity="velocity_gp_full")
    facs_n = []
    for k in range(res_n["n_residual"]):
        enr = _enrich(list(m_n.var_names), res_n["loadings"][:, k], ref_libs)
        zt = {c: round(float(res_n["latent"][t_str == c, k].mean()), 3) for c in t_ord if (t_str == c).any()}
        vt = {c: round(float(res_n["velocity_gp"][t_str == c, k].mean()), 3) for c in t_ord if (t_str == c).any()}
        rho = round(float(spearmanr(res_n["latent"][:, k], t_num).statistic), 3)
        facs_n.append({"program": f"residual_{k}", "vcoh": round(float(res_n["velocity_coherence"][k]), 4), "rho_z_time": rho, "z_by_time": zt, "v_by_time": vt, **enr})
    out_c["scnt_neurons_hallmark"] = {
        "n_ann": n_ann_n,
        "n_in_panel_genes": int(in_panel_n.sum()),
        "n_total_hvgs": int(ad_n.n_vars),
        "r2_in_panel_before": round(r2_in_panel_n, 4),
        "n_residual_auto": int(res_n["n_residual"]),
        "r2_before": round(float(res_n["r2_before"]), 4),
        "r2_after": round(float(res_n["r2_after"]), 4),
        "r2_val_before": round(float(res_n["r2_val_before"]), 4),
        "r2_val_after": round(float(res_n["r2_val_after"]), 4),
        "pinv_full_net": round(float(cb_nf["net"].mean()), 4),
        "ablation_pca_nmf": ablation_n,
        "factors": facs_n,
    }
    print(
        f"  [scNT-seq 4sU+Hallmark] r_auto={res_n['n_residual']} | in_panel R2={r2_in_panel_n:.3f} | "
        f"all-HVG R2 {res_n['r2_before']:.2f}->{res_n['r2_after']:.2f} (val {res_n['r2_val_before']:.2f}->{res_n['r2_val_after']:.2f})",
        flush=True,
    )
    _save(payload)


def main():
    t0 = time.perf_counter()
    payload: dict = json.loads(OUT.read_text()) if OUT.exists() else {}
    run_part_0_poisson_noise(payload)
    run_part_a_15datasets(payload)
    run_part_b_heldout(payload)
    run_part_c_hallmark_discovery(payload)
    payload["total_runtime_s"] = round(time.perf_counter() - t0, 1)
    _save(payload)
    print(f"\nPHASE 2 RESIDUAL FIXED BENCHMARK COMPLETE IN {(time.perf_counter() - t0) / 60:.1f} min -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
