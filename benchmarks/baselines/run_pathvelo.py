"""Stage 1 External Baselines Part A (native in pathvelo-gpu):
  - PathVelo v0.15.0 (3 seeds: gene + primal pinv + jvp; 1 seed on 89k gastrulation_atlas)
  - scVelo (stochastic, official default preprocessing)
  - scVelo (dynamical, official default preprocessing)
  - Reviewer-proof control: scVelo (stochastic & dynamical) + shared (u+s) normalization!

Evaluated through the SINGLE shared Huang/VeloBench evaluator (`eval_common.py`)
across all 15 datasets (4 core developmental + 9 external Huang et al. + PBMC 68k
negative control + 89k mouse gastrulation atlas). Pass `--datasets pancreas ...`
to run a subset for quick smoke testing.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
from benchmarks.common.paths import BENCH_ROOT as _BENCH_ROOT, SCRATCH_DIR as _SCRATCH_DIR  # noqa: E402

import json
import resource
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import scvelo as scv
import torch

import pathvelo as pv
from benchmarks.common.eval_common import OUT_DIR, cross_seed_agreement, evaluate_velocity, load_raw_stage1, save_run

warnings.filterwarnings("ignore")
scv.settings.verbosity = 0
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _patch_scvelo_numpy2():
    """Fix scVelo 0.3.4 NumPy 2.x scalar-assignment bug in leastsq_generalized."""
    import importlib
    import scvelo.tools.optimization as opt
    from scipy.sparse import csr_matrix

    vel_mod = importlib.import_module("scvelo.tools.velocity")
    if not hasattr(vel_mod, "leastsq_generalized"):
        vel_mod = sys.modules["scvelo.tools.velocity"]

    orig = opt.leastsq_generalized

    def fixed(x, y, x2, y2, res_std=None, res2_std=None, fit_offset=False, fit_offset2=False, perc=None):
        if fit_offset or fit_offset2:
            return orig(x, y, x2, y2, res_std, res2_std, fit_offset, fit_offset2, perc)
        if perc is not None:
            if isinstance(perc, (list, tuple)):
                perc = perc[1]
            weights = csr_matrix(opt.get_weight(x, y, perc=perc) | opt.get_weight(x, perc=perc)).astype(bool)
            x, y = weights.multiply(x).tocsr(), weights.multiply(y).tocsr()
        n_obs, n_var = x.shape
        offset = np.zeros(n_var, dtype="float32")
        offset_ss = np.zeros(n_var, dtype="float32")
        if (res_std is None) or (res2_std is None):
            res_std, res2_std = np.ones(n_var), np.ones(n_var)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            xx = np.vstack((opt.make_dense(x) / res_std, x2 / res2_std))
            yy = np.vstack((opt.make_dense(y) / res_std, y2 / res2_std))
        denom = np.sum(xx * xx, axis=0)
        num = np.sum(xx * yy, axis=0)
        gamma = np.where(denom > 1e-12, num / np.maximum(denom, 1e-12), 0.0).astype("float32")
        gamma[np.isnan(gamma)] = 0.0
        return offset, offset_ss, gamma

    opt.leastsq_generalized = fixed
    vel_mod.leastsq_generalized = fixed


_patch_scvelo_numpy2()
import scipy.sparse as _sp
if hasattr(_sp, "csr_array") and not hasattr(_sp.csr_array, "getnnz"):
    _sp.csr_array.getnnz = _sp.csr_array._getnnz


def _peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _scv_moments(ad, n_pcs: int = 30, n_neighbors: int = 30):
    import scanpy as sc
    import scipy.sparse as sp
    from sklearn.neighbors import NearestNeighbors

    n_pcs = min(n_pcs, ad.n_vars - 1, ad.n_obs - 1)
    sc.pp.pca(ad, n_comps=n_pcs)
    if ad.n_obs > 4000:
        # Exact sklearn kNN avoids scanpy 1.11 / numba 0.68 pynndescent crash on 89k cells
        xp = np.asarray(ad.obsm["X_pca"], dtype=np.float32)
        dist, idx = NearestNeighbors(n_neighbors=n_neighbors, n_jobs=-1).fit(xp).kneighbors(xp)
        n = ad.n_obs
        rows = np.repeat(np.arange(n, dtype=np.int32), n_neighbors)
        cols = idx.ravel().astype(np.int32)
        conn = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n))
        conn = conn.maximum(conn.T)
        dmat = sp.csr_matrix((dist.ravel().astype(np.float32), (rows, cols)), shape=(n, n))
        ad.obsp["connectivities"] = conn
        ad.obsp["distances"] = dmat
        ad.uns["neighbors"] = {
            "connectivities_key": "connectivities",
            "distances_key": "distances",
            "params": {"n_neighbors": n_neighbors, "method": "sklearn", "n_pcs": n_pcs},
        }
        scv.pp.moments(ad, n_pcs=None, n_neighbors=None)
    else:
        sc.pp.neighbors(ad, n_pcs=n_pcs, n_neighbors=n_neighbors)
        scv.pp.moments(ad, n_pcs=None, n_neighbors=None)


def run_scvelo(ds: dict, mode: str, shared_norm: bool = False) -> dict:
    tag = f"scvelo_{mode}" + ("_sharednorm" if shared_norm else "")
    jpath = OUT_DIR / ds["name"] / f"{tag}_seed0.json"
    if jpath.exists():
        return json.loads(jpath.read_text())

    ad = ds["adata"].copy()
    t0 = time.time()
    import scanpy as sc
    if shared_norm:
        # Reviewer-proof control: identical scVelo pipeline, ONLY replacing independent
        # u/s normalization with PathVelo's shared (u+s) library-size normalization.
        import scipy.sparse as sp

        ad.X = ad.layers["unspliced"] + ad.layers["spliced"]
        tot = np.asarray(ad.X.sum(axis=1)).ravel()
        fac = np.median(tot) / np.where(tot > 0, tot, 1.0)
        scv.pp.filter_genes(ad, min_shared_counts=20)
        for k in ("X", "unspliced", "spliced"):
            m = ad.X if k == "X" else ad.layers[k]
            scaled = (sp.diags(fac) @ m).tocsr().astype(np.float32) if sp.issparse(m) else (m * fac[:, None]).astype(np.float32)
            if k == "X":
                ad.X = scaled
            else:
                ad.layers[k] = scaled
        sc.pp.log1p(ad)
        sc.pp.highly_variable_genes(ad, n_top_genes=min(2000, ad.n_vars), subset=True)
        _scv_moments(ad, n_pcs=30, n_neighbors=30)
    else:
        # Official scVelo 0.3.4 tutorial defaults (explicit to avoid double log1p)
        scv.pp.filter_genes(ad, min_shared_counts=20)
        scv.pp.normalize_per_cell(ad)
        sc.pp.log1p(ad)
        sc.pp.highly_variable_genes(ad, n_top_genes=min(2000, ad.n_vars), subset=True)
        _scv_moments(ad, n_pcs=30, n_neighbors=30)

    if mode == "dynamical":
        try:
            scv.tl.recover_dynamics(ad, n_jobs=12, show_progress_bar=False)
            scv.tl.velocity(ad, mode="dynamical")
        except Exception as e:
            rt = time.time() - t0
            errp = OUT_DIR / ds["name"] / f"{tag}_seed0.error.json"
            errp.parent.mkdir(parents=True, exist_ok=True)
            errp.write_text(json.dumps({"error": repr(e), "runtime_s": round(rt, 2)}, indent=2))
            print(f"  [FAIL] {ds['name']} {tag}: {e!r}", flush=True)
            return None
    else:
        scv.tl.velocity(ad, mode="stochastic")
    rt = time.time() - t0
    pm = _peak_mb()

    state = np.asarray(ad.layers["Ms"], np.float32)
    vel = np.asarray(ad.layers["velocity"], np.float32)
    metrics = evaluate_velocity(ds, state, vel, space_label="gene", runtime_s=rt, peak_mem_mb=pm)
    save_run(ds["name"], tag, 0, state, vel, list(ad.var_names), rt, pm, metrics)
    return metrics


def run_lineagevi_3seeds(ds: dict) -> dict:
    import gc

    seeds = [0] if ds["name"] == "gastrulation_atlas" else [0, 1, 2]
    bkey = ds["batch_key"]
    gmt = ds["gmt"]
    gene_runs, prog_runs, jvp_runs = [], [], []
    gene_m, prog_m, jvp_m = [], [], []

    for seed in seeds:
        d = OUT_DIR / ds["name"]
        g_npz = d / f"lineagevi_gene_seed{seed}.npz"
        g_json = d / f"lineagevi_gene_seed{seed}.json"
        if g_npz.exists() and g_json.exists():
            z_g = np.load(g_npz, allow_pickle=True)
            gene_runs.append((z_g["velocity"], list(z_g["var_names"])))
            gene_m.append(json.loads(g_json.read_text()))
            p_npz = d / f"lineagevi_pinv_seed{seed}.npz"
            p_json = d / f"lineagevi_pinv_seed{seed}.json"
            if p_npz.exists() and p_json.exists():
                z_p = np.load(p_npz, allow_pickle=True)
                prog_runs.append((z_p["velocity"], list(z_p["var_names"])))
                prog_m.append(json.loads(p_json.read_text()))
            j_npz = d / f"lineagevi_jvp_seed{seed}.npz"
            j_json = d / f"lineagevi_jvp_seed{seed}.json"
            if j_npz.exists() and j_json.exists():
                z_j = np.load(j_npz, allow_pickle=True)
                jvp_runs.append((z_j["velocity"], list(z_j["var_names"])))
                jvp_m.append(json.loads(j_json.read_text()))
            continue

        ad = ds["adata"].copy()
        t0 = time.time()
        pv.pp.preprocess(ad, gmt, n_top_genes=2000, n_pcs=100, batch_key=bkey)
        bs = 1024 if ad.n_obs > 30_000 else 256
        m = pv.PathVelo(ad, batch_key=bkey, seed=seed, device=DEV)
        m.fit(batch_size=bs, seed=seed)
        m.annotate()
        rt = time.time() - t0
        pm = _peak_mb()

        st_g = np.asarray(ad.layers["Ms"], np.float32)
        v_g = np.asarray(ad.layers["velocity"], np.float32)
        mg = evaluate_velocity(ds, st_g, v_g, space_label="gene", runtime_s=rt, peak_mem_mb=pm)
        save_run(ds["name"], "lineagevi_gene", seed, st_g, v_g, list(ad.var_names), rt, pm, mg)
        gene_runs.append((v_g, list(ad.var_names)))
        gene_m.append(mg)

        if ad.obsm["X_pathvelo"].shape[1] >= 2:
            st_p = np.asarray(ad.obsm["X_pathvelo"], np.float32)
            v_p = np.asarray(ad.obsm["velocity_gp"], np.float32)
            mp = evaluate_velocity(ds, st_p, v_p, space_label="program_pinv", runtime_s=rt, peak_mem_mb=pm)
            save_run(ds["name"], "lineagevi_pinv", seed, st_p, v_p, list(ad.uns["terms"]), rt, pm, mp)
            prog_runs.append((v_p, list(ad.uns["terms"])))
            prog_m.append(mp)

            # JVP projection on the same trained model
            m.module.program_projection = "jvp"
            v_j = m.get_outputs()["velocity_gp"]
            mj = evaluate_velocity(ds, st_p, v_j, space_label="program_jvp", runtime_s=rt, peak_mem_mb=pm)
            save_run(ds["name"], "lineagevi_jvp", seed, st_p, v_j, list(ad.uns["terms"]), rt, pm, mj)
            jvp_runs.append((v_j, list(ad.uns["terms"])))
            jvp_m.append(mj)
        del ad, m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def agg(mlist, runs):
        if not mlist:
            return None
        out = {"seed0": mlist[0], "cross_seed_ag": cross_seed_agreement(runs)}
        for k in ("cbdir_mean", "net_mean", "icvcoh", "pt_auc", "pt_spearman", "root50_purity", "hodge_r2_grad", "null_mean_abs_net", "runtime_s"):
            vals = [x[k] for x in mlist if k in x and x[k] is not None and np.isfinite(x[k])]
            if vals:
                out[k] = round(float(np.mean(vals)), 4)
        if "fwd" in mlist[0]:
            out["fwd_mean"] = round(float(np.mean([x["fwd"] for x in mlist])), 1)
            out["bwd_mean"] = round(float(np.mean([x["bwd"] for x in mlist])), 1)
            out["n_trans"] = mlist[0]["n_trans"]
        return out

    return {
        "lineagevi_gene": agg(gene_m, gene_runs),
        "lineagevi_pinv": agg(prog_m, prog_runs),
        "lineagevi_jvp": agg(jvp_m, jvp_runs),
    }


def _fmt(m: dict, kind: str) -> str:
    if m is None:
        return "n/a"
    if kind == "control":
        return f"null|net|={m.get('null_mean_abs_net', np.nan):.3f} icv={m.get('icvcoh', np.nan):.3f} R2g={m.get('hodge_r2_grad', np.nan):.3f} ({m.get('runtime_s', 0):.1f}s)"
    fwd = m.get("fwd_mean", m.get("fwd", 0))
    bwd = m.get("bwd_mean", m.get("bwd", 0))
    nt = m.get("n_trans", 0)
    ag = f" ag={m['cross_seed_ag']:.3f}" if m.get("cross_seed_ag") is not None else ""
    pt = f" PT={m['pt_auc']:.3f}" if m.get("pt_auc") is not None else ""
    rp = f" r50={m['root50_purity']:.0%}" if m.get("root50_purity") is not None else ""
    return f"{fwd}/{nt}({bwd}b) cbdir={m.get('cbdir_mean', 0):+.3f} net={m.get('net_mean', 0):+.3f} icv={m.get('icvcoh', 0):.3f}{pt}{rp}{ag} ({m.get('runtime_s', 0):.1f}s)"


def main():
    import argparse

    from benchmarks.common.huang_loader import ALL_DATASETS

    parser = argparse.ArgumentParser(description="Run Stage-1 PathVelo + scVelo baselines.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Optional subset of dataset names to run (defaults to all 15 datasets).",
    )
    args = parser.parse_args()
    selected = list(ALL_DATASETS) if args.datasets is None else list(args.datasets)
    unknown = [d for d in selected if d not in ALL_DATASETS]
    if unknown:
        parser.error(f"Unknown dataset(s) {unknown}; choose from {list(ALL_DATASETS)}.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = OUT_DIR / "stage1_native_summary.json"
    results = (
        json.loads(summary_path.read_text())
        if (args.datasets is not None and summary_path.exists())
        else {}
    )
    for name in selected:
        print(f"\n==================== {name} ====================", flush=True)
        ds = load_raw_stage1(name)
        kind = ds["kind"]
        res = run_lineagevi_3seeds(ds)
        res["scvelo_stochastic"] = run_scvelo(ds, "stochastic", shared_norm=False)
        if name != "gastrulation_atlas":
            res["scvelo_dynamical"] = run_scvelo(ds, "dynamical", shared_norm=False)
        if name in ("pancreas", "erythroid_full", "gastrulation_e75", "bonemarrow"):
            res["scvelo_stochastic_sharednorm"] = run_scvelo(ds, "stochastic", shared_norm=True)
            res["scvelo_dynamical_sharednorm"] = run_scvelo(ds, "dynamical", shared_norm=True)
        for k, v in res.items():
            if v is not None:
                print(f"  {k:30s}: {_fmt(v, kind)}", flush=True)
        results[name] = res
        summary_path.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
