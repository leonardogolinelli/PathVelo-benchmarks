"""Stage 1 External Baselines Part B (`velobench` env, PyTorch+CUDA, scvi-tools 1.3.3):
  - veloVI (Gayoso et al. Nat. Methods 2024, official defaults + official preprocess_data, 3 seeds)
  - Reviewer-proof control: veloVI + PathVelo shared (u+s) normalization (3 seeds on 4 dev datasets)

Evaluated through the SINGLE shared Huang/VeloBench evaluator (`eval_common.py`).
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
import scanpy as sc
import scipy.sparse as sp
import scvelo as scv
import scvi
import torch
from scvi.external import VELOVI
from sklearn.preprocessing import MinMaxScaler

from benchmarks.common.eval_common import OUT_DIR, cross_seed_agreement, evaluate_velocity, load_raw_stage1, save_run

warnings.filterwarnings("ignore")
scv.settings.verbosity = 0
scvi.settings.verbosity = 40
if hasattr(sp, "csr_array") and not hasattr(sp.csr_array, "getnnz"):
    sp.csr_array.getnnz = sp.csr_array._getnnz


def _peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def velovi_preprocess_data(
    adata: sc.AnnData,
    spliced_layer: str = "Ms",
    unspliced_layer: str = "Mu",
    min_max_scale: bool = True,
    filter_on_r2: bool = True,
) -> sc.AnnData:
    """Exact official `velovi._utils.preprocess_data` from YosefLab/velovi 0.3.1."""
    if min_max_scale:
        adata.layers[spliced_layer] = MinMaxScaler().fit_transform(
            np.asarray(adata.layers[spliced_layer], dtype=np.float32)
        )
        adata.layers[unspliced_layer] = MinMaxScaler().fit_transform(
            np.asarray(adata.layers[unspliced_layer], dtype=np.float32)
        )
    if filter_on_r2:
        scv.tl.velocity(adata, mode="deterministic")
        ok = np.logical_and(adata.var["velocity_r2"] > 0, adata.var["velocity_gamma"] > 0)
        adata = adata[:, ok].copy()
        adata = adata[:, adata.var["velocity_genes"]].copy()
    return adata


def _scv_moments(ad: sc.AnnData, n_pcs: int = 30, n_neighbors: int = 30):
    from sklearn.neighbors import NearestNeighbors

    n_pcs = min(n_pcs, ad.n_vars - 1, ad.n_obs - 1)
    sc.pp.pca(ad, n_comps=n_pcs)
    if ad.n_obs > 4000:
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


def run_velovi_3seeds(ds: dict, shared_norm: bool = False, seeds: tuple[int, ...] = (0, 1, 2)) -> dict:
    tag = "velovi_sharednorm" if shared_norm else "velovi"
    runs, mlist = [], []

    for seed in seeds:
        d = OUT_DIR / ds["name"]
        npz = d / f"{tag}_seed{seed}.npz"
        jp = d / f"{tag}_seed{seed}.json"
        if npz.exists() and jp.exists():
            z = np.load(npz, allow_pickle=True)
            runs.append((z["velocity"], list(z["var_names"])))
            mlist.append(json.loads(jp.read_text()))
            continue

        ad = ds["adata"].copy()
        t0 = time.time()
        errp = d / f"{tag}_seed{seed}.error.json"
        if errp.exists():
            continue
        try:
            scvi.settings.seed = seed
            np.random.seed(seed)
            torch.manual_seed(seed)

            if shared_norm:
                ad.X = ad.layers["unspliced"] + ad.layers["spliced"]
                tot = np.asarray(ad.X.sum(axis=1)).ravel()
                fac = np.median(tot) / np.where(tot > 0, tot, 1.0)
                scv.pp.filter_genes(ad, min_shared_counts=20)
                for k in ("X", "unspliced", "spliced"):
                    m = ad.X if k == "X" else ad.layers[k]
                    scaled = (
                        (sp.diags(fac) @ m).tocsr().astype(np.float32)
                        if sp.issparse(m)
                        else (m * fac[:, None]).astype(np.float32)
                    )
                    if k == "X":
                        ad.X = scaled
                    else:
                        ad.layers[k] = scaled
                sc.pp.log1p(ad)
                sc.pp.highly_variable_genes(ad, n_top_genes=min(2000, ad.n_vars), subset=True)
                _scv_moments(ad, n_pcs=30, n_neighbors=30)
            else:
                scv.pp.filter_genes(ad, min_shared_counts=20)
                scv.pp.normalize_per_cell(ad)
                sc.pp.log1p(ad)
                sc.pp.highly_variable_genes(ad, n_top_genes=min(2000, ad.n_vars), subset=True)
                _scv_moments(ad, n_pcs=30, n_neighbors=30)

            ad = velovi_preprocess_data(ad, spliced_layer="Ms", unspliced_layer="Mu")
            VELOVI.setup_anndata(ad, spliced_layer="Ms", unspliced_layer="Mu")
            vae = VELOVI(ad)
            bs = 1024 if ad.n_obs > 30_000 else 256
            vae.train(batch_size=bs, accelerator="gpu" if torch.cuda.is_available() else "cpu", enable_progress_bar=False)
            vel = np.asarray(vae.get_velocity(n_samples=25, velo_statistic="mean", return_numpy=True), dtype=np.float32)
            rt = time.time() - t0
            pm = _peak_mb()

            # Both state and velocity are in veloVI's official [0, 1]-scaled Ms space
            state = np.asarray(ad.layers["Ms"], dtype=np.float32)
            m = evaluate_velocity(ds, state, vel, space_label="gene", runtime_s=rt, peak_mem_mb=pm)
            save_run(ds["name"], tag, seed, state, vel, list(ad.var_names), rt, pm, m)
            runs.append((vel, list(ad.var_names)))
            mlist.append(m)
            del vae
        except Exception as e:
            rt = time.time() - t0
            d.mkdir(parents=True, exist_ok=True)
            errp.write_text(json.dumps({"error": repr(e), "runtime_s": round(rt, 2)}, indent=2))
            print(f"  [FAIL] {ds['name']} {tag} seed={seed}: {e!r}", flush=True)
        finally:
            del ad
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if not mlist:
        return {"error": "all seeds failed"}
    out = {"seed0": mlist[0], "cross_seed_ag": cross_seed_agreement(runs)}
    for k in (
        "cbdir_mean",
        "net_mean",
        "icvcoh",
        "pt_auc",
        "pt_spearman",
        "root50_purity",
        "hodge_r2_grad",
        "null_mean_abs_net",
        "runtime_s",
    ):
        vals = [x[k] for x in mlist if k in x and x[k] is not None and np.isfinite(x[k])]
        if vals:
            out[k] = round(float(np.mean(vals)), 4)
    if "fwd" in mlist[0]:
        out["fwd_mean"] = round(float(np.mean([x["fwd"] for x in mlist])), 1)
        out["bwd_mean"] = round(float(np.mean([x["bwd"] for x in mlist])), 1)
        out["n_trans"] = mlist[0]["n_trans"]
    return out


def _fmt(m: dict, kind: str) -> str:
    if kind == "control":
        return f"null|net|={m.get('null_mean_abs_net', np.nan):.3f} icv={m.get('icvcoh', np.nan):.3f} R2g={m.get('hodge_r2_grad', np.nan):.3f} ag={m.get('cross_seed_ag', np.nan):.3f} ({m.get('runtime_s', 0):.1f}s)"
    pt = f" PT={m['pt_auc']:.3f}" if m.get("pt_auc") is not None else ""
    rp = f" r50={m['root50_purity']:.0%}" if m.get("root50_purity") is not None else ""
    ag = f" ag={m['cross_seed_ag']:.3f}" if m.get("cross_seed_ag") is not None else ""
    return f"{m.get('fwd_mean', 0)}/{m.get('n_trans', 0)}({m.get('bwd_mean', 0)}b) cbdir={m.get('cbdir_mean', 0):+.3f} net={m.get('net_mean', 0):+.3f} icv={m.get('icvcoh', 0):.3f}{pt}{rp}{ag} ({m.get('runtime_s', 0):.1f}s)"


def main():
    from benchmarks.common.huang_loader import ALL_DATASETS

    results = {}
    for name in ALL_DATASETS:
        print(f"\n==================== {name} (veloVI) ====================", flush=True)
        ds = load_raw_stage1(name)
        seeds = (0,) if name == "gastrulation_atlas" else (0, 1, 2)
        res = {"velovi": run_velovi_3seeds(ds, shared_norm=False, seeds=seeds)}
        if name in ("pancreas", "erythroid_full", "gastrulation_e75", "bonemarrow"):
            res["velovi_sharednorm"] = run_velovi_3seeds(ds, shared_norm=True, seeds=seeds)
        for k, v in res.items():
            print(f"  {k:24s}: {_fmt(v, ds['kind'])}", flush=True)
        results[name] = res
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "stage1_velovi_summary.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
