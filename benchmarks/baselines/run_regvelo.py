"""Stage 1 External Baselines Part F (`velobench-rgv` env, RegVelo 1.0.0, Theis Lab):
  - RegVelo (2025/2026 flagship regulatory-informed deep velocity, official
    `rgv.pp.preprocess_data`, `REGVELOVI(ad, W=None, soft_constraint=True)`, 3 seeds).

Saves standardized `.npz` (`state`, `velocity`, `var_names`, `runtime_s`, `peak_mem_mb`)
for identical evaluation by `evaluate_all.py` / `eval_common.py`.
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
import resource
import time
import warnings
from pathlib import Path

import numpy as np
import regvelo as rgv
import scanpy as sc
import scipy.sparse as sp
import scvelo as scv
import scvi
import torch
from regvelo import REGVELOVI

warnings.filterwarnings("ignore")
scv.settings.verbosity = 0
scvi.settings.verbosity = 40
if hasattr(sp, "csr_array") and not hasattr(sp.csr_array, "getnnz"):
    sp.csr_array.getnnz = sp.csr_array._getnnz

ROOT = _BENCH_ROOT
DATA = ROOT / "data"
HUANG = ROOT / "cache/huang"
OUT_DIR = ROOT / "results/baselines"


def _peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


import sys
from benchmarks.common.huang_loader import ALL_DATASETS, load_raw_dataset


def load_raw_rgv(name: str):
    ad, _, _ = load_raw_dataset(name)
    return ad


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
        ad.obsp["connectivities"] = conn.maximum(conn.T)
        ad.obsp["distances"] = sp.csr_matrix((dist.ravel().astype(np.float32), (rows, cols)), shape=(n, n))
        ad.uns["neighbors"] = {
            "connectivities_key": "connectivities",
            "distances_key": "distances",
            "params": {"n_neighbors": n_neighbors, "method": "sklearn", "n_pcs": n_pcs},
        }
    else:
        sc.pp.neighbors(ad, n_pcs=n_pcs, n_neighbors=n_neighbors)
    scv.pp.moments(ad, n_pcs=None, n_neighbors=None)


def run_regvelo_dataset(name: str, seeds=(0, 1, 2)):
    ad_raw = load_raw_rgv(name)
    d = OUT_DIR / name
    d.mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        npz = d / f"regvelo_seed{seed}.npz"
        errp = d / f"regvelo_seed{seed}.error.json"
        if npz.exists() or errp.exists():
            print(f"  [skip] {name} regvelo seed={seed}", flush=True)
            continue

        ad = ad_raw.copy()
        t0 = time.time()
        try:
            scvi.settings.seed = seed
            np.random.seed(seed)
            torch.manual_seed(seed)

            scv.pp.filter_genes(ad, min_shared_counts=20)
            scv.pp.normalize_per_cell(ad)
            sc.pp.log1p(ad)
            sc.pp.highly_variable_genes(ad, n_top_genes=min(2000, ad.n_vars), subset=True)
            _scv_moments(ad, n_pcs=30, n_neighbors=30)

            ad = rgv.pp.preprocess_data(ad, spliced_layer="Ms", unspliced_layer="Mu")
            REGVELOVI.setup_anndata(ad, spliced_layer="Ms", unspliced_layer="Mu")
            vae = REGVELOVI(ad, W=None, soft_constraint=True)
            bs = 1024  # Fits cleanly in 8 GB VRAM across all datasets (full-batch OOMs on pancreas/gastrulation)
            vae.train(
                batch_size=bs,
                accelerator="gpu" if torch.cuda.is_available() else "cpu",
                enable_progress_bar=False,
            )
            vel = np.asarray(vae.get_velocity(n_samples=25, return_numpy=True), dtype=np.float32)
            state = np.asarray(ad.layers["Ms"], dtype=np.float32)
            rt = time.time() - t0
            pm = _peak_mb()

            np.savez_compressed(
                npz,
                state=state,
                velocity=vel,
                var_names=np.asarray(list(ad.var_names), dtype=object),
                runtime_s=np.float64(rt),
                peak_mem_mb=np.float64(pm),
            )
            print(
                f"  [done] {name} regvelo seed={seed} n_vars={ad.n_vars} ({rt:.1f}s, {pm:.0f} MB)",
                flush=True,
            )
        except Exception as e:
            rt = time.time() - t0
            errp.write_text(json.dumps({"error": repr(e), "runtime_s": round(rt, 2)}, indent=2))
            print(f"  [FAIL] {name} regvelo seed={seed}: {e!r} ({rt:.1f}s)", flush=True)
            if name == "gastrulation_atlas":
                break
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def main():
    # Single-seed across all 14 non-atlas datasets (~28 min/seed on 3.7k cells -> 74x slower than PathVelo;
    # 89k atlas is computationally intractable on a single consumer 8 GB GPU and noted transparently).
    for name in [d for d in ALL_DATASETS if d != "gastrulation_atlas"]:
        print(f"\n==================== {name} (RegVelo 1.0.0) ====================", flush=True)
        run_regvelo_dataset(name, seeds=(0,))


if __name__ == "__main__":
    main()
