"""Stage 1 External Baselines Part E (`velobench-c2f` env, cellDancer 1.1.7):
  - cellDancer (Li et al. Nat. Biotechnol. 2023, official defaults: max_epoches=200,
    dt=0.5, n_neighbors=30, speed_up=True, loss_func='cosine', n_jobs=12).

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
import shutil
import time
import warnings
from pathlib import Path

import celldancer as cd
import celldancer.utilities as cdutil
import numpy as np
import pandas as pd
import scanpy as sc
import scvelo as scv
import torch

warnings.filterwarnings("ignore")
scv.settings.verbosity = 0

ROOT = _BENCH_ROOT
DATA = ROOT / "data"
HUANG = ROOT / "cache/huang"
OUT_DIR = ROOT / "results/baselines"
WORK = Path("/tmp/cd_work")


def _peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


import sys
from benchmarks.common.huang_loader import ALL_DATASETS, CORE_DATASETS, load_raw_dataset


def load_raw_cd(name: str):
    ad, key, _ = load_raw_dataset(name)
    return ad, key


def run_celldancer_dataset(name: str, seeds=(0,)):
    ad_raw, key = load_raw_cd(name)
    d = OUT_DIR / name
    d.mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        npz = d / f"celldancer_seed{seed}.npz"
        errp = d / f"celldancer_seed{seed}.error.json"
        if npz.exists() or errp.exists():
            print(f"  [skip] {name} celldancer seed={seed}", flush=True)
            continue

        ad = ad_raw.copy()
        t0 = time.time()
        save_dir = WORK / f"{name}_seed{seed}"
        if save_dir.exists():
            shutil.rmtree(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        try:
            np.random.seed(seed)
            torch.manual_seed(seed)

            # Official scVelo preprocessing for cellDancer (2000 HVGs, 30 neighbors)
            scv.pp.filter_and_normalize(ad, min_shared_counts=20, n_top_genes=min(2000, ad.n_vars))
            n_pcs = min(30, ad.n_vars - 1, ad.n_obs - 1)
            sc.pp.pca(ad, n_comps=n_pcs)
            if ad.n_obs > 4000:
                import scipy.sparse as sp
                from sklearn.neighbors import NearestNeighbors

                xp = np.asarray(ad.obsm["X_pca"], dtype=np.float32)
                dist, idx = NearestNeighbors(n_neighbors=30, n_jobs=-1).fit(xp).kneighbors(xp)
                n = ad.n_obs
                rows = np.repeat(np.arange(n, dtype=np.int32), 30)
                cols = idx.ravel().astype(np.int32)
                conn = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n))
                ad.obsp["connectivities"] = conn.maximum(conn.T)
                ad.obsp["distances"] = sp.csr_matrix((dist.ravel().astype(np.float32), (rows, cols)), shape=(n, n))
                ad.uns["neighbors"] = {"connectivities_key": "connectivities", "distances_key": "distances", "params": {"n_neighbors": 30}}
                scv.pp.moments(ad, n_pcs=None, n_neighbors=None)
            else:
                scv.pp.moments(ad, n_pcs=n_pcs, n_neighbors=30)
            if "X_umap" not in ad.obsm:
                try:
                    sc.tl.umap(ad)
                except Exception:
                    ad.obsm["X_umap"] = np.asarray(ad.obsm["X_pca"][:, :2], dtype=np.float32)

            # Build the exact 7-column DataFrame expected by cd.velocity (identical to
            # cdutil.adata_to_df_with_embed without 2 GB CSV write/read/rewrite thrashing).
            n_cells, n_genes = ad.n_obs, ad.n_vars
            mu = np.asarray(ad.layers["Mu"].toarray() if hasattr(ad.layers["Mu"], "toarray") else ad.layers["Mu"], dtype=np.float32)
            ms = np.asarray(ad.layers["Ms"].toarray() if hasattr(ad.layers["Ms"], "toarray") else ad.layers["Ms"], dtype=np.float32)
            emb = np.asarray(ad.obsm["X_umap"], dtype=np.float32)
            df_in = pd.DataFrame({
                "gene_name": np.repeat(np.asarray(ad.var_names, dtype=object), n_cells),
                "unsplice": mu.T.ravel(),
                "splice": ms.T.ravel(),
                "cellID": np.tile(np.asarray(ad.obs_names, dtype=object), n_genes),
                "clusters": np.tile(ad.obs[key].astype(str).to_numpy(), n_genes),
                "embedding1": np.tile(emb[:, 0], n_genes),
                "embedding2": np.tile(emb[:, 1], n_genes),
            })
            del mu, ms
            _, cd_df = cd.velocity(
                df_in,
                max_epoches=200,
                n_neighbors=30,
                speed_up=True,
                n_jobs=12,
                save_path=str(save_dir),
            )
            if cd_df is None or len(cd_df) == 0:
                raise RuntimeError("cellDancer returned empty DataFrame")

            # Pivot predicted splice and splice_predict - splice back to (n_obs, n_genes) matching ad.obs_names
            cd_df["s_vel"] = (cd_df["splice_predict"] - cd_df["splice"]).astype(np.float32)
            piv_s = cd_df.pivot_table(index="cellIndex", columns="gene_name", values="splice", aggfunc="first")
            piv_v = cd_df.pivot_table(index="cellIndex", columns="gene_name", values="s_vel", aggfunc="first")
            piv_s = piv_s.reindex(range(ad.n_obs))
            piv_v = piv_v.reindex(range(ad.n_obs))

            state = piv_s.to_numpy(dtype=np.float32)
            vel = piv_v.to_numpy(dtype=np.float32)
            genes = list(piv_v.columns)
            rt = time.time() - t0
            pm = _peak_mb()

            np.savez_compressed(
                npz,
                state=state,
                velocity=vel,
                var_names=np.asarray(genes, dtype=object),
                runtime_s=np.float64(rt),
                peak_mem_mb=np.float64(pm),
            )
            print(
                f"  [done] {name} celldancer seed={seed} n_genes={len(genes)} ({rt:.1f}s, {pm:.0f} MB)",
                flush=True,
            )
        except Exception as e:
            rt = time.time() - t0
            errp.write_text(json.dumps({"error": repr(e), "runtime_s": round(rt, 2)}, indent=2))
            print(f"  [FAIL] {name} celldancer seed={seed}: {e!r} ({rt:.1f}s)", flush=True)
        finally:
            if save_dir.exists():
                shutil.rmtree(save_dir, ignore_errors=True)
            gc.collect()


def main():
    # cellDancer 1.1.7 hardcodes `seed = 0` inside `_train_thread` (velocity_estimation.py:550)
    # and initializes from fixed pretrained weights (circle.pt / branch.pt), so its official
    # API is effectively deterministic -> single seed across all 14 non-atlas datasets.
    for name in [d for d in ALL_DATASETS if d != "gastrulation_atlas"]:
        print(f"\n==================== {name} (cellDancer) ====================", flush=True)
        run_celldancer_dataset(name, seeds=(0,))


if __name__ == "__main__":
    main()
