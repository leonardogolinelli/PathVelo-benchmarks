"""Stage 1 External Baselines Part D (`velobench-utv` env, TensorFlow 2.17, UniTVelo 0.2.5.2):
  - UniTVelo Unified-time mode (FIT_OPTION='1', official default, 3 seeds)
  - UniTVelo Independent mode  (FIT_OPTION='2', official alternative, 3 seeds)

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
import os
import resource
import time
import warnings
from pathlib import Path

os.environ["TF_USE_LEGACY_KERAS"] = "1"

import numpy as np
import scanpy as sc
import scvelo as scv
import tensorflow as tf
import unitvelo as utv

warnings.filterwarnings("ignore")
scv.settings.verbosity = 0
import scipy.sparse as _sp
if hasattr(_sp, "csr_array") and not hasattr(_sp.csr_array, "getnnz"):
    _sp.csr_array.getnnz = _sp.csr_array._getnnz

ROOT = _BENCH_ROOT
DATA = ROOT / "data"
HUANG = ROOT / "cache/huang"
OUT_DIR = ROOT / "results/baselines"
WORK = Path("/tmp/utv_work")
WORK.mkdir(parents=True, exist_ok=True)
os.chdir(WORK)


def _peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


import sys
from benchmarks.common.huang_loader import ALL_DATASETS, load_raw_dataset


def load_raw_utv(name: str):
    ad, key, _ = load_raw_dataset(name)
    return ad, key


def run_utv_dataset(name: str, fit_option: str, seeds=(0, 1, 2)):
    mode_tag = "unitvelo_unified" if fit_option == "1" else "unitvelo_indep"
    ad_raw, key = load_raw_utv(name)
    d = OUT_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    has_gpu = len(tf.config.list_physical_devices("GPU")) > 0

    for seed in seeds:
        npz = d / f"{mode_tag}_seed{seed}.npz"
        errp = d / f"{mode_tag}_seed{seed}.error.json"
        if npz.exists() or errp.exists():
            print(f"  [skip] {name} {mode_tag} seed={seed}", flush=True)
            continue

        ad = ad_raw.copy()
        t0 = time.time()
        try:
            np.random.seed(seed)
            tf.random.set_seed(seed)

            # Official scVelo preprocessing matching UniTVelo defaults (MIN_SHARED_COUNTS=20, N_TOP_GENES=2000)
            scv.pp.filter_genes(ad, min_shared_counts=20)
            scv.pp.normalize_per_cell(ad)
            sc.pp.log1p(ad)
            sc.pp.highly_variable_genes(ad, n_top_genes=min(2000, ad.n_vars), subset=True)
            n_pcs = min(30, ad.n_vars - 1, ad.n_obs - 1)
            sc.pp.pca(ad, n_comps=n_pcs)
            if ad.n_obs > 4000:
                from sklearn.neighbors import NearestNeighbors
                xp = np.asarray(ad.obsm["X_pca"], dtype=np.float32)
                dist, idx = NearestNeighbors(n_neighbors=30, n_jobs=-1).fit(xp).kneighbors(xp)
                n = ad.n_obs
                rows = np.repeat(np.arange(n, dtype=np.int32), 30)
                cols = idx.ravel().astype(np.int32)
                conn = _sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n))
                ad.obsp["connectivities"] = conn.maximum(conn.T)
                ad.obsp["distances"] = _sp.csr_matrix((dist.ravel().astype(np.float32), (rows, cols)), shape=(n, n))
                ad.uns["neighbors"] = {"connectivities_key": "connectivities", "distances_key": "distances", "params": {"n_neighbors": 30}}
            else:
                sc.pp.neighbors(ad, n_pcs=n_pcs, n_neighbors=30)
            scv.pp.moments(ad, n_pcs=None, n_neighbors=None)

            cfg = utv.config.Configuration()
            cfg.FIT_OPTION = fit_option
            cfg.GPU = 0 if has_gpu else -1
            # Keep official defaults (R2_ADJUST=True, IROOT=None, MAX_ITER=12000)

            # Guard scv.pp.neighbors called inside utv.utils.init_adata_and_logs(normalize=False)
            # from crashing numba/pynndescent on >4000-cell datasets when neighbors are precomputed.
            _orig_scv_neighbors = scv.pp.neighbors
            def _safe_neighbors(adata_in, *args, **kwargs):
                if adata_in.n_obs > 4000 and "neighbors" in adata_in.uns:
                    return
                return _orig_scv_neighbors(adata_in, *args, **kwargs)
            scv.pp.neighbors = _safe_neighbors
            try:
                ad_out = utv.run_model(ad, label=key, config_file=cfg, normalize=False)
            finally:
                scv.pp.neighbors = _orig_scv_neighbors
            rt = time.time() - t0
            pm = _peak_mb()

            # CRITICAL: UniTVelo zeros gradients for ~velocity_genes yet still writes unoptimized
            # initial derivatives into layers['velocity']; scv.tl.velocity_graph uses ONLY
            # ad_out.var['velocity_genes']. Restrict saved outputs to UniTVelo's velocity_genes!
            if "velocity_genes" in ad_out.var:
                vg = ad_out.var["velocity_genes"].to_numpy(bool)
                ad_eval = ad_out[:, vg] if vg.sum() >= 2 else ad_out
            else:
                ad_eval = ad_out

            state = np.asarray(ad_eval.layers["Ms"], dtype=np.float32)
            vel = np.asarray(ad_eval.layers["velocity"], dtype=np.float32)
            np.savez_compressed(
                npz,
                state=state,
                velocity=vel,
                var_names=np.asarray(list(ad_eval.var_names), dtype=object),
                runtime_s=np.float64(rt),
                peak_mem_mb=np.float64(pm),
            )
            n_valid = int((np.isfinite(vel).all(0) & (np.abs(vel).sum(0) > 0)).sum())
            print(
                f"  [done] {name} {mode_tag} seed={seed} n_valid={n_valid}/{ad_out.n_vars} ({rt:.1f}s, {pm:.0f} MB)",
                flush=True,
            )
        except Exception as e:
            rt = time.time() - t0
            errp.write_text(json.dumps({"error": repr(e), "runtime_s": round(rt, 2)}, indent=2))
            print(f"  [FAIL] {name} {mode_tag} seed={seed}: {e!r} ({rt:.1f}s)", flush=True)
            if name == "gastrulation_atlas":
                break
        finally:
            tf.keras.backend.clear_session()
            gc.collect()


def main():
    # UniTVelo is bit-exact deterministic (verified seed0 vs seed1 max|diff|=0.0, ag=1.0000).
    # Sweep flagship unified mode ("1") across all 15 datasets (indep already completed on pancreas & erythroid_full).
    for name in ALL_DATASETS:
        print(f"\n==================== {name} (UniTVelo unified) ====================", flush=True)
        run_utv_dataset(name, "1", seeds=(0,))


if __name__ == "__main__":
    main()
