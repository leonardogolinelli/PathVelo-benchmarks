"""Stage 1 External Baselines Part C (`velobench-c2f` env, Python 3.9, PyTorch 1.11+cu113):
  - cell2fate (Aivazidis et al. Nat. Methods 2025, official raw-count NB dynamical model,
    auto `get_max_modules`, `batch_key` passed on multi-batch datasets, 3 seeds).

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

import cell2fate as c2f
import numpy as np
import scanpy as sc
import scipy.sparse as sp
import scvelo as scv
import scvi
import torch

warnings.filterwarnings("ignore")
scv.settings.verbosity = 0

ROOT = _BENCH_ROOT
DATA = ROOT / "data"
HUANG = ROOT / "cache/huang"
OUT_DIR = ROOT / "results/baselines"


def _peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


import sys
from benchmarks.common.huang_loader import ALL_DATASETS, CORE_DATASETS, load_raw_dataset


def load_raw_py39(name: str):
    ad, _, bkey = load_raw_dataset(name)
    return ad, bkey


def run_cell2fate_dataset(name: str, seeds=(0, 1, 2)):
    ad_raw, bkey = load_raw_py39(name)
    d = OUT_DIR / name
    d.mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        npz = d / f"cell2fate_seed{seed}.npz"
        errp = d / f"cell2fate_seed{seed}.error.json"
        if npz.exists() or errp.exists():
            print(f"  [skip] {name} cell2fate seed={seed}", flush=True)
            continue

        ad = ad_raw.copy()
        t0 = time.time()
        try:
            scvi.settings.seed = seed
            np.random.seed(seed)
            torch.manual_seed(seed)

            # Official cell2fate preprocessing (keeping all cells so every method is
            # evaluated on the exact same cells; raw integer counts kept in spliced/unspliced!)
            scv.pp.filter_genes(ad, min_shared_counts=20)
            ad_norm = ad.copy()
            ad_norm.X = ad.layers["unspliced"] + ad.layers["spliced"]
            sc.pp.normalize_total(ad_norm, target_sum=1e4)
            scv.pp.filter_genes_dispersion(ad_norm, n_top_genes=min(2000, ad_norm.n_vars))
            keep_genes = ad_norm.var_names
            del ad_norm
            ad = ad[:, keep_genes].copy()

            # Ensure dense float32 raw integer counts in spliced/unspliced as in c2f.utils.get_training_data
            for lk in ("spliced", "unspliced"):
                m = ad.layers[lk]
                ad.layers[lk] = np.asarray(m.toarray() if sp.issparse(m) else m, dtype=np.float32)

            n_modules = _safe_get_max_modules(ad)
            c2f.Cell2fate_DynamicalModel.setup_anndata(
                ad,
                spliced_label="spliced",
                unspliced_label="unspliced",
                batch_key=bkey,
            )
            mod = c2f.Cell2fate_DynamicalModel(ad, n_modules=n_modules)
            mod.train(use_gpu=torch.cuda.is_available(), batch_size=500)
            ad = mod.export_posterior(
                ad,
                sample_kwargs={
                    "num_samples": 20,
                    "batch_size": 500,
                    "use_gpu": torch.cuda.is_available(),
                    "return_samples": False,
                },
            )
            # Exact velocity formula from Cell2fate_DynamicalModel.compute_and_plot_total_velocity_scvelo
            mu_expr = mod.samples["post_sample_means"]["mu_expression"]
            mu_u = np.asarray(mu_expr[..., 0], dtype=np.float32)
            mu_s = np.asarray(mu_expr[..., 1], dtype=np.float32)
            beta = np.asarray(mod.samples["post_sample_means"]["beta_g"], dtype=np.float32)
            gamma = np.asarray(mod.samples["post_sample_means"]["gamma_g"], dtype=np.float32)
            vel = (beta * mu_u - gamma * mu_s).astype(np.float32)
            rt = time.time() - t0
            pm = _peak_mb()
            del mod, mu_expr, mu_u

            np.savez_compressed(
                npz,
                state=mu_s,
                velocity=vel,
                var_names=np.asarray(list(ad.var_names), dtype=object),
                runtime_s=np.float64(rt),
                peak_mem_mb=np.float64(pm),
                n_modules=np.int64(n_modules),
            )
            print(
                f"  [done] {name} cell2fate seed={seed} n_vars={ad.n_vars} n_mod={n_modules} ({rt:.1f}s, {pm:.0f} MB)",
                flush=True,
            )
        except Exception as e:
            rt = time.time() - t0
            errp.write_text(json.dumps({"error": repr(e), "runtime_s": round(rt, 2)}, indent=2))
            print(f"  [FAIL] {name} cell2fate seed={seed}: {e!r} ({rt:.1f}s)", flush=True)
            if name == "gastrulation_atlas":
                break
        finally:
            import pyro
            pyro.clear_param_store()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def _safe_get_max_modules(ad) -> int:
    try:
        return int(c2f.utils.get_max_modules(ad))
    except Exception as e:
        print(f"  [fallback get_max_modules via exact sklearn kNN due to {e!r}]", flush=True)
        from sklearn.neighbors import NearestNeighbors

        ac = ad.copy()
        ac.X = ac.layers["unspliced"] + ac.layers["spliced"]
        sc.pp.normalize_total(ac, target_sum=1e4)
        sc.pp.log1p(ac)
        sc.pp.highly_variable_genes(ac, min_mean=0.0125, max_mean=3, min_disp=0.5)
        if ac.var["highly_variable"].sum() >= 50:
            ac = ac[:, ac.var["highly_variable"]].copy()
        sc.pp.scale(ac, max_value=10)
        n_pcs = min(30, ac.n_vars - 1, ac.n_obs - 1)
        sc.pp.pca(ac, n_comps=n_pcs)
        xp = np.asarray(ac.obsm["X_pca"], dtype=np.float32)
        dist, idx = NearestNeighbors(n_neighbors=15, n_jobs=-1).fit(xp).kneighbors(xp)
        n = ac.n_obs
        rows = np.repeat(np.arange(n, dtype=np.int32), 15)
        cols = idx.ravel().astype(np.int32)
        conn = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n))
        ac.obsp["connectivities"] = conn.maximum(conn.T)
        ac.obsp["distances"] = sp.csr_matrix((dist.ravel().astype(np.float32), (rows, cols)), shape=(n, n))
        ac.uns["neighbors"] = {"connectivities_key": "connectivities", "distances_key": "distances", "params": {"n_neighbors": 15}}
        sc.tl.leiden(ac, resolution=0.75)
        n_cl = len(np.unique(ac.obs["leiden"]))
        n_mod = int(np.round(1.15 * n_cl))
        print(f"  [fallback] Leiden clusters={n_cl} -> n_modules={n_mod}", flush=True)
        return max(n_mod, 4)


def main():
    import subprocess

    if len(sys.argv) == 4 and sys.argv[1] == "--single":
        run_cell2fate_dataset(sys.argv[2], seeds=(int(sys.argv[3]),))
        return

    core5 = set(CORE_DATASETS) - {"gastrulation_atlas"}
    # Run all 14 non-atlas datasets first, then 89k atlas last; isolate each (dataset, seed)
    # in a fresh subprocess so Pyro's internal param/graph memory never leaks across runs.
    ordered = [d for d in ALL_DATASETS if d != "gastrulation_atlas"] + ["gastrulation_atlas"]
    for name in ordered:
        seeds = (0, 1, 2) if name in core5 else (0,)
        d = OUT_DIR / name
        todo = [s for s in seeds if not (d / f"cell2fate_seed{s}.npz").exists() and not (d / f"cell2fate_seed{s}.error.json").exists()]
        if not todo:
            print(f"  [skip all] {name} cell2fate", flush=True)
            continue
        print(f"\n==================== {name} (cell2fate) ====================", flush=True)
        for seed in todo:
            rc = subprocess.run([sys.executable, __file__, "--single", name, str(seed)]).returncode
            if rc != 0:
                errp = d / f"cell2fate_seed{seed}.error.json"
                if not errp.exists():
                    d.mkdir(parents=True, exist_ok=True)
                    errp.write_text(json.dumps({"error": f"Subprocess exited with code {rc} (likely OOM)"}, indent=2))
                print(f"  [FAIL] {name} cell2fate seed={seed}: subprocess exit {rc}", flush=True)
                if name == "gastrulation_atlas":
                    break


if __name__ == "__main__":
    main()
