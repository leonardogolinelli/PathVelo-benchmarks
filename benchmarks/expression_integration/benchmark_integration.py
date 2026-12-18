"""3-atlas x 3-seed scIB integration benchmark for PathVelo mode='expression' vs expiMap & scVI.

Evaluates four models on three canonical human scIB atlases (Human Immune, Adult Human Pancreas,
Human Lung) across seeds 0, 1, 2 with exact Reactome gene + binary mask parity:
  - `pathvelo`: PathVelo `mode="expression"` with `batch_key` (default 400 epochs)
  - `pathvelo_unbatched`: PathVelo `mode="expression"` with `batch_key=None` (ablation)
  - `expimap`: scArches `EXPIMAP` (official NB + L1 pathway mask baseline)
  - `scvi`: `scvi-tools` `SCVI` (30-D unconstrained nonlinear NB ceiling on matched genes)

Uses official `scib_metrics.benchmark.Benchmarker` with `pre_integrated_embedding_obsm_key="X_pca"`
and optionally exports compact (~5 MB) pretrained reference checkpoints (`include_residual_latent=False`,
with embedded upstream provenance/citation `license_metadata`) via `--export-references`.

Usage:
    python benchmarks/expression_integration/benchmark_integration.py \
        --atlases immune pancreas lung --seeds 0 1 2 \
        --scvi-python /path/to/exprbench/bin/python \
        --scarches-python /path/to/exprbench/bin/python \
        --eval-python /path/to/exprbench/bin/python \
        --export-references
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
import warnings
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from benchmarks.common.paths import CACHE_DIR, DATA_DIR, RESULTS_DIR
from benchmarks.expression_integration.prepare_atlases import ATLAS_REGISTRY

warnings.filterwarnings("ignore")

DEFAULT_DATA_DIR = DATA_DIR / "expression"
DEFAULT_WORK_DIR = CACHE_DIR / "expression_integration"
DEFAULT_OUT_DIR = RESULTS_DIR / "expression_integration"


def _to_dense_f32(x) -> np.ndarray:
    return np.asarray(x.toarray() if sp.issparse(x) else x, dtype=np.float32)


def _prepare_matched_atlas(
    atlas: str, raw_path: Path, atlas_dir: Path, n_top_genes: int = 2000
) -> Path:
    import pathvelo as pv
    import scanpy as sc

    matched_path = atlas_dir / "matched.h5ad"
    if matched_path.exists():
        return matched_path

    spec = ATLAS_REGISTRY[atlas]
    batch_key = str(spec["batch_key"])
    label_key = str(spec["label_key"])
    counts_layer = str(spec["counts_layer"])

    atlas_dir.mkdir(parents=True, exist_ok=True)
    raw = ad.read_h5ad(raw_path)
    assert batch_key in raw.obs and label_key in raw.obs, (
        f"Missing obs keys in {raw_path}"
    )
    assert counts_layer in raw.layers, f"Missing layers[{counts_layer!r}] in {raw_path}"

    a = raw.copy()
    pv.pp.preprocess(
        a,
        "reactome",
        mode="expression",
        layer=counts_layer,
        batch_key=batch_key,
        n_top_genes=n_top_genes,
    )
    # Integer-rounded counts for NB peers (handles non-integer celseq/smarter in Pancreas).
    c_raw = a.layers[counts_layer]
    if sp.issparse(c_raw):
        c_int = c_raw.astype(np.float32).copy()
        c_int.data = np.maximum(np.rint(c_int.data), 0.0).astype(np.float32)
        a.layers["counts_int"] = c_int
    else:
        a.layers["counts_int"] = np.maximum(
            np.rint(np.asarray(c_raw, np.float32)), 0.0
        ).astype(np.float32)

    # Pre-integrated 30-PC embedding for scib-metrics Unintegrated / PCR reference.
    a_pca = ad.AnnData(X=a.X.copy())
    sc.pp.pca(a_pca, n_comps=30, random_state=0)
    a.obsm["X_pca"] = np.asarray(a_pca.obsm["X_pca"], dtype=np.float32)

    a.write_h5ad(matched_path)
    print(
        f"[{atlas}] Prepared {matched_path}: shape={a.shape}, "
        f"programs={a.varm['mask'].shape[1]}, batches={a.obs[batch_key].nunique()}, "
        f"labels={a.obs[label_key].nunique()}",
        flush=True,
    )
    return matched_path


def _run_pathvelo_seed(
    atlas: str,
    matched_path: Path,
    out_dir: Path,
    seed: int,
    *,
    batched: bool,
    export_ref_dir: Path | None = None,
    force: bool = False,
) -> None:
    import pathvelo as pv
    import torch

    method = "pathvelo" if batched else "pathvelo_unbatched"
    emb_path = out_dir / f"emb_{method}_s{seed}.npy"
    meta_path = out_dir / f"meta_{method}_s{seed}.json"
    ref_ckpt = (
        export_ref_dir / f"{atlas}_reactome_v018.pt"
        if (export_ref_dir is not None and batched and seed == 0)
        else None
    )
    if (
        emb_path.exists()
        and meta_path.exists()
        and (ref_ckpt is None or ref_ckpt.exists())
        and not force
    ):
        print(f"  [skip] {atlas} {method} seed={seed}", flush=True)
        return

    spec = ATLAS_REGISTRY[atlas]
    batch_key = str(spec["batch_key"]) if batched else None
    adata = ad.read_h5ad(matched_path)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    model = pv.PathVelo(adata, mode="expression", batch_key=batch_key, seed=seed)
    model.fit(seed=seed)
    z = model.get_outputs()["latent"].astype(np.float32)
    elapsed = time.perf_counter() - t0
    peak_mb = (
        torch.cuda.max_memory_allocated() / (1024**2)
        if torch.cuda.is_available()
        else 0.0
    )
    diag = model.diagnostics()

    np.save(emb_path, z)
    meta = {
        "atlas": atlas,
        "method": method,
        "seed": seed,
        "pathvelo_version": pv.__version__,
        "z_shape": list(z.shape),
        "wall_seconds": round(elapsed, 2),
        "peak_vram_mb": round(peak_mb, 1),
        "programs_in_use": int(diag["programs_in_use"]),
        "median_gene_r2": round(float(diag["median_gene_r2"]), 4),
        "median_within_batch_gene_r2": (
            round(float(diag["median_within_batch_gene_r2"]), 4)
            if "median_within_batch_gene_r2" in diag
            else None
        ),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(
        f"  [{atlas}] {method} s={seed}: {elapsed:.1f}s | VRAM={peak_mb:.0f} MB | "
        f"prog={meta['programs_in_use']} | r2={meta['median_gene_r2']:.3f}",
        flush=True,
    )

    if ref_ckpt is not None:
        export_ref_dir.mkdir(parents=True, exist_ok=True)
        lic = {
            "atlas": atlas,
            "pathway_panel": "Reactome_Pathways_2024",
            "pathvelo_version": pv.__version__,
            "code_license": "MIT",
            "pathway_panel_license": "CC0 1.0",
            "training_data_terms": (
                "Upstream scIB Figshare (doi:10.6084/m9.figshare.12420968.v8) "
                "& primary study terms; citation required."
            ),
            "training_data_citation": str(spec["citation"]),
            "training_data_url": str(spec["url"]),
            "contains_cell_data": False,
            "n_training_cells": int(adata.n_obs),
            "n_genes": int(adata.n_vars),
            "n_programs": int(adata.varm["mask"].shape[1]),
            "n_batches": int(adata.obs[str(spec["batch_key"])].nunique()),
        }
        model.save(ref_ckpt, include_residual_latent=False, license_metadata=lic)
        print(
            f"  [export] {ref_ckpt} ({ref_ckpt.stat().st_size / 1e6:.2f} MB)",
            flush=True,
        )

    del model, adata
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _worker_expimap(atlas: str, matched_path: Path, out_dir: Path, seed: int) -> None:
    if not hasattr(ad, "read"):
        ad.read = ad.read_h5ad
    import scarches as sca
    import torch

    spec = ATLAS_REGISTRY[atlas]
    batch_key = str(spec["batch_key"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    adata = ad.read_h5ad(matched_path)
    ad_run = adata.copy()
    # Dense float32 integer counts avoids scarches 0.6.1 + scipy 1.15+ sparse .kind bug.
    ad_run.X = _to_dense_f32(ad_run.layers["counts_int"])
    ad_run.varm["I"] = np.asarray(ad_run.varm["mask"], dtype=np.float32)

    t0 = time.perf_counter()
    model = sca.models.EXPIMAP(
        adata=ad_run,
        condition_key=batch_key,
        hidden_layer_sizes=[256, 256, 256],
        recon_loss="nb",
        soft_mask=False,
    )
    model.train(
        n_epochs=400,
        batch_size=256,
        alpha_epoch_anneal=100,
        alpha=0.7,
        alpha_kl=0.5,
        weight_decay=0.0,
        use_early_stopping=True,
        monitor_only_val=False,
        early_stopping_kwargs={
            "early_stopping_metric": "val_unweighted_loss",
            "threshold": 0,
            "patience": 50,
            "reduce_lr": True,
            "lr_patience": 13,
            "lr_factor": 0.1,
        },
        seed=seed,
    )
    z = model.get_latent(mean=True, only_active=False).astype(np.float32)
    elapsed = time.perf_counter() - t0
    peak_mb = (
        torch.cuda.max_memory_allocated() / (1024**2)
        if torch.cuda.is_available()
        else 0.0
    )

    np.save(out_dir / f"emb_expimap_s{seed}.npy", z)
    meta = {
        "atlas": atlas,
        "method": "expimap",
        "seed": seed,
        "z_shape": list(z.shape),
        "wall_seconds": round(elapsed, 2),
        "peak_vram_mb": round(peak_mb, 1),
    }
    (out_dir / f"meta_expimap_s{seed}.json").write_text(json.dumps(meta, indent=2))
    print(
        f"  [{atlas}] expimap s={seed}: {elapsed:.1f}s | VRAM={peak_mb:.0f} MB",
        flush=True,
    )


def _worker_scvi(atlas: str, matched_path: Path, out_dir: Path, seed: int) -> None:
    import scvi
    import torch

    spec = ATLAS_REGISTRY[atlas]
    batch_key = str(spec["batch_key"])
    scvi.settings.seed = seed
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    adata = ad.read_h5ad(matched_path)
    t0 = time.perf_counter()
    scvi.model.SCVI.setup_anndata(adata, layer="counts_int", batch_key=batch_key)
    model = scvi.model.SCVI(adata, n_layers=2, n_latent=30, gene_likelihood="nb")
    model.train(
        max_epochs=400, batch_size=256, early_stopping=True, enable_progress_bar=False
    )
    z = model.get_latent_representation().astype(np.float32)
    elapsed = time.perf_counter() - t0
    peak_mb = (
        torch.cuda.max_memory_allocated() / (1024**2)
        if torch.cuda.is_available()
        else 0.0
    )

    np.save(out_dir / f"emb_scvi_s{seed}.npy", z)
    meta = {
        "atlas": atlas,
        "method": "scvi",
        "seed": seed,
        "z_shape": list(z.shape),
        "wall_seconds": round(elapsed, 2),
        "peak_vram_mb": round(peak_mb, 1),
    }
    (out_dir / f"meta_scvi_s{seed}.json").write_text(json.dumps(meta, indent=2))
    print(
        f"  [{atlas}] scvi s={seed}: {elapsed:.1f}s | VRAM={peak_mb:.0f} MB", flush=True
    )


def _worker_eval(
    atlas: str, matched_path: Path, out_dir: Path, methods: list[str], seeds: list[int]
) -> None:
    import scib_metrics.nearest_neighbors._dataclass as _scib_nn_dc
    import umap.umap_ as _umap_mod
    from scib_metrics.benchmark import BatchCorrection, Benchmarker, BioConservation
    from sklearn.neighbors import KNeighborsClassifier

    # Work around umap 0.6 numba contiguous-array strictness on sliced knn arrays.
    _orig_fss = _umap_mod.fuzzy_simplicial_set

    def _contiguous_fss(X, n_neighbors, random_state, metric, *args, **kwargs):
        if "knn_indices" in kwargs and kwargs["knn_indices"] is not None:
            kwargs["knn_indices"] = np.ascontiguousarray(kwargs["knn_indices"])
        if "knn_dists" in kwargs and kwargs["knn_dists"] is not None:
            kwargs["knn_dists"] = np.ascontiguousarray(
                kwargs["knn_dists"], dtype=np.float32
            )
        return _orig_fss(X, n_neighbors, random_state, metric, *args, **kwargs)

    _umap_mod.fuzzy_simplicial_set = _contiguous_fss
    _scib_nn_dc.fuzzy_simplicial_set = _contiguous_fss

    spec = ATLAS_REGISTRY[atlas]
    batch_key = str(spec["batch_key"])
    label_key = str(spec["label_key"])
    adata = ad.read_h5ad(matched_path)
    y_lbl = adata.obs[label_key].astype(str).to_numpy()
    b_lbl = adata.obs[batch_key].astype(str).to_numpy()

    rows = []
    for seed in seeds:
        emb_keys = ["X_pca"]
        key_to_method = {"X_pca": "unintegrated_pca"}
        for m in methods:
            p = out_dir / f"emb_{m}_s{seed}.npy"
            if p.exists():
                k = f"X_{m}_s{seed}"
                adata.obsm[k] = np.load(p).astype(np.float32)
                emb_keys.append(k)
                key_to_method[k] = m

        bm = Benchmarker(
            adata,
            batch_key=batch_key,
            label_key=label_key,
            embedding_obsm_keys=emb_keys,
            pre_integrated_embedding_obsm_key="X_pca",
            bio_conservation_metrics=BioConservation(),
            batch_correction_metrics=BatchCorrection(),
            n_jobs=8,
        )
        bm.benchmark()
        df = bm.get_results(min_max_scale=False)
        for k, m_name in key_to_method.items():
            if k not in df.index:
                continue
            row: dict[str, object] = {"atlas": atlas, "method": m_name, "seed": seed}
            for col in df.columns:
                val = df.loc[k, col]
                try:
                    row[str(col)] = float(val)
                except (TypeError, ValueError):
                    pass
            # Read runtime/VRAM metadata if present
            mp = out_dir / f"meta_{m_name}_s{seed}.json"
            if mp.exists():
                meta = json.loads(mp.read_text())
                row["wall_seconds"] = float(meta.get("wall_seconds", np.nan))
                row["peak_vram_mb"] = float(meta.get("peak_vram_mb", np.nan))
                if "programs_in_use" in meta:
                    row["programs_in_use"] = int(meta["programs_in_use"])
            # Pancreas endocrine-only `smarter` exocrine leakage audit (15-NN excluding self)
            if atlas == "pancreas" and m_name != "unintegrated_pca":
                z = adata.obsm[k]
                sm = b_lbl == "smarter"
                if int(sm.sum()) > 0:
                    knn = KNeighborsClassifier(n_neighbors=15).fit(z[~sm], y_lbl[~sm])
                    pred_sm = knn.predict(z[sm])
                    row["smarter_acc"] = float((pred_sm == y_lbl[sm]).mean())
                    row["smarter_exo_leak"] = float(
                        np.isin(pred_sm, ["acinar", "ductal"]).mean()
                    )
            rows.append(row)
        # Free per-seed embeddings from obsm before next seed
        for k in emb_keys:
            if k != "X_pca":
                del adata.obsm[k]

    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_dir / "scib_per_seed.csv", index=False)
    print(
        f"  [{atlas}] Saved {out_dir / 'scib_per_seed.csv'} ({len(out_df)} rows)",
        flush=True,
    )


def _run_subproc(python_bin: str, args: list[str]) -> None:
    cmd = [python_bin, str(Path(__file__).resolve()), *args]
    subprocess.run(cmd, check=True)


def _aggregate(atlases: list[str], work_dir: Path, out_dir: Path) -> None:
    dfs = []
    for a in atlases:
        p = work_dir / a / "outputs" / "scib_per_seed.csv"
        if p.exists():
            dfs.append(pd.read_csv(p))
    if not dfs:
        return
    full = pd.concat(dfs, ignore_index=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    full.to_csv(out_dir / "integration_per_seed.csv", index=False)

    num_cols = [c for c in full.columns if c not in ("atlas", "method", "seed")]
    # Per-atlas mean & SD across seeds
    per_atlas: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    summary_rows = []
    for atlas in atlases:
        sub_a = full[full["atlas"] == atlas]
        per_atlas[atlas] = {}
        for method, grp in sub_a.groupby("method", sort=False):
            m_dict: dict[str, dict[str, float]] = {}
            srow: dict[str, object] = {
                "atlas": atlas,
                "method": method,
                "n_seeds": len(grp),
            }
            for col in num_cols:
                vals = grp[col].dropna().to_numpy(dtype=np.float64)
                if len(vals):
                    mu, sd = float(vals.mean()), float(vals.std(ddof=0))
                    m_dict[col] = {"mean": round(mu, 4), "sd": round(sd, 4)}
                    srow[f"{col}_mean"] = round(mu, 4)
                    srow[f"{col}_sd"] = round(sd, 4)
            per_atlas[atlas][str(method)] = m_dict
            summary_rows.append(srow)

    # 3-atlas macro average (mean across atlases of per-atlas seed means, plus per-seed macro mean±SD)
    macro: dict[str, dict[str, dict[str, float]]] = {}
    for method, grp in full.groupby("method", sort=False):
        by_seed = grp.groupby("seed")[num_cols].mean(numeric_only=True)
        m_dict = {}
        for col in num_cols:
            vals = by_seed[col].dropna().to_numpy(dtype=np.float64)
            if len(vals):
                m_dict[col] = {
                    "mean": round(float(vals.mean()), 4),
                    "sd": round(float(vals.std(ddof=0)), 4),
                }
        macro[str(method)] = m_dict

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "integration_summary.csv", index=False)
    payload = {
        "atlases": atlases,
        "per_atlas_mean_sd": per_atlas,
        "macro_mean_sd": macro,
    }
    (out_dir / "integration_3atlas_3seed.json").write_text(
        json.dumps(payload, indent=2)
    )
    print(f"\n=== Integration Summary ({len(atlases)} atlases) ===", flush=True)
    cols_show = [
        c
        for c in (
            "atlas",
            "method",
            "Total_mean",
            "Total_sd",
            "Bio conservation_mean",
            "Batch correction_mean",
            "wall_seconds_mean",
        )
        if c in summary_df.columns
    ]
    print(summary_df[cols_show].to_string(index=False), flush=True)
    print("\n=== Macro Mean ± SD across atlases ===", flush=True)
    for m, d in macro.items():
        tot = d.get("Total", {})
        bio = d.get("Bio conservation", {})
        bat = d.get("Batch correction", {})
        rt = d.get("wall_seconds", {})
        print(
            f"  {m:20s}: Total={tot.get('mean', float('nan')):.4f}±{tot.get('sd', 0):.4f} | "
            f"Bio={bio.get('mean', float('nan')):.4f} | Batch={bat.get('mean', float('nan')):.4f} | "
            f"Time={rt.get('mean', float('nan')):.1f}s",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="3-atlas x 3-seed scIB expression integration benchmark."
    )
    ap.add_argument(
        "--atlases",
        nargs="+",
        choices=["immune", "pancreas", "lung"],
        default=["immune", "pancreas", "lung"],
    )
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument(
        "--methods",
        nargs="+",
        choices=["pathvelo", "pathvelo_unbatched", "expimap", "scvi"],
        default=["pathvelo", "pathvelo_unbatched", "expimap", "scvi"],
    )
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--peer-python", type=str, default=None)
    ap.add_argument("--scvi-python", type=str, default=None)
    ap.add_argument("--scarches-python", type=str, default=None)
    ap.add_argument("--eval-python", type=str, default=None)
    ap.add_argument("--export-references", action="store_true")
    ap.add_argument("--only-eval", action="store_true")
    ap.add_argument("--force", action="store_true")
    # Internal worker dispatch
    ap.add_argument("--worker", choices=["expimap", "scvi", "eval"], default=None)
    ap.add_argument("--worker-atlas", type=str, default=None)
    ap.add_argument("--worker-matched", type=Path, default=None)
    ap.add_argument("--worker-out", type=Path, default=None)
    ap.add_argument("--worker-seed", type=int, default=0)
    args = ap.parse_args()

    if args.worker == "expimap":
        _worker_expimap(
            args.worker_atlas, args.worker_matched, args.worker_out, args.worker_seed
        )
        return
    if args.worker == "scvi":
        _worker_scvi(
            args.worker_atlas, args.worker_matched, args.worker_out, args.worker_seed
        )
        return
    if args.worker == "eval":
        _worker_eval(
            args.worker_atlas,
            args.worker_matched,
            args.worker_out,
            args.methods,
            args.seeds,
        )
        return

    scvi_py = args.scvi_python or args.peer_python or sys.executable
    scarches_py = args.scarches_python or args.peer_python or sys.executable
    eval_py = args.eval_python or args.peer_python or sys.executable
    ref_dir = args.out_dir / "references" if args.export_references else None

    for atlas in args.atlases:
        raw_path = args.data_dir / str(ATLAS_REGISTRY[atlas]["filename"])
        atlas_dir = args.work_dir / atlas
        out_dir = atlas_dir / "outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        matched_path = _prepare_matched_atlas(atlas, raw_path, atlas_dir)

        if not args.only_eval:
            for seed in args.seeds:
                if "pathvelo" in args.methods:
                    _run_pathvelo_seed(
                        atlas,
                        matched_path,
                        out_dir,
                        seed,
                        batched=True,
                        export_ref_dir=ref_dir,
                        force=args.force,
                    )
                if "pathvelo_unbatched" in args.methods:
                    _run_pathvelo_seed(
                        atlas,
                        matched_path,
                        out_dir,
                        seed,
                        batched=False,
                        force=args.force,
                    )
                if "expimap" in args.methods:
                    if (
                        args.force
                        or not (out_dir / f"emb_expimap_s{seed}.npy").exists()
                    ):
                        _run_subproc(
                            scarches_py,
                            [
                                "--worker",
                                "expimap",
                                "--worker-atlas",
                                atlas,
                                "--worker-matched",
                                str(matched_path),
                                "--worker-out",
                                str(out_dir),
                                "--worker-seed",
                                str(seed),
                            ],
                        )
                    else:
                        print(f"  [skip] {atlas} expimap seed={seed}", flush=True)
                if "scvi" in args.methods:
                    if args.force or not (out_dir / f"emb_scvi_s{seed}.npy").exists():
                        _run_subproc(
                            scvi_py,
                            [
                                "--worker",
                                "scvi",
                                "--worker-atlas",
                                atlas,
                                "--worker-matched",
                                str(matched_path),
                                "--worker-out",
                                str(out_dir),
                                "--worker-seed",
                                str(seed),
                            ],
                        )
                    else:
                        print(f"  [skip] {atlas} scvi seed={seed}", flush=True)

        _run_subproc(
            eval_py,
            [
                "--worker",
                "eval",
                "--worker-atlas",
                atlas,
                "--worker-matched",
                str(matched_path),
                "--worker-out",
                str(out_dir),
                "--methods",
                *args.methods,
                "--seeds",
                *[str(s) for s in args.seeds],
            ],
        )

    _aggregate(args.atlases, args.work_dir, args.out_dir)


if __name__ == "__main__":
    main()
