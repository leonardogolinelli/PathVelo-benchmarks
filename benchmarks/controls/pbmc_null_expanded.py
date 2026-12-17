"""Phase 2 (4): Expanded PBMC 68k mature negative control (~700-991 genes, multi-program).

Addresses Code Review B10 & Peer Reviews 1 (M7), 2 (B2), 3 (O4):
Under `min_shared_counts=20`, the cached PBMC 68k dataset only retained 106 genes
(13 genes / 1 program under `general_panel.gmt`), making program-space evaluation
degenerate (1D). At `min_shared_counts=2`, 991 genes pass filtering, yielding ~815 genes
and dozens of programs under `GO_Biological_Process_2025.gmt` and ~688 genes under
`Reactome_Pathways_2024.gmt`.

Runs PathVelo (gene, program pinv, program jvp, and fixed-auto pinv_full) alongside
scVelo stochastic and scVelo dynamical on the exact same `min_shared_counts=2` PBMC
cells & shared reference kNN/PCA graph, reporting:
  - null_mean_abs_net, null_max_abs_net, icvcoh
  - fixed Hodge R^2_grad (B5) AND shuffled-velocity R^2_grad null baseline
  - exact zero-velocity R^2_grad == 0.0 sanity verification
  - fixed auto residual rank `n_residual_auto`

Saves results/phase2_pbmc_null_expanded.json (~1-2 min GPU, ~1 GB VRAM).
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
import warnings
from pathlib import Path

import anndata as ad_mod
import numpy as np
import pandas as pd
import scanpy as sc
import scvelo as scv
import torch

import pathvelo as pv

from benchmarks.common.eval_common import evaluate_velocity, load_raw_stage1
from benchmarks.baselines.run_pathvelo import _scv_moments

warnings.filterwarnings("ignore")

ROOT = _BENCH_ROOT
GMT_DIR = ROOT / "gene_sets"
OUT = ROOT / "results/phase2_pbmc_null_expanded.json"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _dense(x) -> np.ndarray:
    return np.asarray(x.toarray() if hasattr(x, "toarray") else x, dtype=np.float32)


def _hodge_with_shuffled(
    state: np.ndarray,
    velocity: np.ndarray,
    ref_pca: np.ndarray,
    labels: np.ndarray,
    *,
    is_program: bool,
) -> dict:
    valid = np.isfinite(velocity).all(axis=0) & (np.abs(velocity).sum(axis=0) > 0)
    if valid.sum() < 2:
        return {"n_dims": int(valid.sum()), "r2_grad": None, "r2_grad_shuffled": None, "r2_grad_zero": None}
    Xv = np.asarray(state[:, valid], np.float32)
    Vv = np.asarray(velocity[:, valid], np.float32)

    def _run_one(Vmat: np.ndarray) -> float:
        tmp = ad_mod.AnnData(
            X=Xv,
            obs=pd.DataFrame({"label": labels}),
            layers={"Ms": Xv, "velocity": Vmat},
            obsm={"X_pca": ref_pca, "X_pathvelo": Xv, "velocity_gp": Vmat},
        )
        if is_program:
            pv.tl.pseudotime(
                tmp,
                space="program",
                state_key="X_pathvelo",
                velocity_key="velocity_gp",
                knn_rep="X_pca",
                n_neighbors=30,
            )
        else:
            pv.tl.pseudotime(tmp, space="gene", knn_rep="X_pca", n_neighbors=30)
        return round(float(tmp.uns["pathvelo_pseudotime"]["gradient_fraction"]), 4)

    rng = np.random.default_rng(0)
    V_sh = Vv[rng.permutation(len(Vv))]
    return {
        "n_dims": int(valid.sum()),
        "r2_grad": _run_one(Vv),
        "r2_grad_shuffled": _run_one(V_sh),
        "r2_grad_zero": _run_one(np.zeros_like(Vv)),
    }


def main():
    t0 = time.time()
    ds = load_raw_stage1("pbmc68k_ctrl")
    ref_pca = ds["ref_pca"]
    labels = ds["labels"]
    results: dict = {"n_cells": int(ds["adata"].n_obs), "min_shared_counts": 2, "pathvelo_panels": {}, "peers": {}}

    # 1. PathVelo on GO_BP (~815 genes), Reactome (~688 genes), and general_panel at min_shared_counts=2
    panels = [
        ("go_bp", GMT_DIR / "GO_Biological_Process_2025.gmt"),
        ("reactome", GMT_DIR / "Reactome_Pathways_2024.gmt"),
        ("general_panel", GMT_DIR / "general_panel.gmt"),
    ]
    for label, gmt_path in panels:
        ad = ds["adata"].copy()
        pv.pp.preprocess(ad, gmt_path, min_shared_counts=2, n_top_genes=2000, min_genes_per_program=12, n_unannotated=0)
        n_genes, n_progs = int(ad.n_vars), int(ad.varm["mask"].shape[1])
        m = pv.PathVelo(ad, seed=0, device=DEV)
        m.fit(seed=0, verbose=False)
        m.annotate()
        res = m.fit_residual_programs("auto", max_residual=12, seed=0)

        # Evaluate gene, pinv, jvp, and pinv_full on identical shared ref_knn & ref_pca
        m_jvp = pv.PathVelo(ad, program_projection="jvp", seed=0, device=DEV)
        m_jvp.module.load_state_dict(m.module.state_dict())
        out_jvp = m_jvp.get_outputs()

        spaces = {
            "gene": (_dense(ad.layers["Ms"]), np.asarray(ad.layers["velocity"], np.float32), False),
            "pinv": (np.asarray(ad.obsm["X_pathvelo"], np.float32), np.asarray(ad.obsm["velocity_gp"], np.float32), True),
            "jvp": (np.asarray(out_jvp["latent"], np.float32), np.asarray(out_jvp["velocity_gp"], np.float32), True),
            "pinv_full": (np.asarray(ad.obsm["X_pathvelo_full"], np.float32), np.asarray(ad.obsm["velocity_gp_full"], np.float32), True),
        }
        panel_out = {
            "n_genes": n_genes,
            "n_ann_programs": n_progs,
            "n_residual_auto": int(res["n_residual"]),
            "r2_before": round(float(res["r2_before"]), 4),
            "r2_after": round(float(res["r2_after"]), 4),
            "r2_val_before": round(float(res["r2_val_before"]), 4),
            "r2_val_after": round(float(res["r2_val_after"]), 4),
            "spaces": {},
        }
        for sp_name, (X_sp, V_sp, is_prog) in spaces.items():
            ev = evaluate_velocity(ds, X_sp, V_sp, space_label=sp_name)
            hg = _hodge_with_shuffled(X_sp, V_sp, ref_pca, labels, is_program=is_prog)
            panel_out["spaces"][sp_name] = {
                "n_dims": hg["n_dims"],
                "null_mean_abs_net": ev["null_mean_abs_net"],
                "null_max_abs_net": ev["null_max_abs_net"],
                "icvcoh": ev["icvcoh"],
                "hodge_r2_grad": hg["r2_grad"],
                "hodge_r2_grad_shuffled": hg["r2_grad_shuffled"],
                "hodge_r2_grad_zero": hg["r2_grad_zero"],
            }
        results["pathvelo_panels"][label] = panel_out
        print(
            f"  [PathVelo {label:13s}] G={n_genes:3d} K={n_progs:3d} r_auto={res['n_residual']:2d} | "
            f"gene |net|={panel_out['spaces']['gene']['null_mean_abs_net']:.3f} R2g={panel_out['spaces']['gene']['hodge_r2_grad']:.3f} "
            f"(shuf={panel_out['spaces']['gene']['hodge_r2_grad_shuffled']:.3f}) | "
            f"pinv |net|={panel_out['spaces']['pinv']['null_mean_abs_net']:.3f} R2g={panel_out['spaces']['pinv']['hodge_r2_grad']:.3f} "
            f"(shuf={panel_out['spaces']['pinv']['hodge_r2_grad_shuffled']:.3f})",
            flush=True,
        )

    # 2. scVelo stochastic & dynamical on the exact same min_shared_counts=2 PBMC matrix (~991 genes)
    for mode in ("stochastic", "dynamical"):
        ad_s = ds["adata"].copy()
        scv.pp.filter_genes(ad_s, min_shared_counts=2)
        scv.pp.normalize_per_cell(ad_s)
        sc.pp.log1p(ad_s)
        sc.pp.highly_variable_genes(ad_s, n_top_genes=min(2000, ad_s.n_vars), subset=True)
        _scv_moments(ad_s, n_pcs=30, n_neighbors=30)
        if mode == "dynamical":
            scv.tl.recover_dynamics(ad_s, n_jobs=8, show_progress_bar=False)
        scv.tl.velocity(ad_s, mode=mode)
        V_s = np.asarray(ad_s.layers["velocity"], np.float32)
        X_s = _dense(ad_s.layers["Ms"])
        valid = np.isfinite(V_s).all(axis=0) & (np.abs(V_s).sum(axis=0) > 0)
        ev_s = evaluate_velocity(ds, X_s[:, valid], V_s[:, valid], space_label="gene")
        hg_s = _hodge_with_shuffled(X_s[:, valid], V_s[:, valid], ref_pca, labels, is_program=False)
        results["peers"][f"scvelo_{mode}"] = {
            "n_genes": int(valid.sum()),
            "null_mean_abs_net": ev_s["null_mean_abs_net"],
            "null_max_abs_net": ev_s["null_max_abs_net"],
            "icvcoh": ev_s["icvcoh"],
            "hodge_r2_grad": hg_s["r2_grad"],
            "hodge_r2_grad_shuffled": hg_s["r2_grad_shuffled"],
            "hodge_r2_grad_zero": hg_s["r2_grad_zero"],
        }
        print(
            f"  [scvelo_{mode:10s}] G={int(valid.sum()):3d} | |net|={ev_s['null_mean_abs_net']:.3f} "
            f"ICV={ev_s['icvcoh']:.3f} R2g={hg_s['r2_grad']:.3f} (shuf={hg_s['r2_grad_shuffled']:.3f})",
            flush=True,
        )

    results["runtime_s"] = round(time.time() - t0, 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {OUT} in {results['runtime_s']}s", flush=True)


if __name__ == "__main__":
    main()
