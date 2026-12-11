"""Unbiased per-stage ranking of annotated gene-program velocities (velocity_gp) on mouse pancreas.

Reads the saved benchmark output results/baselines/pancreas/lineagevi_pinv_seed0.npz
(K = 68 programs, N = 3,696 cells), z-standardizes each program's velocity_gp across
cells (removing decoder-weight scale differences across programs), and ranks the
exact unedited top-3 increasing and top-2 decreasing programs per developmental stage
with one-vs-rest Mann-Whitney U tests (Benjamini-Hochberg FDR).

Saves results/pancreas_top_velocity_programs.json.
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
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

ROOT = _BENCH_ROOT
from benchmarks.common.eval_common import load_raw_stage1  # noqa: E402

STAGE_ORDER = [
    "Ductal",
    "Ngn3 low EP",
    "Ngn3 high EP",
    "Pre-endocrine",
    "Alpha",
    "Beta",
    "Delta",
    "Epsilon",
]


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(p)
    out[order] = np.clip(ranked, 0.0, 1.0)
    return out


def main() -> None:
    npz = np.load(ROOT / "results/baselines/pancreas/lineagevi_pinv_seed0.npz", allow_pickle=True)
    vel = np.asarray(npz["velocity"], dtype=np.float64)
    progs = [str(p) for p in npz["var_names"]]
    ds = load_raw_stage1("pancreas")
    labels = np.asarray(ds["labels"], dtype=str)

    # Z-standardize each program across cells so programs with different W norms are comparable
    vel_z = (vel - vel.mean(axis=0, keepdims=True)) / np.maximum(vel.std(axis=0, keepdims=True), 1e-8)

    stages_out = []
    for stage in STAGE_ORDER:
        m = labels == stage
        n_cells = int(m.sum())
        mean_z = vel_z[m].mean(axis=0)
        mean_raw = vel[m].mean(axis=0)
        pvals = np.array(
            [
                mannwhitneyu(vel_z[m, j], vel_z[~m, j], alternative="two-sided").pvalue
                for j in range(vel.shape[1])
            ],
            dtype=np.float64,
        )
        padj = _bh_fdr(pvals)

        up_idx = np.argsort(-mean_z)[:3]
        dn_idx = np.argsort(mean_z)[:2]

        def _pack(indices):
            return [
                {
                    "program": progs[int(i)],
                    "mean_z": round(float(mean_z[i]), 3),
                    "mean_v_raw": round(float(mean_raw[i]), 3),
                    "padj": float(f"{padj[i]:.2e}"),
                }
                for i in indices
            ]

        entry = {
            "stage": stage,
            "n_cells": n_cells,
            "top3_up": _pack(up_idx),
            "top2_down": _pack(dn_idx),
        }
        stages_out.append(entry)
        up_s = "; ".join(f"{r['program']} ({r['mean_z']:+.2f}, p={r['padj']:.1e})" for r in entry["top3_up"])
        dn_s = "; ".join(f"{r['program']} ({r['mean_z']:+.2f}, p={r['padj']:.1e})" for r in entry["top2_down"])
        print(f"{stage:14s} (n={n_cells:3d}) | UP: {up_s}")
        print(f"{'':23s} | DN: {dn_s}")

    out_path = ROOT / "results/pancreas_top_velocity_programs.json"
    out_path.write_text(
        json.dumps(
            {
                "dataset": "pancreas",
                "source_npz": "results/baselines/pancreas/lineagevi_pinv_seed0.npz",
                "n_cells": int(vel.shape[0]),
                "n_programs": int(vel.shape[1]),
                "standardization": "per-program z-score across all cells",
                "stages": stages_out,
            },
            indent=2,
        )
    )
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
