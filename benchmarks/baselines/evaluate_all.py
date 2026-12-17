"""Unified Stage 1 External Baseline Aggregator (`pathvelo-gpu` env).

Reads EVERY standardized `.npz` file in `results/baselines/<dataset>/<method>_seed<seed>.npz`
produced across ALL isolated conda environments (`pathvelo-gpu`, `velobench`, `velobench-c2f`,
`velobench-utv`), evaluates every run through the SINGLE shared Huang/VeloBench evaluator
(`eval_common.py`), computes cross-seed agreement across 3 seeds, and writes:
  - `results/baselines/stage1_all_summary.json`
  - Clean console comparison tables for all 6 datasets.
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
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmarks.common.eval_common import ALL_DATASETS, OUT_DIR, cross_seed_agreement, evaluate_velocity, load_raw_stage1

warnings.filterwarnings("ignore")

DATASETS = ALL_DATASETS

METHOD_ORDER = [
    "lineagevi_gene",
    "lineagevi_pinv",
    "lineagevi_jvp",
    "scvelo_stochastic",
    "scvelo_dynamical",
    "scvelo_stochastic_sharednorm",
    "scvelo_dynamical_sharednorm",
    "velovi",
    "velovi_sharednorm",
    "regvelo",
    "cell2fate",
    "unitvelo_unified",
    "unitvelo_indep",
    "celldancer",
]


def aggregate_method(mlist: list[dict], runs: list[tuple[np.ndarray, list[str]]]) -> dict:
    out: dict = {
        "n_seeds": len(mlist),
        "cross_seed_ag": cross_seed_agreement(runs),
        "seed0": mlist[0],
    }
    for k in (
        "n_valid_features",
        "cbdir_mean",
        "net_mean",
        "net_min",
        "icvcoh",
        "pt_auc",
        "pt_spearman",
        "root50_purity",
        "hodge_r2_grad",
        "hodge_backflow",
        "null_mean_abs_net",
        "null_max_abs_net",
        "runtime_s",
        "peak_mem_mb",
    ):
        vals = [x[k] for x in mlist if k in x and x[k] is not None and np.isfinite(x[k])]
        if vals:
            out[k] = round(float(np.mean(vals)), 4)
            if len(vals) > 1:
                out[f"{k}_std"] = round(float(np.std(vals)), 4)
    if "fwd" in mlist[0]:
        out["fwd_mean"] = round(float(np.mean([x["fwd"] for x in mlist])), 1)
        out["bwd_mean"] = round(float(np.mean([x["bwd"] for x in mlist])), 1)
        out["n_trans"] = mlist[0]["n_trans"]
    return out


def _fmt_row(method: str, m: dict, kind: str) -> str:
    if "error" in m and "n_seeds" not in m:
        return f"  {method:30s}: FAILED ({m['error'][:60]})"
    if kind == "control":
        ag = f" ag={m['cross_seed_ag']:.3f}" if m.get("cross_seed_ag") is not None else ""
        return (
            f"  {method:30s}: |net|={m.get('null_mean_abs_net', np.nan):.3f} "
            f"max={m.get('null_max_abs_net', np.nan):.3f} icv={m.get('icvcoh', np.nan):.3f} "
            f"R2g={m.get('hodge_r2_grad', np.nan):.3f}{ag} ({m.get('runtime_s', 0):.1f}s)"
        )
    ag = f" ag={m['cross_seed_ag']:.3f}" if m.get("cross_seed_ag") is not None else ""
    pt = f" PT={m['pt_auc']:.3f}" if m.get("pt_auc") is not None else ""
    sp_r = f" rho={m['pt_spearman']:+.3f}" if m.get("pt_spearman") is not None else ""
    rp = f" r50={m['root50_purity']:.0%}" if m.get("root50_purity") is not None else ""
    return (
        f"  {method:30s}: {m.get('fwd_mean', 0):4.1f}/{m.get('n_trans', 0)}({m.get('bwd_mean', 0):.1f}b) "
        f"cbdir={m.get('cbdir_mean', 0):+.3f} net={m.get('net_mean', 0):+.3f} "
        f"icv={m.get('icvcoh', 0):.3f}{pt}{sp_r}{rp}{ag} ({m.get('runtime_s', 0):.1f}s)"
    )


def main():
    import argparse

    argparse.ArgumentParser(
        description=(
            "Aggregate Stage-1 velocity .npz outputs across all benchmark datasets "
            "into $PATHVELO_BENCH_ROOT/results/baselines/stage1_all_summary.json."
        )
    ).parse_args()

    summary: dict = {}
    for name in DATASETS:
        d = OUT_DIR / name
        if not d.exists():
            continue
        ds = load_raw_stage1(name)
        kind = ds["kind"]
        print(f"\n==================== {name} ({ds['adata'].n_obs} cells, {len(ds['transitions'])} trans) ====================", flush=True)

        by_method: dict[str, list[tuple[int, Path]]] = defaultdict(list)
        errors: dict[str, dict] = {}
        for p in sorted(d.glob("*_seed*.npz")):
            stem = p.stem
            method, s_str = stem.rsplit("_seed", 1)
            by_method[method].append((int(s_str), p))
        for ep in sorted(d.glob("*_seed*.error.json")):
            stem = ep.name.replace(".error.json", "")
            method, _ = stem.rsplit("_seed", 1)
            if method not in by_method:
                errors[method] = json.loads(ep.read_text())

        ordered = [m for m in METHOD_ORDER if m in by_method or m in errors] + [
            m for m in sorted(set(by_method) | set(errors)) if m not in METHOD_ORDER
        ]
        ds_res = {}
        for method in ordered:
            if method not in by_method:
                ds_res[method] = errors[method]
                print(_fmt_row(method, ds_res[method], kind), flush=True)
                continue
            mlist, runs = [], []
            for seed, npz in sorted(by_method[method]):
                jp = d / f"{method}_seed{seed}.json"
                z = np.load(npz, allow_pickle=True)
                vel = z["velocity"]
                vnames = list(z["var_names"])
                runs.append((vel, vnames))
                if jp.exists():
                    m = json.loads(jp.read_text())
                else:
                    space = "program_pinv" if method == "lineagevi_pinv" else ("program_jvp" if method == "lineagevi_jvp" else "gene")
                    m = evaluate_velocity(
                        ds,
                        z["state"],
                        vel,
                        space_label=space,
                        runtime_s=float(z["runtime_s"]),
                        peak_mem_mb=float(z["peak_mem_mb"]),
                    )
                    jp.write_text(json.dumps(m, indent=2))
                mlist.append(m)
            ds_res[method] = aggregate_method(mlist, runs)
            print(_fmt_row(method, ds_res[method], kind), flush=True)
        summary[name] = ds_res

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "stage1_all_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nSaved stage1_all_summary.json", flush=True)


if __name__ == "__main__":
    main()
