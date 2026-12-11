"""CPU-only rescore of stored Stage-1 .npz outputs with fixed Hodge R^2_grad (B5),
shuffled-velocity R^2_grad null baselines, per-dataset Hodge AUCs, one-way CBDir,
and dataset-level bootstrap 95% CIs + paired Wilcoxon tests vs. every external peer.

Runs strictly on CPU (CUDA_VISIBLE_DEVICES="") with low thread count.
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

import anndata as ad_mod
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from benchmarks.common import eval_common
import pathvelo as pv

ROOT = _BENCH_ROOT
RES = ROOT / "results/baselines"
OUT = RES / "stage1_rescore_fixed_hodge.json"

ALL13_DIR = [
    "pancreas",
    "erythroid_full",
    "gastrulation_e75",
    "bonemarrow",
    "forebrain",
    "retina",
    "hindbrain_pons",
    "small_intestine",
    "hematopoiesis",
    "dentategyrus",
    "scnt_neurons",
    "fucci_rpe1",
    "rpe_phase",
]
ACYCLIC11 = [d for d in ALL13_DIR if d not in ("fucci_rpe1", "rpe_phase")]

METHODS = [
    "lineagevi_gene",
    "lineagevi_pinv",
    "lineagevi_jvp",
    "scvelo_dynamical",
    "scvelo_stochastic",
    "velovi",
    "unitvelo_unified",
    "cell2fate",
    "celldancer",
    "regvelo",
]


def _hodge_on_ref_pca(
    state: np.ndarray,
    velocity: np.ndarray,
    ref_pca: np.ndarray,
    labels: np.ndarray,
    *,
    is_program: bool,
    compute_shuffled: bool = False,
) -> dict:
    valid = np.isfinite(velocity).all(axis=0) & (np.abs(velocity).sum(axis=0) > 0)
    if valid.sum() < 2:
        return {"n_valid": int(valid.sum()), "r2_grad": None, "r2_grad_shuffled": None, "pt": None}
    Xv = np.asarray(state[:, valid], np.float32)
    Vv = np.asarray(velocity[:, valid], np.float32)

    tmp = ad_mod.AnnData(
        X=Xv,
        obs=pd.DataFrame({"label": labels}),
        layers={"Ms": Xv, "velocity": Vv},
        obsm={"X_pca": ref_pca, "X_pathvelo": Xv, "velocity_gp": Vv},
    )
    if is_program:
        df = pv.tl.pseudotime(
            tmp,
            space="program",
            state_key="X_pathvelo",
            velocity_key="velocity_gp",
            knn_rep="X_pca",
            n_neighbors=30,
        )
    else:
        df = pv.tl.pseudotime(tmp, space="gene", n_neighbors=30)
    r2_real = float(tmp.uns["pathvelo_pseudotime"]["gradient_fraction"])
    pt = df["pathvelo_pseudotime"].to_numpy(float)

    r2_shuf = None
    if compute_shuffled:
        rng = np.random.default_rng(0)
        V_sh = Vv[rng.permutation(len(Vv))]
        tmp_s = ad_mod.AnnData(
            X=Xv,
            obs=pd.DataFrame({"label": labels}),
            layers={"Ms": Xv, "velocity": V_sh},
            obsm={"X_pca": ref_pca, "X_pathvelo": Xv, "velocity_gp": V_sh},
        )
        if is_program:
            pv.tl.pseudotime(
                tmp_s,
                space="program",
                state_key="X_pathvelo",
                velocity_key="velocity_gp",
                knn_rep="X_pca",
                n_neighbors=30,
            )
        else:
            pv.tl.pseudotime(tmp_s, space="gene", n_neighbors=30)
        r2_shuf = float(tmp_s.uns["pathvelo_pseudotime"]["gradient_fraction"])

    return {"n_valid": int(valid.sum()), "r2_grad": round(r2_real, 4), "r2_grad_shuffled": None if r2_shuf is None else round(r2_shuf, 4), "pt": pt}


def main():
    s1 = json.loads((RES / "stage1_all_summary.json").read_text())

    # 1. PBMC 68k fixed R^2_grad + shuffled-velocity null across all peers (on shared ref_pca!)
    print("=== 1. PBMC 68k fixed Hodge R^2_grad + shuffled baseline (shared ref_pca) ===", flush=True)
    ds_pbmc = eval_common.load_raw_stage1("pbmc68k_ctrl")
    pbmc_out = {}
    for m in METHODS:
        if m in ("lineagevi_pinv", "lineagevi_jvp"):
            continue
        p = RES / "pbmc68k_ctrl" / f"{m}_seed0.npz"
        if not p.exists():
            continue
        z = np.load(p, allow_pickle=True)
        res = _hodge_on_ref_pca(
            z["state"], z["velocity"], ds_pbmc["ref_pca"], ds_pbmc["labels"], is_program=False, compute_shuffled=True
        )
        # Also verify exact zero velocity gives 0.0
        res_zero = _hodge_on_ref_pca(
            z["state"], np.zeros_like(z["velocity"]), ds_pbmc["ref_pca"], ds_pbmc["labels"], is_program=False
        )
        pbmc_out[m] = {
            "n_valid_genes": res["n_valid"],
            "r2_grad_old": s1["pbmc68k_ctrl"][m].get("hodge_r2_grad"),
            "r2_grad_fixed": res["r2_grad"],
            "r2_grad_shuffled": res["r2_grad_shuffled"],
            "r2_grad_zero": res_zero["r2_grad"],
            "null_mean_abs_net": s1["pbmc68k_ctrl"][m].get("null_mean_abs_net"),
            "icvcoh": s1["pbmc68k_ctrl"][m].get("icvcoh"),
        }
        print(
            f"  {m:18s} (G={res['n_valid']:3d}): old={pbmc_out[m]['r2_grad_old']:.3f} -> "
            f"fixed={res['r2_grad']:.3f} | shuf={res['r2_grad_shuffled']:.3f} | zero={res_zero['r2_grad']}",
            flush=True,
        )

    # 2. Fixed Hodge PT AUC & R^2_grad across all 11 acyclic datasets (seed 0) for all 10 method rows
    print("\n=== 2. 11-acyclic per-dataset fixed Hodge PT AUC & R^2_grad (seed 0) ===", flush=True)
    from scipy.stats import mannwhitneyu

    per_ds_auc = {m: {} for m in METHODS}
    per_ds_r2g = {m: {} for m in METHODS}
    for dname in ACYCLIC11:
        ds = eval_common.load_raw_stage1(dname)
        labels = ds["labels"]
        ref_pca = ds["ref_pca"]
        trans = ds["transitions"]
        for m in METHODS:
            p = RES / dname / f"{m}_seed0.npz"
            if not p.exists():
                continue
            z = np.load(p, allow_pickle=True)
            is_prog = m in ("lineagevi_pinv", "lineagevi_jvp")
            res = _hodge_on_ref_pca(
                z["state"],
                z["velocity"],
                ref_pca,
                labels,
                is_program=is_prog,
                compute_shuffled=(dname == "pancreas" and m in ("lineagevi_gene", "lineagevi_pinv")),
            )
            pt = res["pt"]
            if pt is not None:
                aucs = []
                for a, b in trans:
                    ta, tb = pt[labels == a], pt[labels == b]
                    if len(ta) and len(tb):
                        aucs.append(float(mannwhitneyu(tb, ta).statistic / (len(ta) * len(tb))))
                per_ds_auc[m][dname] = round(float(np.mean(aucs)), 4) if aucs else None
                per_ds_r2g[m][dname] = res["r2_grad"]
        print(
            f"  {dname:18s}: pv_gene={per_ds_auc['lineagevi_gene'].get(dname)} "
            f"pv_pinv={per_ds_auc['lineagevi_pinv'].get(dname)} "
            f"scv_dyn={per_ds_auc['scvelo_dynamical'].get(dname)} "
            f"velovi={per_ds_auc['velovi'].get(dname)}",
            flush=True,
        )

    mean_auc_fixed = {
        m: round(float(np.mean([v for v in per_ds_auc[m].values() if v is not None])), 4)
        for m in METHODS
        if any(v is not None for v in per_ds_auc[m].values())
    }
    print("  11-acyclic mean fixed Hodge AUC:", mean_auc_fixed, flush=True)

    # 3. Dataset-level stats across all 13 directional/cyclic datasets (bootstrap 95% CIs, paired Wilcoxon, one-way CBDir, win counts)
    print("\n=== 3. 13-dataset statistics (net, one-way CBDir, bootstrap 95% CIs, paired Wilcoxon) ===", flush=True)
    rng = np.random.default_rng(42)
    stats_13 = {}
    for m in METHODS:
        nets = np.array([s1[d][m]["net_mean"] for d in ALL13_DIR], dtype=float)
        cbdirs = np.array([s1[d][m]["cbdir_mean"] for d in ALL13_DIR], dtype=float)
        boots = [float(np.mean(nets[rng.integers(0, len(nets), size=len(nets))])) for _ in range(5000)]
        stats_13[m] = {
            "net_mean": round(float(nets.mean()), 4),
            "net_ci95": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
            "n_pos_net": int((nets > 0).sum()),
            "cbdir_mean": round(float(cbdirs.mean()), 4),
            "n_pos_cbdir": int((cbdirs > 0).sum()),
        }

    # Paired Wilcoxon tests: PathVelo (gene, pinv, jvp) vs each external peer across 13 datasets
    peers = [m for m in METHODS if not m.startswith("lineagevi_")]
    wilcox = {}
    for pv_m in ("lineagevi_gene", "lineagevi_pinv", "lineagevi_jvp"):
        x = np.array([s1[d][pv_m]["net_mean"] for d in ALL13_DIR], dtype=float)
        wilcox[pv_m] = {}
        wins = 0
        for d in ALL13_DIR:
            best_peer = max(s1[d][p]["net_mean"] for p in peers)
            if s1[d][pv_m]["net_mean"] > best_peer:
                wins += 1
        # Include 89k atlas win check
        atl = s1["gastrulation_atlas"]
        best_atl_peer = max(atl[p]["net_mean"] for p in ("velovi", "scvelo_stochastic") if p in atl and "net_mean" in atl[p])
        wins_14 = wins + (1 if atl[pv_m]["net_mean"] > best_atl_peer else 0)
        stats_13[pv_m]["wins_vs_best_peer_13"] = wins
        stats_13[pv_m]["wins_vs_best_peer_14"] = wins_14
        for p in peers:
            y = np.array([s1[d][p]["net_mean"] for d in ALL13_DIR], dtype=float)
            pval = float(wilcoxon(x - y, alternative="greater").pvalue)
            wilcox[pv_m][p] = round(pval, 5)
        print(f"  {pv_m:16s}: net={stats_13[pv_m]['net_mean']:+.3f} CI={stats_13[pv_m]['net_ci95']} | one-way={stats_13[pv_m]['cbdir_mean']:+.3f} | wins={wins}/13 ({wins_14}/14) | p_vs_peers={wilcox[pv_m]}", flush=True)

    payload = {
        "pbmc_fixed_hodge": pbmc_out,
        "acyclic11_per_dataset_auc": per_ds_auc,
        "acyclic11_per_dataset_r2_grad": per_ds_r2g,
        "acyclic11_mean_auc_fixed": mean_auc_fixed,
        "stats_13": stats_13,
        "paired_wilcoxon_one_sided_p": wilcox,
    }
    OUT.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {OUT}", flush=True)


if __name__ == "__main__":
    main()
