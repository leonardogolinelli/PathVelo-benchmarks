"""Kang 2018 IFN-beta PBMC biological interpretability, held-out ISG recovery, and mask_shuffled control.

Evaluates two built-in offline gene-set panels across 3 seeds on Kang et al. (2018) PBMCs
(control vs. IFN-beta stimulated, 13,576 cells, 8 cell types):
  Part 1 — Reactome (465 programs):
    - Full Reactome (`mode="expression"`): verifies that `Interferon Signaling` /
      `Interferon Alpha Beta Signaling` rank at the top of differential pathway activity
      (`pv.tl.differential`) globally and across cell types (`CD14+ Monocytes`, `CD4+ T`, `B`, `NK`).
    - `mask_shuffled` negative control (`pv.pp.shuffle_gene_programs`): verifies that true
      pathway specificity and ISG gene enrichment collapse under size/overlap-matched permutation.
  Part 2 — MSigDB Hallmark (47 non-hierarchical programs):
    - Full Hallmark (`mode="expression"`): `Interferon Alpha Response` ranks #1.
    - Held-out IFN (`Interferon Alpha Response` + `Interferon Gamma Response` removed from the
      mask while keeping the exact same HVGs) + `fit_residual_programs("auto")`: verifies
      de novo orthogonal recovery of the held-out ISG module (gene AUROC, top-50 ORA p-value,
      latent correlation with full-Hallmark IFN activity, Cohen's d, and `max |W_ann^T W_res|`).
    - `mask_shuffled` negative control on Hallmark.

Usage:
    python benchmarks/expression_integration/benchmark_kang_ifn.py --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
import anndata as ad
import numpy as np
import pathvelo as pv
import torch
from scipy.stats import hypergeom
from sklearn.metrics import roc_auc_score

from benchmarks.common.paths import DATA_DIR, RESULTS_DIR

warnings.filterwarnings("ignore")

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DEFAULT_KANG = DATA_DIR / "expression" / "kang_tutorial.h5ad"
DEFAULT_OUT = RESULTS_DIR / "expression_integration" / "kang_ifn_interpretability.json"

CELL_TYPES_REPORT = [
    "CD14+ Monocytes",
    "CD16+ Monocytes",
    "DC",
    "CD4+ T cells",
    "CD8+ T cells",
    "B",
    "NK cells",
]


def _cohen_d(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    sp = np.sqrt(0.5 * (a.var() + b.var()) + 1e-12)
    return float((a.mean() - b.mean()) / sp)


def _abs_corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(abs(np.corrcoef(a, b)[0, 1]))


def _gene_recovery(
    var_names: list[str], weights: np.ndarray, target_upper: set[str]
) -> dict:
    scores = np.abs(np.asarray(weights, dtype=np.float64))
    y = np.array([1 if g.upper() in target_upper else 0 for g in var_names], dtype=int)
    m_bg, k_tgt = len(y), int(y.sum())
    if k_tgt == 0 or k_tgt == m_bg:
        return {
            "n_bg": m_bg,
            "n_target": k_tgt,
            "auroc": None,
            "top50_hits": 0,
            "ora_pval": 1.0,
        }
    auroc = float(roc_auc_score(y, scores))
    n_top = min(50, m_bg)
    top_idx = np.argsort(-scores)[:n_top]
    hits = int(y[top_idx].sum())
    pval = float(hypergeom.sf(hits - 1, m_bg, k_tgt, n_top)) if hits > 0 else 1.0
    return {
        "n_bg": m_bg,
        "n_target": k_tgt,
        "auroc": round(auroc, 4),
        "top50_hits": hits,
        "ora_pval": pval,
        "top10_genes": [var_names[i] for i in top_idx[:10]],
    }


def _agg(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": round(float(arr.mean()), 4), "sd": round(float(arr.std(ddof=0)), 4)}


def _eval_panel_full_and_shuffled(
    ad_full: ad.AnnData,
    primary_term: str,
    target_genes: set[str],
    seeds: list[int],
    epochs_vae: int,
    *,
    heldout_terms: list[str] | None = None,
) -> dict:
    var_names = [str(g) for g in ad_full.var_names]
    prog_names = [str(t) for t in ad_full.uns["terms"]]
    mask_full = np.asarray(ad_full.varm["mask"], dtype=np.float32)
    prim_idx = prog_names.index(primary_term)

    cond = ad_full.obs["condition"].astype(str).to_numpy()
    ct = ad_full.obs["cell_type"].astype(str).to_numpy()
    is_stim = cond == "stimulated"
    is_ctrl = cond == "control"

    ad_ho_base = None
    if heldout_terms:
        keep_cols = [i for i, t in enumerate(prog_names) if t not in set(heldout_terms)]
        ad_ho_base = ad_full.copy()
        ad_ho_base.varm["mask"] = mask_full[:, keep_cols].copy()
        ad_ho_base.uns["terms"] = [prog_names[i] for i in keep_cols]

    per_seed = []
    for seed in seeds:
        # 1. Full panel
        t0 = time.perf_counter()
        ad_s = ad_full.copy()
        m_full = pv.PathVelo(ad_s, mode="expression", seed=seed, device=DEV)
        m_full.fit(epochs_vae=epochs_vae, seed=seed)
        rt_full = time.perf_counter() - t0
        m_full.annotate()
        z_full = ad_s.obsm["X_pathvelo"]
        diag_full = m_full.diagnostics()

        diff_df = pv.tl.differential(ad_s, groupby="condition", key="X_pathvelo")
        diff_stim = diff_df[diff_df["group"] == "stimulated"].set_index("feature")
        cohens_all = np.array(
            [
                _cohen_d(z_full[is_stim, p], z_full[is_ctrl, p])
                for p in range(z_full.shape[1])
            ]
        )
        order_d = np.argsort(-np.abs(cohens_all))
        prim_rank = int(np.flatnonzero(order_d == prim_idx)[0]) + 1
        top5 = [
            {
                "program": prog_names[p],
                "cohen_d": round(float(cohens_all[p]), 3),
                "padj": float(diff_stim.loc[prog_names[p], "padj"]),
            }
            for p in order_d[:5]
        ]

        d_by_ct = {}
        for cell_t in CELL_TYPES_REPORT:
            sel = ct == cell_t
            if int((sel & is_stim).sum()) >= 5 and int((sel & is_ctrl).sum()) >= 5:
                d_by_ct[cell_t] = round(
                    _cohen_d(
                        z_full[sel & is_stim, prim_idx], z_full[sel & is_ctrl, prim_idx]
                    ),
                    3,
                )
        w_prim = m_full.module.decoder.weight[:, prim_idx].detach().cpu().numpy()
        top_genes = [
            var_names[i] for i in np.argsort(-np.abs(w_prim))[:10] if abs(w_prim[i]) > 0
        ]
        z_star = z_full[:, prim_idx]

        # 2. Optional held-out residual discovery
        ho_rec = None
        if ad_ho_base is not None:
            t0 = time.perf_counter()
            ad_ho = ad_ho_base.copy()
            m_ho = pv.PathVelo(ad_ho, mode="expression", seed=seed, device=DEV)
            m_ho.fit(epochs_vae=epochs_vae, seed=seed)
            res_ho = m_ho.fit_residual_programs("auto", max_residual=12, seed=seed)
            rt_ho = time.perf_counter() - t0
            n_res = int(res_ho["n_residual"])
            w_res = np.asarray(res_ho["loadings"], dtype=np.float32)
            z_res = np.asarray(res_ho["latent"], dtype=np.float32)

            best_k = None
            best_d = -1.0
            best_rec = None
            best_corr = 0.0
            best_mono_d = 0.0
            # Select the perturbation-responsive residual strictly unsupervisedly w.r.t.
            # gene labels (max |Cohen's d(stim, ctrl)|; no gene-set AUROC peeking).
            for k in range(n_res):
                d_val = abs(_cohen_d(z_res[is_stim, k], z_res[is_ctrl, k]))
                if d_val > best_d:
                    best_d = d_val
                    best_k = k
                    best_rec = _gene_recovery(var_names, w_res[:, k], target_genes)
                    best_corr = _abs_corr(z_res[:, k], z_star)
                    mono = ct == "CD14+ Monocytes"
                    best_mono_d = abs(
                        _cohen_d(z_res[mono & is_stim, k], z_res[mono & is_ctrl, k])
                    )
            if best_k is None:
                best_d = 0.0

            ho_rec = {
                "runtime_s": round(rt_ho, 2),
                "n_residual_auto": n_res,
                "r2_before": round(float(res_ho["r2_before"]), 4),
                "r2_after": round(float(res_ho["r2_after"]), 4),
                "max_orth_err": float(res_ho["max_orth_err"]),
                "best_residual_idx": best_k,
                "best_abs_corr_with_full_ifn": round(best_corr, 4),
                "best_abs_cohen_d_all": round(best_d, 3),
                "best_abs_cohen_d_cd14_mono": round(best_mono_d, 3),
                "gene_recovery": best_rec,
            }

        # 3. Shuffled-mask control
        t0 = time.perf_counter()
        ad_sh = ad_full.copy()
        pv.pp.shuffle_gene_programs(
            ad_sh, seed=seed, mask_key="mask", key_added="mask_shuffled"
        )
        m_sh = pv.PathVelo(
            ad_sh, mode="expression", mask_key="mask_shuffled", seed=seed, device=DEV
        )
        m_sh.fit(epochs_vae=epochs_vae, seed=seed)
        rt_sh = time.perf_counter() - t0
        z_sh = m_sh.get_outputs()["latent"]
        cohens_sh = np.array(
            [_cohen_d(z_sh[is_stim, p], z_sh[is_ctrl, p]) for p in range(z_sh.shape[1])]
        )
        order_sh = np.argsort(-np.abs(cohens_sh))
        sh_rank = int(np.flatnonzero(order_sh == prim_idx)[0]) + 1
        w_sh_top = m_sh.module.decoder.weight[:, order_sh[0]].detach().cpu().numpy()
        sh_top_rec = _gene_recovery(var_names, w_sh_top, target_genes)

        srec = {
            "seed": seed,
            "full": {
                "runtime_s": round(rt_full, 2),
                "programs_in_use": int(diag_full["programs_in_use"]),
                "primary_term": primary_term,
                "primary_cohen_d": round(float(cohens_all[prim_idx]), 3),
                "primary_rank_by_abs_d": prim_rank,
                "cohen_d_by_celltype": d_by_ct,
                "top5_by_abs_d": top5,
                "top10_decoder_genes": top_genes,
            },
            "heldout_residual": ho_rec,
            "mask_shuffled": {
                "runtime_s": round(rt_sh, 2),
                "primary_slot_cohen_d": round(float(cohens_sh[prim_idx]), 3),
                "primary_slot_rank_by_abs_d": sh_rank,
                "max_slot_abs_cohen_d": round(float(np.max(np.abs(cohens_sh))), 3),
                "top_slot_gene_recovery": sh_top_rec,
            },
        }
        per_seed.append(srec)
        ho_str = ""
        if ho_rec is not None and ho_rec["gene_recovery"] is not None:
            gr = ho_rec["gene_recovery"]
            ho_str = (
                f" | HeldOut(n={ho_rec['n_residual_auto']}): corr={ho_rec['best_abs_corr_with_full_ifn']:.3f} "
                f"d={ho_rec['best_abs_cohen_d_all']:.3f} mono_d={ho_rec['best_abs_cohen_d_cd14_mono']:.3f} "
                f"AUROC={gr['auroc']:.3f} hits={gr['top50_hits']}/{gr['n_target']} "
                f"ORA_p={gr['ora_pval']:.1e} orth={ho_rec['max_orth_err']:.1e}"
            )
        print(
            f"  [s={seed}] Full: {primary_term} d={srec['full']['primary_cohen_d']:.3f} "
            f"(rank #{prim_rank}, CD14_Mono={d_by_ct.get('CD14+ Monocytes')})"
            f"{ho_str} | Shuff: slot_d={srec['mask_shuffled']['primary_slot_cohen_d']:.3f} "
            f"(rank #{sh_rank}), top_AUROC={sh_top_rec['auroc']:.3f}",
            flush=True,
        )

    summary: dict[str, object] = {
        "n_seeds": len(seeds),
        "primary_term": primary_term,
        "full_primary_cohen_d": _agg([s["full"]["primary_cohen_d"] for s in per_seed]),
        "full_cd14_mono_d": _agg(
            [s["full"]["cohen_d_by_celltype"]["CD14+ Monocytes"] for s in per_seed]
        ),
        "full_rank_list": [s["full"]["primary_rank_by_abs_d"] for s in per_seed],
        "shuffled_slot_abs_d": _agg(
            [abs(s["mask_shuffled"]["primary_slot_cohen_d"]) for s in per_seed]
        ),
        "shuffled_top_slot_auroc": _agg(
            [s["mask_shuffled"]["top_slot_gene_recovery"]["auroc"] for s in per_seed]
        ),
    }
    if heldout_terms:
        summary["heldout_terms"] = heldout_terms
        summary["heldout_n_residual_list"] = [
            s["heldout_residual"]["n_residual_auto"] for s in per_seed
        ]
        summary["heldout_corr_with_full_ifn"] = _agg(
            [s["heldout_residual"]["best_abs_corr_with_full_ifn"] for s in per_seed]
        )
        summary["heldout_cohen_d_all"] = _agg(
            [s["heldout_residual"]["best_abs_cohen_d_all"] for s in per_seed]
        )
        summary["heldout_cohen_d_cd14_mono"] = _agg(
            [s["heldout_residual"]["best_abs_cohen_d_cd14_mono"] for s in per_seed]
        )
        summary["heldout_auroc"] = _agg(
            [
                s["heldout_residual"]["gene_recovery"]["auroc"]
                for s in per_seed
                if s["heldout_residual"]["gene_recovery"] is not None
            ]
        )
        summary["heldout_max_orth_err"] = float(
            max(s["heldout_residual"]["max_orth_err"] for s in per_seed)
        )
    return {
        "n_genes": int(ad_full.n_vars),
        "n_programs": len(prog_names),
        "summary": summary,
        "per_seed": per_seed,
    }


def run_benchmark(
    kang_path: Path, seeds: list[int], out_path: Path, epochs_vae: int = 400
) -> dict:
    raw = ad.read_h5ad(kang_path)
    print(f"Loaded Kang PBMC: {raw.shape}, device={DEV}", flush=True)

    # Part 1: Offline Reactome (465 programs) — Full + mask_shuffled
    print("\n=== Part 1: Reactome (Full vs mask_shuffled) ===", flush=True)
    ad_react = raw.copy()
    pv.pp.preprocess(ad_react, "reactome", mode="expression", n_top_genes=2000)
    r_terms = [str(t) for t in ad_react.uns["terms"]]
    r_prim = (
        "Interferon Signaling"
        if "Interferon Signaling" in r_terms
        else "Interferon Alpha Beta Signaling"
    )
    r_mask = np.asarray(ad_react.varm["mask"], dtype=np.float32)
    r_genes = {
        str(ad_react.var_names[i]).upper()
        for i in np.flatnonzero(r_mask[:, r_terms.index(r_prim)] > 0)
    }
    reactome_res = _eval_panel_full_and_shuffled(
        ad_react, r_prim, r_genes, seeds, epochs_vae, heldout_terms=None
    )

    # Part 2: Offline MSigDB Hallmark (47 non-hierarchical programs) — Full + Held-Out IFN + mask_shuffled
    print(
        "\n=== Part 2: MSigDB Hallmark (Full vs Held-Out IFN Residual vs mask_shuffled) ===",
        flush=True,
    )
    ad_hall = raw.copy()
    pv.pp.preprocess(ad_hall, "hallmark", mode="expression", n_top_genes=2000)
    h_terms = [str(t) for t in ad_hall.uns["terms"]]
    h_prim = "Interferon Alpha Response"
    h_drop = [t for t in h_terms if "interferon" in t.lower()]
    h_mask = np.asarray(ad_hall.varm["mask"], dtype=np.float32)
    h_genes = {
        str(ad_hall.var_names[i]).upper()
        for i in np.flatnonzero(h_mask[:, h_terms.index(h_prim)] > 0)
    }
    hallmark_res = _eval_panel_full_and_shuffled(
        ad_hall, h_prim, h_genes, seeds, epochs_vae, heldout_terms=h_drop
    )

    payload = {
        "dataset": "Kang2018_IFNb_PBMC",
        "pathvelo_version": pv.__version__,
        "n_cells": int(raw.n_obs),
        "reactome": reactome_res,
        "hallmark": hallmark_res,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved Kang IFN-beta interpretability benchmark to {out_path}", flush=True)
    print("\n--- Reactome summary ---")
    print(json.dumps(reactome_res["summary"], indent=2))
    print("\n--- Hallmark summary ---")
    print(json.dumps(hallmark_res["summary"], indent=2), flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Kang 2018 IFN-beta PathVelo interpretability benchmark."
    )
    parser.add_argument("--kang-path", type=Path, default=DEFAULT_KANG)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs-vae", type=int, default=400)
    args = parser.parse_args()
    run_benchmark(args.kang_path, args.seeds, args.out, epochs_vae=args.epochs_vae)


if __name__ == "__main__":
    main()
