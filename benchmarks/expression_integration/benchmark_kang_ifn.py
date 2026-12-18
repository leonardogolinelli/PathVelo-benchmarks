"""Kang 2018 IFN-beta PBMC biological interpretability, held-out ISG recovery, and mask_shuffled control.

Evaluates three complementary conditions across 3 seeds on Kang et al. (2018) PBMCs
(control vs. IFN-beta stimulated, 13,576 cells, 8 cell types):
  1. Full Reactome (`mode="expression"`): differential pathway ranking (`pv.tl.differential`),
     Interferon Alpha/Beta Signaling Cohen's d globally and per cell type, and top ISG loadings.
  2. IFN-held-out Reactome + `fit_residual_programs("auto")`: drops all Reactome Interferon
     programs from the mask while keeping the exact same 2,000 HVGs, verifying de novo
     orthogonal recovery of the held-out ISG module (AUROC, top-50 ORA p-value, latent
     correlation with full-Reactome IFN activity, Cohen's d, and `max |W_ann^T W_res|`).
  3. `mask_shuffled` negative control (`pv.pp.shuffle_gene_programs`): size- and
     overlap-matched gene permutation verifying that pathway specificity and biological
     IFN enrichment collapse when true gene-set membership is randomized.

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


def _find_ifn_terms(program_names: list[str]) -> list[str]:
    return [t for t in program_names if "interferon" in t.lower()]


def run_benchmark(
    kang_path: Path, seeds: list[int], out_path: Path, epochs_vae: int = 400
) -> dict:
    raw = ad.read_h5ad(kang_path)
    print(f"Loaded Kang PBMC: {raw.shape}, device={DEV}", flush=True)

    # Preprocess once with built-in offline Reactome (deterministic).
    ad_full = raw.copy()
    pv.pp.preprocess(ad_full, "reactome", mode="expression", n_top_genes=2000)
    var_names = [str(g) for g in ad_full.var_names]
    prog_names = [str(t) for t in ad_full.uns["terms"]]
    ifn_terms = _find_ifn_terms(prog_names)
    primary_ifn = next(
        (t for t in ifn_terms if "alpha beta" in t.lower()),
        ifn_terms[0],
    )
    ifn_idx = prog_names.index(primary_ifn)
    mask_full = np.asarray(ad_full.varm["mask"], dtype=np.float32)
    ifn_col_indices = [prog_names.index(t) for t in ifn_terms]
    primary_genes = {
        var_names[i].upper() for i in np.flatnonzero(mask_full[:, ifn_idx] > 0)
    }
    all_ifn_genes = {
        var_names[i].upper()
        for i in np.flatnonzero(mask_full[:, ifn_col_indices].sum(axis=1) > 0)
    }
    print(
        f"Preprocessed: {ad_full.shape}, {len(prog_names)} Reactome programs, "
        f"{len(ifn_terms)} IFN terms ({primary_ifn!r}: {len(primary_genes)} genes, "
        f"union: {len(all_ifn_genes)} genes)",
        flush=True,
    )

    cond = ad_full.obs["condition"].astype(str).to_numpy()
    ct = ad_full.obs["cell_type"].astype(str).to_numpy()
    is_stim = cond == "stimulated"
    is_ctrl = cond == "control"

    # Held-out AnnData: identical 2,000 HVGs with all Interferon programs removed from mask.
    keep_cols = [i for i, t in enumerate(prog_names) if t not in set(ifn_terms)]
    ad_heldout_base = ad_full.copy()
    ad_heldout_base.varm["mask"] = mask_full[:, keep_cols].copy()
    ad_heldout_base.uns["terms"] = [prog_names[i] for i in keep_cols]

    per_seed = []
    for seed in seeds:
        print(f"\n--- Seed {seed} ---", flush=True)
        # 1. Full Reactome
        t0 = time.perf_counter()
        ad_s = ad_full.copy()
        m_full = pv.PathVelo(ad_s, mode="expression", seed=seed, device=DEV)
        m_full.fit(epochs_vae=epochs_vae, seed=seed)
        rt_full = time.perf_counter() - t0
        m_full.annotate()
        z_full = ad_s.obsm["X_pathvelo"]
        diag_full = m_full.diagnostics()

        diff_all = pv.tl.differential(ad_s, groupby="condition", key="X_pathvelo")
        diff_stim = diff_all[diff_all["group"] == "stimulated"].copy()
        diff_stim["abs_diff"] = diff_stim["difference"].abs()
        diff_stim = diff_stim.sort_values(
            ["padj", "abs_diff"], ascending=[True, False]
        ).reset_index(drop=True)
        # Rank by |difference| among significant programs (padj < 0.05) and by Cohen's d.
        cohens_all = np.array(
            [
                _cohen_d(z_full[is_stim, p], z_full[is_ctrl, p])
                for p in range(z_full.shape[1])
            ]
        )
        order_d = np.argsort(-np.abs(cohens_all))
        ifn_rank_d = int(np.flatnonzero(order_d == ifn_idx)[0]) + 1
        top5_by_d = [
            {"program": prog_names[p], "cohen_d": round(float(cohens_all[p]), 3)}
            for p in order_d[:5]
        ]

        d_by_ct = {}
        for cell_t in [
            "CD14+ Monocytes",
            "CD16+ Monocytes",
            "DC",
            "CD4+ T cells",
            "CD8+ T cells",
            "B",
            "NK cells",
        ]:
            sel = ct == cell_t
            if int((sel & is_stim).sum()) >= 5 and int((sel & is_ctrl).sum()) >= 5:
                d_by_ct[cell_t] = round(
                    _cohen_d(
                        z_full[sel & is_stim, ifn_idx], z_full[sel & is_ctrl, ifn_idx]
                    ),
                    3,
                )

        w_ifn = m_full.module.decoder.weight[:, ifn_idx].detach().cpu().numpy()
        top_ifn_genes = [
            var_names[i] for i in np.argsort(-np.abs(w_ifn))[:10] if abs(w_ifn[i]) > 0
        ]
        z_ifn_star = z_full[:, ifn_idx]

        # 2. Held-out IFN Reactome + fit_residual_programs("auto")
        t0 = time.perf_counter()
        ad_ho = ad_heldout_base.copy()
        m_ho = pv.PathVelo(ad_ho, mode="expression", seed=seed, device=DEV)
        m_ho.fit(epochs_vae=epochs_vae, seed=seed)
        res_ho = m_ho.fit_residual_programs("auto", max_residual=12, seed=seed)
        rt_ho = time.perf_counter() - t0
        n_res = int(res_ho["n_residual"])
        w_res = np.asarray(res_ho["loadings"], dtype=np.float32)
        z_res = np.asarray(res_ho["latent"], dtype=np.float32)

        best_k = None
        best_score = -1.0
        best_rec_prim = None
        best_rec_all = None
        best_corr = 0.0
        best_d = 0.0
        best_mono_d = 0.0
        for k in range(n_res):
            rec_p = _gene_recovery(var_names, w_res[:, k], primary_genes)
            rec_a = _gene_recovery(var_names, w_res[:, k], all_ifn_genes)
            c_val = _abs_corr(z_res[:, k], z_ifn_star)
            d_val = abs(_cohen_d(z_res[is_stim, k], z_res[is_ctrl, k]))
            score = (rec_p["auroc"] or 0.0) + c_val
            if score > best_score:
                best_score = score
                best_k = k
                best_rec_prim = rec_p
                best_rec_all = rec_a
                best_corr = c_val
                best_d = d_val
                mono = ct == "CD14+ Monocytes"
                best_mono_d = abs(
                    _cohen_d(z_res[mono & is_stim, k], z_res[mono & is_ctrl, k])
                )

        # 3. Shuffled-mask negative control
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
        diag_sh = m_sh.diagnostics()
        cohens_sh = np.array(
            [_cohen_d(z_sh[is_stim, p], z_sh[is_ctrl, p]) for p in range(z_sh.shape[1])]
        )
        order_sh = np.argsort(-np.abs(cohens_sh))
        sh_ifn_rank = int(np.flatnonzero(order_sh == ifn_idx)[0]) + 1
        sh_ifn_d = float(cohens_sh[ifn_idx])
        sh_max_abs_d = float(np.max(np.abs(cohens_sh)))
        w_sh_best = m_sh.module.decoder.weight[:, order_sh[0]].detach().cpu().numpy()
        sh_best_rec = _gene_recovery(var_names, w_sh_best, all_ifn_genes)

        seed_rec = {
            "seed": seed,
            "full_reactome": {
                "runtime_s": round(rt_full, 2),
                "median_gene_r2": round(float(diag_full["median_gene_r2"]), 4),
                "programs_in_use": int(diag_full["programs_in_use"]),
                "primary_ifn_term": primary_ifn,
                "primary_ifn_cohen_d": round(float(cohens_all[ifn_idx]), 3),
                "primary_ifn_rank_by_abs_d": ifn_rank_d,
                "primary_ifn_cohen_d_by_celltype": d_by_ct,
                "top5_programs_by_abs_d": top5_by_d,
                "top10_ifn_decoder_genes": top_ifn_genes,
            },
            "heldout_ifn_residual": {
                "runtime_s": round(rt_ho, 2),
                "n_dropped_ifn_terms": len(ifn_terms),
                "n_residual_auto": n_res,
                "r2_before": round(float(res_ho["r2_before"]), 4),
                "r2_after": round(float(res_ho["r2_after"]), 4),
                "r2_val_before": round(float(res_ho["r2_val_before"]), 4)
                if res_ho.get("r2_val_before") is not None
                else None,
                "r2_val_after": round(float(res_ho["r2_val_after"]), 4)
                if res_ho.get("r2_val_after") is not None
                else None,
                "max_orth_err": float(res_ho["max_orth_err"]),
                "best_residual_idx": best_k,
                "best_abs_corr_with_full_ifn": round(best_corr, 4),
                "best_abs_cohen_d_all": round(best_d, 3),
                "best_abs_cohen_d_cd14_mono": round(best_mono_d, 3),
                "primary_ifn_gene_recovery": best_rec_prim,
                "all_ifn_gene_recovery": best_rec_all,
            },
            "mask_shuffled_control": {
                "runtime_s": round(rt_sh, 2),
                "median_gene_r2": round(float(diag_sh["median_gene_r2"]), 4),
                "programs_in_use": int(diag_sh["programs_in_use"]),
                "ifn_slot_cohen_d": round(sh_ifn_d, 3),
                "ifn_slot_rank_by_abs_d": sh_ifn_rank,
                "max_abs_cohen_d_any_slot": round(sh_max_abs_d, 3),
                "top_slot_ifn_gene_recovery": sh_best_rec,
            },
        }
        per_seed.append(seed_rec)
        print(
            f"  Full:    IFN_d={seed_rec['full_reactome']['primary_ifn_cohen_d']:.3f} "
            f"(rank #{ifn_rank_d}), CD14_Mono={d_by_ct.get('CD14+ Monocytes')}, "
            f"R2={diag_full['median_gene_r2']:.3f}, top5={[x['program'][:28] for x in top5_by_d[:3]]}",
            flush=True,
        )
        print(
            f"  HeldOut: n_res={n_res}, best_k={best_k}, corr={best_corr:.3f}, "
            f"d_all={best_d:.3f}, d_mono={best_mono_d:.3f}, "
            f"AUROC={best_rec_prim['auroc'] if best_rec_prim else None}, "
            f"top50_hits={best_rec_prim['top50_hits'] if best_rec_prim else 0}/{len(primary_genes)}, "
            f"ORA_p={best_rec_prim['ora_pval'] if best_rec_prim else 1.0:.2e}, "
            f"orth={res_ho['max_orth_err']:.1e}",
            flush=True,
        )
        print(
            f"  Shuff:   ifn_slot_d={sh_ifn_d:.3f} (rank #{sh_ifn_rank}), "
            f"max_slot_d={sh_max_abs_d:.3f}, top_slot_AUROC={sh_best_rec['auroc']}, "
            f"R2={diag_sh['median_gene_r2']:.3f}",
            flush=True,
        )

    def _agg(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean": round(float(arr.mean()), 4),
            "sd": round(float(arr.std(ddof=0)), 4),
        }

    summary = {
        "n_seeds": len(seeds),
        "full_ifn_cohen_d": _agg(
            [s["full_reactome"]["primary_ifn_cohen_d"] for s in per_seed]
        ),
        "full_ifn_cd14_mono_d": _agg(
            [
                s["full_reactome"]["primary_ifn_cohen_d_by_celltype"]["CD14+ Monocytes"]
                for s in per_seed
            ]
        ),
        "full_ifn_rank_list": [
            s["full_reactome"]["primary_ifn_rank_by_abs_d"] for s in per_seed
        ],
        "heldout_n_residual_list": [
            s["heldout_ifn_residual"]["n_residual_auto"] for s in per_seed
        ],
        "heldout_corr_with_full_ifn": _agg(
            [s["heldout_ifn_residual"]["best_abs_corr_with_full_ifn"] for s in per_seed]
        ),
        "heldout_cohen_d_all": _agg(
            [s["heldout_ifn_residual"]["best_abs_cohen_d_all"] for s in per_seed]
        ),
        "heldout_cohen_d_cd14_mono": _agg(
            [s["heldout_ifn_residual"]["best_abs_cohen_d_cd14_mono"] for s in per_seed]
        ),
        "heldout_primary_auroc": _agg(
            [
                s["heldout_ifn_residual"]["primary_ifn_gene_recovery"]["auroc"]
                for s in per_seed
            ]
        ),
        "heldout_max_orth_err": float(
            max(s["heldout_ifn_residual"]["max_orth_err"] for s in per_seed)
        ),
        "shuffled_ifn_slot_abs_d": _agg(
            [abs(s["mask_shuffled_control"]["ifn_slot_cohen_d"]) for s in per_seed]
        ),
        "shuffled_max_slot_abs_d": _agg(
            [s["mask_shuffled_control"]["max_abs_cohen_d_any_slot"] for s in per_seed]
        ),
        "shuffled_top_slot_auroc": _agg(
            [
                s["mask_shuffled_control"]["top_slot_ifn_gene_recovery"]["auroc"]
                for s in per_seed
            ]
        ),
    }

    payload = {
        "dataset": "Kang2018_IFNb_PBMC",
        "pathvelo_version": pv.__version__,
        "n_cells": int(ad_full.n_obs),
        "n_genes": int(ad_full.n_vars),
        "n_reactome_programs": len(prog_names),
        "heldout_ifn_terms": ifn_terms,
        "summary": summary,
        "per_seed": per_seed,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved Kang IFN-beta interpretability benchmark to {out_path}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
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
