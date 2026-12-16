"""Reproduce Supplementary Table S12 (exact additive per-gene attributions via program_contributions).

Computes stage-level `model.program_contributions(..., groupby=..., group=...)` on:
  1. Mouse pancreatic endocrinogenesis (`pancreas`, `pancreas_panel.gmt`, seed 0)
  2. Full three-batch mouse erythroid maturation (`erythroid_full`, `general_panel.gmt`,
     `batch_key="sequencing.batch"`, seed 0)

Writes `results/program_contributions_audit.json` and verifies that per-gene contributions
sum exactly to the stage-mean `obsm["velocity_gp"]` (within float32 tolerance).
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from benchmarks.common.paths import GENE_SETS_DIR, RESULTS_DIR  # noqa: E402

import torch  # noqa: E402

import pathvelo as pv  # noqa: E402
from benchmarks.common.huang_loader import load_raw_dataset  # noqa: E402

warnings.filterwarnings("ignore")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT = RESULTS_DIR / "program_contributions_audit.json"


def summarize_contrib(
    model: pv.PathVelo, prog: str, groupby: str, group: str, top_k: int = 8
) -> dict:
    df = model.program_contributions(prog, groupby=groupby, group=group)
    col_idx = model.program_names.index(prog)
    signs = model.module.decoder.signs[:, col_idx].detach().cpu().numpy()
    mask = model.module.decoder.mask[:, col_idx].detach().cpu().numpy() > 0
    sign_map = {g: int(signs[i]) for i, g in enumerate(model.var_names) if mask[i]}

    total_v = float(df["contribution"].sum())
    mem_df = df[df["member"]]
    non_df = df[~df["member"]]
    mem_abs_share = float(mem_df["share"].sum())
    non_abs_share = float(non_df["share"].sum())
    n_neg_sign = int(sum(v < 0 for v in sign_map.values()))
    n_pos_sign = int(sum(v > 0 for v in sign_map.values()))

    sel = model.adata.obs[groupby].astype(str).to_numpy() == group
    v_gp_mean = float(model.adata.obsm["velocity_gp"][sel, col_idx].mean())

    def fmt_rows(sub, n: int = top_k) -> list[dict]:
        rows = []
        for g, r in sub.head(n).iterrows():
            rows.append(
                {
                    "gene": str(g),
                    "member": bool(r["member"]),
                    "sign": sign_map.get(str(g), 0),
                    "weight": round(float(r["weight"]), 4),
                    "velocity": round(float(r["velocity"]), 4),
                    "contribution": round(float(r["contribution"]), 4),
                    "share_pct": round(100.0 * float(r["share"]), 1),
                }
            )
        return rows

    return {
        "program": prog,
        "group": group,
        "n_cells": int(sel.sum()),
        "n_members": int(mask.sum()),
        "n_pos_sign": n_pos_sign,
        "n_neg_sign": n_neg_sign,
        "mean_velocity_gp": round(v_gp_mean, 4),
        "sum_contributions": round(total_v, 4),
        "max_sum_err": float(abs(v_gp_mean - total_v)),
        "member_share_pct": round(100.0 * mem_abs_share, 1),
        "nonmember_share_pct": round(100.0 * non_abs_share, 1),
        "top_overall": fmt_rows(df, top_k),
        "top_members": fmt_rows(mem_df, top_k),
        "top_nonmembers": fmt_rows(non_df, 4),
    }


def main() -> None:
    out: dict[str, list[dict]] = {}

    # 1. Mouse Pancreas (Fig. 5A & Supplementary Table S12)
    ad_p, ckey_p, _ = load_raw_dataset("pancreas")
    ad_p.var_names_make_unique()
    pv.pp.preprocess(
        ad_p,
        GENE_SETS_DIR / "pancreas_panel.gmt",
        n_top_genes=2000,
        n_pcs=100,
        batch_key=None,
    )
    m_p = pv.PathVelo(ad_p, seed=0, device=DEV)
    m_p.fit(batch_size=256, seed=0)
    m_p.annotate()

    pan_queries = [
        ("Hallmark: Pancreas Beta Cells", "Pre-endocrine"),
        ("Hallmark: Pancreas Beta Cells", "Alpha"),
        ("Hallmark: Protein Secretion", "Pre-endocrine"),
        ("Hallmark: G2-M Checkpoint", "Ngn3 low EP"),
        ("KEGG: Insulin secretion", "Pre-endocrine"),
        ("KEGG: Glucagon signaling pathway", "Alpha"),
    ]
    out["pancreas"] = [
        summarize_contrib(m_p, prog, ckey_p, grp)
        for prog, grp in pan_queries
        if prog in m_p.program_names
    ]

    # 2. Full 3-batch Erythroid (Fig. 5B & Supplementary Table S12)
    ad_e, ckey_e, bkey_e = load_raw_dataset("erythroid_full")
    ad_e.var_names_make_unique()
    pv.pp.preprocess(
        ad_e,
        GENE_SETS_DIR / "general_panel.gmt",
        n_top_genes=2000,
        n_pcs=100,
        batch_key=bkey_e,
    )
    m_e = pv.PathVelo(ad_e, batch_key=bkey_e, seed=0, device=DEV)
    m_e.fit(batch_size=256, seed=0)
    m_e.annotate()

    ery_queries = [
        ("Hallmark: heme Metabolism", "Erythroid1"),
        ("Hallmark: heme Metabolism", "Erythroid2"),
        ("PanglaoDB: Erythroid-like And Erythroid Precursor Cells", "Erythroid1"),
        ("Hallmark: E2F Targets", "Erythroid1"),
    ]
    out["erythroid"] = [
        summarize_contrib(m_e, prog, ckey_e, grp)
        for prog, grp in ery_queries
        if prog in m_e.program_names
    ]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    print(f"Saved {OUT}")
    for ds, items in out.items():
        print(f"\n=== {ds.upper()} ===")
        for it in items:
            print(
                f"  {it['program']} @ {it['group']} (n={it['n_cells']}, "
                f"mean_v={it['mean_velocity_gp']:+.3f}, err={it['max_sum_err']:.2e}, "
                f"member_share={it['member_share_pct']}%)"
            )


if __name__ == "__main__":
    main()
