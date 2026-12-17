"""Unified 5-seed (seeds 0, 1, 2, 3, 4) post-B5 GRN-free pathway perturbation audit
for BOTH Mouse Pancreas (targeted + all 68 single-GP downward clamps) and Human CD34+ Bone Marrow.

Every perturbation, single-GP negative control, and 68-GP empirical null comes from the
exact same post-B5 models across 5 independent seeds, reporting per-seed values alongside
5-seed mean +/- s.d. and per-seed 1-based ranks.

Outputs:
  - results/phase2_pancreas_all68_clamps.json   (5-seed Pancreas all-68 null + ranks)
  - results/perturb_biology_showcase.json       (5-seed unified Pancreas + Bone Marrow + fresh single-GP controls)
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
from pathlib import Path

import numpy as np
import torch

from benchmarks.perturbation.pancreas_fate_redirection import _absorption_fate_probs, _build_markov_kernel
from benchmarks.common.eval_common import load_raw_stage1
import pathvelo as pv

ROOT = _BENCH_ROOT
OUT_ALL68 = ROOT / "results/phase2_pancreas_all68_clamps.json"
OUT_SHOWCASE = ROOT / "results/perturb_biology_showcase.json"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = (0, 1, 2, 3, 4)


def _mean_sd(vals: list[float], nd: int = 4) -> dict[str, float]:
    arr = np.asarray(vals, dtype=float)
    return {"mean": round(float(arr.mean()), nd), "sd": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, nd)}


def run_pancreas_3seed() -> tuple[dict, dict, list[dict]]:
    t0 = time.time()
    ds = load_raw_stage1("pancreas")
    ad = ds["adata"].copy()
    pv.pp.preprocess(ad, ds["gmt"], batch_key=ds["batch_key"], n_unannotated=0)
    labels = ds["labels"]
    knn = np.asarray(ad.obsm["knn_indices"], dtype=np.int64)
    term_clusters = ["Alpha", "Beta", "Delta", "Epsilon"]
    prog_clusters = ["Ngn3 high EP", "Pre-endocrine"]
    prog_mask = np.isin(labels, prog_clusters)

    perturb_specs = [
        {"label": "KO: Beta Cells", "substrings": ["Beta Cells"], "mode": "clamp_low"},
        {"label": "KO: Insulin Secretion", "substrings": ["Insulin secretion"], "mode": "clamp_low"},
        {"label": "KO: Alpha Cells", "substrings": ["Alpha Cells"], "mode": "clamp_low"},
        {"label": "KO: Delta Cells", "substrings": ["Delta Cells"], "mode": "clamp_low"},
        {"label": "OE: G2-M + E2F (Proliferation)", "substrings": ["G2-M Checkpoint", "E2F Targets"], "mode": "clamp_high"},
        {"label": "KO: Ductal Cells", "substrings": ["Ductal Cells"], "mode": "clamp_low"},
        {"label": "NegCtrl: Myogenesis / Bile Acid", "substrings": ["Myogenesis", "Bile Acid", "Coagulation", "Spermatogenesis"], "mode": "clamp_low"},
    ]

    per_seed_base = []
    per_seed_specs: dict[str, list[dict]] = {s["label"]: [] for s in perturb_specs}
    per_seed_all68_low: list[dict[str, dict[str, float]]] = []
    per_seed_ranks: list[dict] = []
    per_seed_opp: list[float] = []
    per_seed_med_beta: list[float] = []
    per_seed_med_alpha: list[float] = []
    active_terms: list[str] = []

    for seed in SEEDS:
        ts = time.time()
        ad_s = ad.copy()
        model = pv.PathVelo(ad_s, batch_key=ds["batch_key"], seed=seed, device=DEV)
        model.fit(seed=seed, verbose=False)
        model.annotate()
        df_pt = pv.tl.pseudotime(ad_s, space="program")
        pt = df_pt["pathvelo_pseudotime"].to_numpy(float)

        X_base = np.asarray(ad_s.obsm["X_pathvelo"], dtype=np.float32)
        V_base = np.asarray(ad_s.obsm["velocity_gp"], dtype=np.float32)
        T_base = _build_markov_kernel(X_base, V_base, knn, scale=5.0)
        F_base = _absorption_fate_probs(T_base, labels, term_clusters, pt)
        base_f = {c: float(F_base[c][prog_mask].mean()) for c in term_clusters}
        per_seed_base.append({c: round(v, 5) for c, v in base_f.items()})
        active_terms = list(model.program_names)
        gene_names = list(model.var_names)

        # Showcase perturbations
        for spec in perturb_specs:
            matched = [t for t in active_terms if any(s.lower() in t.lower() for s in spec["substrings"])]
            pr = model.perturb_programs(matched, mode=spec["mode"], quantile=0.01)
            T_p = _build_markov_kernel(X_base, np.asarray(pr.after["velocity_gp"], np.float32), knn, scale=5.0)
            F_p = _absorption_fate_probs(T_p, labels, term_clusters, pt)
            delta = {c: round(float(F_p[c][prog_mask].mean() - base_f[c]), 4) for c in term_clusters}
            pert = {c: round(float(F_p[c][prog_mask].mean()), 4) for c in term_clusters}
            dv_gene = (pr.after["velocity_total"][prog_mask] - pr.before["velocity_total"][prog_mask]).mean(axis=0)
            clamped_idx = [active_terms.index(t) for t in matched]
            is_member = ad_s.varm["mask"][:, clamped_idx].sum(axis=1) > 0
            non_mem = {gene_names[i]: float(dv_gene[i]) for i in range(len(gene_names)) if not is_member[i]}
            per_seed_specs[spec["label"]].append(
                {"seed": seed, "matched_programs": matched, "pert_prog_fates": pert, "delta_prog_fates": delta, "non_mem": non_mem}
            )

        # All 68 single-GP downward clamps (empirical null distribution)
        low_map = {}
        for pname in active_terms:
            pr = model.perturb_programs(pname, mode="clamp_low", quantile=0.01)
            T_p = _build_markov_kernel(X_base, np.asarray(pr.after["velocity_gp"], np.float32), knn, scale=5.0)
            F_p = _absorption_fate_probs(T_p, labels, term_clusters, pt)
            low_map[pname] = {
                c: round(float(F_p[c][prog_mask].mean() - base_f[c]) * 100.0, 3) for c in term_clusters
            }
        per_seed_all68_low.append(low_map)

        b_arr = np.array([low_map[p]["Beta"] for p in active_terms])
        a_arr = np.array([low_map[p]["Alpha"] for p in active_terms])
        per_seed_opp.append(round(float(np.mean(a_arr * b_arr < 0)), 3))
        per_seed_med_beta.append(round(float(np.median(np.abs(b_arr))), 2))
        per_seed_med_alpha.append(round(float(np.median(np.abs(a_arr))), 2))

        sb = sorted(active_terms, key=lambda p: low_map[p]["Beta"])
        sa = sorted(active_terms, key=lambda p: low_map[p]["Alpha"])
        sd = sorted(active_terms, key=lambda p: low_map[p]["Delta"])
        ranks_s = {
            "seed": seed,
            "delta_in_delta": {"rank_1based": sd.index("PanglaoDB: Delta Cells") + 1, "delta_pp": low_map["PanglaoDB: Delta Cells"]["Delta"]},
            "alpha_in_alpha": {"rank_1based": sa.index("PanglaoDB: Alpha Cells") + 1, "delta_pp": low_map["PanglaoDB: Alpha Cells"]["Alpha"]},
            "hallmark_beta_in_beta": {"rank_1based": sb.index("Hallmark: Pancreas Beta Cells") + 1, "delta_pp": low_map["Hallmark: Pancreas Beta Cells"]["Beta"]},
            "panglao_beta_in_beta": {"rank_1based": sb.index("PanglaoDB: Beta Cells") + 1, "delta_pp": low_map["PanglaoDB: Beta Cells"]["Beta"]},
        }
        per_seed_ranks.append(ranks_s)
        print(
            f"[Pancreas seed={seed}] ({time.time()-ts:.1f}s) base={per_seed_base[-1]} "
            f"ranks: Delta #{ranks_s['delta_in_delta']['rank_1based']}, Alpha #{ranks_s['alpha_in_alpha']['rank_1based']} ({ranks_s['alpha_in_alpha']['delta_pp']:+.2f}pp), "
            f"Beta #{ranks_s['hallmark_beta_in_beta']['rank_1based']}/#{ranks_s['panglao_beta_in_beta']['rank_1based']} opp={per_seed_opp[-1]}",
            flush=True,
        )

    # Aggregate 3-seed base fates
    base_mean = {c: round(float(np.mean([b[c] for b in per_seed_base])), 5) for c in term_clusters}
    base_sd = {c: round(float(np.std([b[c] for b in per_seed_base], ddof=1)), 5) for c in term_clusters}

    # Aggregate 3-seed showcase perturbations
    out_perts = []
    for spec in perturb_specs:
        lbl = spec["label"]
        runs = per_seed_specs[lbl]
        delta_mean = {c: round(float(np.mean([r["delta_prog_fates"][c] for r in runs])), 4) for c in term_clusters}
        delta_sd = {c: round(float(np.std([r["delta_prog_fates"][c] for r in runs], ddof=1)), 4) for c in term_clusters}
        pert_mean = {c: round(float(np.mean([r["pert_prog_fates"][c] for r in runs])), 4) for c in term_clusters}
        all_g = list(runs[0]["non_mem"].keys())
        g_mean = {g: float(np.mean([r["non_mem"][g] for r in runs])) for g in all_g}
        top_down = sorted(g_mean.items(), key=lambda x: x[1])[:6]
        top_up = sorted(g_mean.items(), key=lambda x: -x[1])[:6]
        out_perts.append(
            {
                "label": lbl,
                "mode": spec["mode"],
                "matched_programs": runs[0]["matched_programs"],
                "pert_prog_fates": pert_mean,
                "delta_prog_fates": delta_mean,
                "delta_prog_fates_sd": delta_sd,
                "per_seed_delta_prog_fates": [r["delta_prog_fates"] for r in runs],
                "top_down_nonmember_genes": [(k, round(v, 4)) for k, v in top_down],
                "top_up_nonmember_genes": [(k, round(v, 4)) for k, v in top_up],
            }
        )

    # Aggregate 5-seed all-68 single-GP downward clamps
    rows_low = []
    for pname in active_terms:
        rows_low.append(
            {
                "program": pname,
                "delta_pp": {c: round(float(np.mean([m[pname][c] for m in per_seed_all68_low])), 3) for c in term_clusters},
                "delta_pp_sd": {c: round(float(np.std([m[pname][c] for m in per_seed_all68_low], ddof=1)), 3) for c in term_clusters},
                "per_seed_delta_pp": [m[pname] for m in per_seed_all68_low],
            }
        )

    beta_mean_arr = np.array([r["delta_pp"]["Beta"] for r in rows_low])
    alpha_mean_arr = np.array([r["delta_pp"]["Alpha"] for r in rows_low])
    sorted_beta = sorted(rows_low, key=lambda r: r["delta_pp"]["Beta"])
    sorted_alpha = sorted(rows_low, key=lambda r: r["delta_pp"]["Alpha"])
    sorted_delta = sorted(rows_low, key=lambda r: r["delta_pp"]["Delta"])

    def _rank_of(srows: list[dict], pname: str, fate: str, key: str) -> dict:
        for i, r in enumerate(srows, 1):
            if r["program"] == pname:
                return {
                    "rank_1based_mean": i,
                    "per_seed_ranks": [sr[key]["rank_1based"] for sr in per_seed_ranks],
                    "program": pname,
                    "delta_pp_mean": r["delta_pp"][fate],
                    "delta_pp_sd": r["delta_pp_sd"][fate],
                }
        return {}

    exact_ranks = {
        "delta_in_delta": _rank_of(sorted_delta, "PanglaoDB: Delta Cells", "Delta", "delta_in_delta"),
        "alpha_in_alpha": _rank_of(sorted_alpha, "PanglaoDB: Alpha Cells", "Alpha", "alpha_in_alpha"),
        "hallmark_beta_in_beta": _rank_of(sorted_beta, "Hallmark: Pancreas Beta Cells", "Beta", "hallmark_beta_in_beta"),
        "panglao_beta_in_beta": _rank_of(sorted_beta, "PanglaoDB: Beta Cells", "Beta", "panglao_beta_in_beta"),
    }

    # Fresh single-GP negative controls from the exact same 3-seed runs (replaces stale key!)
    low_by_name = {r["program"]: r for r in rows_low}
    fresh_single_negctrl = []
    for lbl, pname in (
        ("NegCtrl: Coagulation (1-GP)", "Hallmark: Coagulation"),
        ("NegCtrl: Spermatogenesis (1-GP)", "Hallmark: Spermatogenesis"),
        ("NegCtrl: Bile Acid (1-GP)", "Hallmark: Bile Acid Metabolism"),
    ):
        r = low_by_name[pname]
        fresh_single_negctrl.append(
            {
                "label": lbl,
                "mode": "clamp_low",
                "matched_programs": [pname],
                "delta_prog_fates": {c: round(r["delta_pp"][c] / 100.0, 4) for c in term_clusters},
                "delta_prog_fates_sd": {c: round(r["delta_pp_sd"][c] / 100.0, 4) for c in term_clusters},
                "per_seed_delta_prog_fates": [
                    {c: round(sd_row[c] / 100.0, 4) for c in term_clusters} for sd_row in r["per_seed_delta_pp"]
                ],
            }
        )

    all68_summary = {
        "seeds": list(SEEDS),
        "n_programs": len(active_terms),
        "n_progenitors": int(prog_mask.sum()),
        "base_fates": base_mean,
        "base_fates_sd": base_sd,
        "per_seed_base_fates": per_seed_base,
        "exact_1based_ranks": exact_ranks,
        "per_seed_ranks": per_seed_ranks,
        "clamp_low_summary": {
            "beta_pp_quantiles": {str(q): round(float(np.percentile(beta_mean_arr, q)), 2) for q in (5, 10, 25, 50, 75, 90, 95)},
            "alpha_pp_quantiles": {str(q): round(float(np.percentile(alpha_mean_arr, q)), 2) for q in (5, 10, 25, 50, 75, 90, 95)},
            "abs_beta_median_pp": round(float(np.median(np.abs(beta_mean_arr))), 2),
            "abs_alpha_median_pp": round(float(np.median(np.abs(alpha_mean_arr))), 2),
            "per_seed_abs_beta_median_pp": per_seed_med_beta,
            "per_seed_abs_alpha_median_pp": per_seed_med_alpha,
            "frac_alpha_beta_opposite": round(float(np.mean(alpha_mean_arr * beta_mean_arr < 0)), 3),
            "per_seed_frac_alpha_beta_opposite": per_seed_opp,
            "top10_beta_depleting": sorted_beta[:10],
            "top10_alpha_depleting": sorted_alpha[:10],
            "top10_delta_depleting": sorted_delta[:10],
        },
        "all_clamp_low": rows_low,
        "runtime_s": round(time.time() - t0, 1),
    }

    pancreas_showcase = {
        "dataset": "pancreas",
        "seeds": list(SEEDS),
        "progenitor_clusters": prog_clusters,
        "n_progenitors": int(prog_mask.sum()),
        "terminal_clusters": term_clusters,
        "base_prog_fates": {c: round(v, 4) for c, v in base_mean.items()},
        "base_prog_fates_sd": {c: round(v, 4) for c, v in base_sd.items()},
        "per_seed_base_prog_fates": [{c: round(v, 4) for c, v in b.items()} for b in per_seed_base],
        "perturbations": out_perts,
    }
    return all68_summary, pancreas_showcase, fresh_single_negctrl


def run_bonemarrow_3seed() -> dict:
    t0 = time.time()
    ds = load_raw_stage1("bonemarrow")
    ad = ds["adata"].copy()
    pv.pp.preprocess(ad, ds["gmt"], batch_key=ds["batch_key"], n_unannotated=0)
    labels = ds["labels"]
    knn = np.asarray(ad.obsm["knn_indices"], dtype=np.int64)
    term_clusters = ["Ery_2", "Mono_2", "DCs", "CLP"]
    prog_clusters = ["HSC_2", "Precursors"]
    prog_mask = np.isin(labels, prog_clusters)

    perturb_specs = [
        {"label": "KO: Heme + Erythroid", "substrings": ["Heme Metabolism", "Erythroid", "Hemangioblast"], "mode": "clamp_low"},
        {"label": "KO: Monocytes + Macrophages", "substrings": ["Monocytes", "Macrophages"], "mode": "clamp_low"},
        {"label": "KO: Dendritic Cells", "substrings": ["Dendritic"], "mode": "clamp_low"},
        {"label": "OE: Heme Metabolism", "substrings": ["Heme Metabolism"], "mode": "clamp_high"},
        {"label": "NegCtrl: Pancreas / Spermatogenesis", "substrings": ["Spermatogenesis", "Pancreas Beta", "Bile Acid"], "mode": "clamp_low"},
    ]

    per_seed_base = []
    per_seed_specs: dict[str, list[dict]] = {s["label"]: [] for s in perturb_specs}

    for seed in SEEDS:
        ts = time.time()
        ad_s = ad.copy()
        model = pv.PathVelo(ad_s, batch_key=ds["batch_key"], seed=seed, device=DEV)
        model.fit(seed=seed, verbose=False)
        model.annotate()
        df_pt = pv.tl.pseudotime(ad_s, space="program")
        pt = df_pt["pathvelo_pseudotime"].to_numpy(float)

        X_base = np.asarray(ad_s.obsm["X_pathvelo"], dtype=np.float32)
        V_base = np.asarray(ad_s.obsm["velocity_gp"], dtype=np.float32)
        T_base = _build_markov_kernel(X_base, V_base, knn, scale=5.0)
        F_base = _absorption_fate_probs(T_base, labels, term_clusters, pt)
        base_f = {c: float(F_base[c][prog_mask].mean()) for c in term_clusters}
        per_seed_base.append({c: round(v, 5) for c, v in base_f.items()})
        active_terms = list(model.program_names)
        gene_names = list(model.var_names)

        for spec in perturb_specs:
            matched = [t for t in active_terms if any(s.lower() in t.lower() for s in spec["substrings"])]
            pr = model.perturb_programs(matched, mode=spec["mode"], quantile=0.01)
            T_p = _build_markov_kernel(X_base, np.asarray(pr.after["velocity_gp"], np.float32), knn, scale=5.0)
            F_p = _absorption_fate_probs(T_p, labels, term_clusters, pt)
            delta = {c: round(float(F_p[c][prog_mask].mean() - base_f[c]), 4) for c in term_clusters}
            pert = {c: round(float(F_p[c][prog_mask].mean()), 4) for c in term_clusters}
            dv_gene = (pr.after["velocity_total"][prog_mask] - pr.before["velocity_total"][prog_mask]).mean(axis=0)
            clamped_idx = [active_terms.index(t) for t in matched]
            is_member = ad_s.varm["mask"][:, clamped_idx].sum(axis=1) > 0
            non_mem = {gene_names[i]: float(dv_gene[i]) for i in range(len(gene_names)) if not is_member[i]}
            per_seed_specs[spec["label"]].append(
                {"seed": seed, "matched_programs": matched, "pert_prog_fates": pert, "delta_prog_fates": delta, "non_mem": non_mem}
            )
        print(f"[BoneMarrow seed={seed}] ({time.time()-ts:.1f}s) base={per_seed_base[-1]}", flush=True)

    base_mean = {c: round(float(np.mean([b[c] for b in per_seed_base])), 4) for c in term_clusters}
    base_sd = {c: round(float(np.std([b[c] for b in per_seed_base], ddof=1)), 4) for c in term_clusters}
    out_perts = []
    for spec in perturb_specs:
        lbl = spec["label"]
        runs = per_seed_specs[lbl]
        delta_mean = {c: round(float(np.mean([r["delta_prog_fates"][c] for r in runs])), 4) for c in term_clusters}
        delta_sd = {c: round(float(np.std([r["delta_prog_fates"][c] for r in runs], ddof=1)), 4) for c in term_clusters}
        pert_mean = {c: round(float(np.mean([r["pert_prog_fates"][c] for r in runs])), 4) for c in term_clusters}
        all_g = list(runs[0]["non_mem"].keys())
        g_mean = {g: float(np.mean([r["non_mem"][g] for r in runs])) for g in all_g}
        top_down = sorted(g_mean.items(), key=lambda x: x[1])[:6]
        top_up = sorted(g_mean.items(), key=lambda x: -x[1])[:6]
        print(f"  [BM 5-seed {lbl}] mean={delta_mean} sd={delta_sd}", flush=True)
        out_perts.append(
            {
                "label": lbl,
                "mode": spec["mode"],
                "matched_programs": runs[0]["matched_programs"],
                "pert_prog_fates": pert_mean,
                "delta_prog_fates": delta_mean,
                "delta_prog_fates_sd": delta_sd,
                "per_seed_delta_prog_fates": [r["delta_prog_fates"] for r in runs],
                "top_down_nonmember_genes": [(k, round(v, 4)) for k, v in top_down],
                "top_up_nonmember_genes": [(k, round(v, 4)) for k, v in top_up],
            }
        )

    return {
        "dataset": "bonemarrow",
        "seeds": list(SEEDS),
        "progenitor_clusters": prog_clusters,
        "n_progenitors": int(prog_mask.sum()),
        "terminal_clusters": term_clusters,
        "base_prog_fates": base_mean,
        "base_prog_fates_sd": base_sd,
        "per_seed_base_prog_fates": [{c: round(v, 4) for c, v in b.items()} for b in per_seed_base],
        "perturbations": out_perts,
        "runtime_s": round(time.time() - t0, 1),
    }


def main():
    all68, pan_show, fresh_negctrl = run_pancreas_3seed()
    bm_show = run_bonemarrow_3seed()

    OUT_ALL68.parent.mkdir(parents=True, exist_ok=True)
    OUT_ALL68.write_text(json.dumps(all68, indent=2))
    print(f"Saved {OUT_ALL68}", flush=True)

    showcase = {
        "pancreas": pan_show,
        "pancreas_single_negctrl": fresh_negctrl,
        "bonemarrow": bm_show,
    }
    OUT_SHOWCASE.parent.mkdir(parents=True, exist_ok=True)
    OUT_SHOWCASE.write_text(json.dumps(showcase, indent=2))
    print(f"Saved {OUT_SHOWCASE}", flush=True)


if __name__ == "__main__":
    main()
