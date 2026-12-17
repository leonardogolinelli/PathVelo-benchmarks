"""Phase 2 (2): Fairness controls & shuffled-mask direction across all 13 non-atlas datasets.

Addresses Peer Review 1 M2, M3, M4 & Review 3 O3, O7:
  1. PathVelo POOLED (batch_key=None, 3 seeds) on all 4 multi-batch non-atlas datasets
     (erythroid_full, gastrulation_e75, small_intestine, fucci_rpe1) + Pancreas with
     `general_panel.gmt` (3 seeds) — exact apples-to-apples comparison against pooled peers.
  2. Shuffled-mask direction (`mask_shuffled`, seed 0) across all 13 non-atlas directional/cyclic
     datasets — reporting R^2, gene net CBDir, pinv net CBDir, and gene-velocity cosine vs real mask.
  3. W+-projected external peers across all 13 non-atlas datasets — projecting every stored
     external peer's gene velocity through PathVelo's trained primal pseudoinverse W+ on shared
     genes to separate kinetic accuracy from program-space projection denoising.

Saves results/phase2_fairness_and_shuffled.json (~10 min GPU, ~2 GB VRAM).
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

from benchmarks.common import eval_common
import pathvelo as pv

ROOT = _BENCH_ROOT
RES_DIR = ROOT / "results/baselines"
OUT = ROOT / "results/phase2_fairness_and_shuffled.json"
DEV = "cuda" if torch.cuda.is_available() else "cpu"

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
MULTIBATCH4 = ["erythroid_full", "gastrulation_e75", "small_intestine", "fucci_rpe1"]
PEERS = [
    "scvelo_dynamical",
    "scvelo_stochastic",
    "velovi",
    "unitvelo_unified",
    "cell2fate",
    "celldancer",
    "regvelo",
]


def _fit_and_eval(ds: dict, gmt_path: str, batch_key: str | None, seed: int, mask_key: str = "mask"):
    ad = ds["adata"].copy()
    pv.pp.preprocess(ad, gene_sets=gmt_path, batch_key=batch_key)
    if mask_key != "mask":
        pv.pp.shuffle_gene_programs(ad, seed=seed, mask_key="mask", key_added=mask_key)
    t0 = time.time()
    m = pv.PathVelo(ad, batch_key=batch_key, mask_key=mask_key, seed=seed, device=DEV)
    m.fit(seed=seed)
    rt = time.time() - t0
    out = m.get_outputs()
    u, s = ad.layers["Mu"], ad.layers["Ms"]
    tot = u + s
    r2 = float(np.median(1.0 - ((out["reconstruction"] - tot) ** 2).mean(0) / np.maximum(tot.var(0), 1e-12)))
    ev_g = eval_common.evaluate_velocity(ds, s, out["velocity"], space_label="gene", runtime_s=rt)
    ev_p = eval_common.evaluate_velocity(ds, out["latent"], out["velocity_gp"], space_label="program_pinv", runtime_s=rt)
    return {
        "model": m,
        "ad": ad,
        "out": out,
        "r2": round(r2, 4),
        "gene": ev_g,
        "pinv": ev_p,
        "runtime_s": round(rt, 2),
    }


def _median_cos(v1: np.ndarray, v2: np.ndarray) -> float:
    a, b = v1.astype(np.float64), v2.astype(np.float64)
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    ok = (na > 1e-12) & (nb > 1e-12)
    return round(float(np.median((a[ok] * b[ok]).sum(1) / (na[ok] * nb[ok]))), 4) if ok.any() else float("nan")


def main():
    t_all = time.time()
    s1 = json.loads((RES_DIR / "stage1_all_summary.json").read_text())
    gen_gmt = str(ROOT / "gene_sets/general_panel.gmt")

    # 1. Pooled PathVelo (batch_key=None, 3 seeds) on 4 multi-batch datasets + Pancreas general_panel (3 seeds)
    print("=== 1. Pooled PathVelo (batch_key=None) & Pancreas general_panel (3 seeds) ===", flush=True)
    pooled_res = {}
    for dname in MULTIBATCH4:
        ds = eval_common.load_raw_stage1(dname)
        g_nets, p_nets, g_aucs, p_aucs = [], [], [], []
        for seed in (0, 1, 2):
            r = _fit_and_eval(ds, str(ds["gmt"]), batch_key=None, seed=seed)
            g_nets.append(r["gene"]["net_mean"])
            p_nets.append(r["pinv"]["net_mean"])
            if r["gene"].get("pt_auc") is not None:
                g_aucs.append(r["gene"]["pt_auc"])
            if r["pinv"].get("pt_auc") is not None:
                p_aucs.append(r["pinv"]["pt_auc"])
        pooled_res[dname] = {
            "gene_net_mean": round(float(np.mean(g_nets)), 4),
            "pinv_net_mean": round(float(np.mean(p_nets)), 4),
            "gene_pt_auc": round(float(np.mean(g_aucs)), 4) if g_aucs else None,
            "pinv_pt_auc": round(float(np.mean(p_aucs)), 4) if p_aucs else None,
            "batched_gene_net": s1[dname]["lineagevi_gene"]["net_mean"],
            "batched_pinv_net": s1[dname]["lineagevi_pinv"]["net_mean"],
        }
        print(f"  {dname:18s}: pooled gene={pooled_res[dname]['gene_net_mean']:+.3f} pinv={pooled_res[dname]['pinv_net_mean']:+.3f} (batched: {pooled_res[dname]['batched_gene_net']:+.3f}/{pooled_res[dname]['batched_pinv_net']:+.3f})", flush=True)

    # Pancreas with general_panel.gmt (3 seeds)
    ds_pan = eval_common.load_raw_stage1("pancreas")
    pg_g, pg_p, pg_auc = [], [], []
    for seed in (0, 1, 2):
        r = _fit_and_eval(ds_pan, gen_gmt, batch_key=None, seed=seed)
        pg_g.append(r["gene"]["net_mean"])
        pg_p.append(r["pinv"]["net_mean"])
        pg_auc.append(r["pinv"]["pt_auc"])
    pancreas_general = {
        "gene_net_mean": round(float(np.mean(pg_g)), 4),
        "pinv_net_mean": round(float(np.mean(pg_p)), 4),
        "pinv_pt_auc": round(float(np.mean(pg_auc)), 4),
        "pancreas_panel_gene_net": s1["pancreas"]["lineagevi_gene"]["net_mean"],
        "pancreas_panel_pinv_net": s1["pancreas"]["lineagevi_pinv"]["net_mean"],
    }
    print(f"  pancreas (general_panel 3s): gene={pancreas_general['gene_net_mean']:+.3f} pinv={pancreas_general['pinv_net_mean']:+.3f} auc={pancreas_general['pinv_pt_auc']:.3f}", flush=True)

    # Compute exact 13-dataset fully-pooled + general_panel PathVelo mean
    fully_pooled_gene = []
    fully_pooled_pinv = []
    for dname in ALL13_DIR:
        if dname == "pancreas":
            fully_pooled_gene.append(pancreas_general["gene_net_mean"])
            fully_pooled_pinv.append(pancreas_general["pinv_net_mean"])
        elif dname in pooled_res:
            fully_pooled_gene.append(pooled_res[dname]["gene_net_mean"])
            fully_pooled_pinv.append(pooled_res[dname]["pinv_net_mean"])
        else:
            fully_pooled_gene.append(s1[dname]["lineagevi_gene"]["net_mean"])
            fully_pooled_pinv.append(s1[dname]["lineagevi_pinv"]["net_mean"])
    pooled_summary = {
        "mean13_fully_pooled_general_gene": round(float(np.mean(fully_pooled_gene)), 4),
        "mean13_fully_pooled_general_pinv": round(float(np.mean(fully_pooled_pinv)), 4),
        "n_pos_gene": int(sum(v > 0 for v in fully_pooled_gene)),
        "n_pos_pinv": int(sum(v > 0 for v in fully_pooled_pinv)),
    }
    print("  13-ds FULLY POOLED + general_panel:", pooled_summary, flush=True)

    # 2 & 3. Shuffled-mask direction (all 13 ds, seed 0) + W+-projected external peers (all 13 ds)
    print("\n=== 2 & 3. Shuffled-mask direction + W+-projected external peers across 13 datasets ===", flush=True)
    shuffled_res = {}
    peer_wplus = {p: {} for p in PEERS}
    peer_wplus["pathvelo_spliced_wplus"] = {}

    for dname in ALL13_DIR:
        ds = eval_common.load_raw_stage1(dname)
        bkey = ds["batch_key"]
        gmt = str(ds["gmt"])
        r_real = _fit_and_eval(ds, gmt, batch_key=bkey, seed=0, mask_key="mask")
        r_shuf = _fit_and_eval(ds, gmt, batch_key=bkey, seed=0, mask_key="mask_shuffled")
        cos_g = _median_cos(r_real["out"]["velocity"], r_shuf["out"]["velocity"])
        shuffled_res[dname] = {
            "real_r2": r_real["r2"],
            "shuf_r2": r_shuf["r2"],
            "real_gene_net": r_real["gene"]["net_mean"],
            "shuf_gene_net": r_shuf["gene"]["net_mean"],
            "real_pinv_net": r_real["pinv"]["net_mean"],
            "shuf_pinv_net": r_shuf["pinv"]["net_mean"],
            "gene_vel_cos_real_vs_shuf": cos_g,
        }
        print(
            f"  {dname:18s} shuf: R2 {r_real['r2']:.3f} vs {r_shuf['r2']:.3f} | "
            f"gene {r_real['gene']['net_mean']:+.3f} vs {r_shuf['gene']['net_mean']:+.3f} | "
            f"pinv {r_real['pinv']['net_mean']:+.3f} vs {r_shuf['pinv']['net_mean']:+.3f} | cos={cos_g:.3f}",
            flush=True,
        )

        # Project each external peer's stored gene velocity onto PathVelo's trained W+ on shared genes
        m_real = r_real["model"]
        W_full = m_real.program_weights().to_numpy().astype(np.float64)  # (G, P)
        g_scale = m_real.gene_scale.astype(np.float64)
        pv_var_idx = {g: i for i, g in enumerate(m_real.var_names)}
        Z_real = r_real["out"]["latent"]

        # Reference: PathVelo's own spliced velocity projected via the same W+
        ridge = float(m_real._hparams["projection_ridge"])
        P_all = W_full @ np.linalg.inv(W_full.T @ W_full + ridge * np.eye(W_full.shape[1]))
        v_pv_s_gp = (r_real["out"]["velocity"] / g_scale[None, :]) @ P_all
        ev_pv_s = eval_common.evaluate_velocity(ds, Z_real, v_pv_s_gp.astype(np.float32), space_label="program_pinv")
        peer_wplus["pathvelo_spliced_wplus"][dname] = {
            "net_mean": ev_pv_s["net_mean"],
            "pt_auc": ev_pv_s.get("pt_auc"),
            "n_shared_genes": len(m_real.var_names),
        }

        for peer in PEERS:
            npz_p = RES_DIR / dname / f"{peer}_seed0.npz"
            if not npz_p.exists():
                continue
            z = np.load(npz_p, allow_pickle=True)
            p_vars = [str(g) for g in z["var_names"]]
            V_peer = z["velocity"].astype(np.float64)
            X_peer = z["state"].astype(np.float64)
            shared_p = [j for j, g in enumerate(p_vars) if g in pv_var_idx and np.isfinite(V_peer[:, j]).all()]
            if len(shared_p) < 10:
                continue
            shared_pv = [pv_var_idx[p_vars[j]] for j in shared_p]
            W_sub = W_full[shared_pv]
            P_sub = W_sub @ np.linalg.inv(W_sub.T @ W_sub + ridge * np.eye(W_sub.shape[1]))
            sd_peer = np.maximum(X_peer[:, shared_p].std(axis=0), 1e-6)
            V_peer_gp = (V_peer[:, shared_p] / sd_peer[None, :]) @ P_sub
            ev_pw = eval_common.evaluate_velocity(ds, Z_real, V_peer_gp.astype(np.float32), space_label="program_pinv")
            peer_wplus[peer][dname] = {
                "net_mean": ev_pw["net_mean"],
                "gene_net_mean": s1[dname][peer]["net_mean"],
                "pt_auc": ev_pw.get("pt_auc"),
                "n_shared_genes": len(shared_p),
            }

    wplus_summary = {}
    for k, dmap in peer_wplus.items():
        vals = [v["net_mean"] for v in dmap.values() if v.get("net_mean") is not None]
        wplus_summary[k] = {
            "n_ds": len(vals),
            "mean_wplus_net": round(float(np.mean(vals)), 4) if vals else None,
            "n_pos": int(sum(v > 0 for v in vals)),
        }
    print("\nW+-projected peer summary:", json.dumps(wplus_summary, indent=2), flush=True)

    shuf_summary = {
        "mean13_real_r2": round(float(np.mean([v["real_r2"] for v in shuffled_res.values()])), 4),
        "mean13_shuf_r2": round(float(np.mean([v["shuf_r2"] for v in shuffled_res.values()])), 4),
        "r2_wins": int(sum(v["real_r2"] > v["shuf_r2"] for v in shuffled_res.values())),
        "mean13_real_gene_net": round(float(np.mean([v["real_gene_net"] for v in shuffled_res.values()])), 4),
        "mean13_shuf_gene_net": round(float(np.mean([v["shuf_gene_net"] for v in shuffled_res.values()])), 4),
        "mean13_real_pinv_net": round(float(np.mean([v["real_pinv_net"] for v in shuffled_res.values()])), 4),
        "mean13_shuf_pinv_net": round(float(np.mean([v["shuf_pinv_net"] for v in shuffled_res.values()])), 4),
        "median_gene_vel_cos": round(float(np.median([v["gene_vel_cos_real_vs_shuf"] for v in shuffled_res.values()])), 4),
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(
            {
                "pooled_multibatch": pooled_res,
                "pancreas_general_panel": pancreas_general,
                "fully_pooled_summary": pooled_summary,
                "shuffled_per_dataset": shuffled_res,
                "shuffled_summary": shuf_summary,
                "peer_wplus_per_dataset": peer_wplus,
                "peer_wplus_summary": wplus_summary,
                "runtime_s": round(time.time() - t_all, 1),
            },
            indent=2,
        )
    )
    print(f"\nSaved {OUT}", flush=True)


if __name__ == "__main__":
    main()
