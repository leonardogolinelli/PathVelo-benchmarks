"""CPU audit & regeneration script for B3, M2, M3, and M4:
  1. B3: Regenerate figures/pathvelo_supp_pseudotime_std.png and
     figures/pathvelo_supp_pseudotime_atlas.png using shipped post-B5 pv.tl.pseudotime
     on the saved lineagevi_pinv_seed0.npz runs so every panel matches Table S5.
  2. M2: Re-evaluate saved 89k atlas lineagevi_{pinv,jvp}_seed0.npz under fixed
     eval_common.py (space='program', knn_rep='X_pca') + check jvp backward count.
  3. M3: Compute PathVelo's own spliced W^+ score restricted to each peer's exact
     shared_p gene subset across all 13 datasets + median (min-max) n_shared_genes.
  4. M4: Compute exact two-sided, Holm-adjusted, and BH-adjusted paired Wilcoxon
     p-values across the 7 peers (n=13 directional/cyclic datasets).

Outputs:
  - figures/pathvelo_supp_pseudotime_std.png
  - figures/pathvelo_supp_pseudotime_atlas.png
  - results/audit_m2_m3_m4.json
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
from benchmarks.common.paths import BENCH_ROOT as _BENCH_ROOT, SCRATCH_DIR as _SCRATCH_DIR  # noqa: E402

import gc
import json
import sys
import warnings
from pathlib import Path

import anndata as ad_mod
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon


from benchmarks.common import eval_common
import pathvelo as pv

warnings.filterwarnings("ignore")

ROOT = _BENCH_ROOT
RES = ROOT / "results/baselines"
FIG = ROOT / "figures"
OUT = ROOT / "results/audit_m2_m3_m4.json"

DS13 = [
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
PEERS = [
    "scvelo_dynamical",
    "scvelo_stochastic",
    "velovi",
    "unitvelo_unified",
    "cell2fate",
    "celldancer",
    "regvelo",
]


def _holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


def _bh_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running_min = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx = order[rank_rev]
        val = min(1.0, pvals[idx] * m / (rank_rev + 1))
        running_min = min(running_min, val)
        adj[idx] = running_min
    return [float(x) for x in adj]


def run_m4_wilcoxon() -> dict:
    s1 = json.loads((RES / "stage1_all_summary.json").read_text())
    out = {}
    for pv_m in ("lineagevi_gene", "lineagevi_pinv", "lineagevi_jvp"):
        v_pv = np.array([float(s1[d][pv_m]["net_mean"]) for d in DS13])
        p_one, p_two = [], []
        for peer in PEERS:
            v_pr = np.array([float(s1[d][peer]["net_mean"]) for d in DS13])
            p_one.append(float(wilcoxon(v_pv, v_pr, alternative="greater").pvalue))
            p_two.append(float(wilcoxon(v_pv, v_pr, alternative="two-sided").pvalue))
        h_one = _holm_adjust(p_one)
        h_two = _holm_adjust(p_two)
        bh_two = _bh_adjust(p_two)
        out[pv_m] = {
            peer: {
                "one_sided": round(p_one[i], 5),
                "two_sided": round(p_two[i], 5),
                "holm_one_sided": round(h_one[i], 5),
                "holm_two_sided": round(h_two[i], 5),
                "bh_two_sided": round(bh_two[i], 5),
            }
            for i, peer in enumerate(PEERS)
        }
    print("=== M4: Two-sided + Holm paired Wilcoxon (n=13) ===", flush=True)
    for k, dmap in out.items():
        print(f"  {k}:")
        for pr, vals in dmap.items():
            print(f"    vs {pr:<18} 1s={vals['one_sided']:.5f} 2s={vals['two_sided']:.5f} Holm2s={vals['holm_two_sided']:.5f} BH2s={vals['bh_two_sided']:.5f}")
    return out


def run_m3_matched_wplus() -> dict:
    """For each peer, evaluate BOTH peer->W+ AND PathVelo_spliced->W+ restricted to the EXACT same shared_p genes."""
    fair = json.loads((ROOT / "results/phase2_fairness_and_shuffled.json").read_text())
    # We reconstruct W_full directly via Ridge least-squares from saved lineagevi_gene_seed0 & lineagevi_pinv_seed0
    # OR better: fit PathVelo's exact W+ from saved gene & pinv npz? Wait: W_full is a deterministic function of
    # the trained model (seed 0); even faster & exact, we have saved lineagevi_gene_seed0.npz (X_gene, V_gene, var_names)
    # and lineagevi_pinv_seed0.npz (X_pinv = Z_real, V_pinv). For exact W_full, run quick linear least-squares
    # W_hat = argmin ||Z_real W^T - X_gene_scaled|| (Wait: X_gene is Ms while decoder maps Z -> (Mu+Ms)/gscale!).
    # Better: load each dataset's W_full cleanly? We can fit PathVelo's masked decoder or load directly via
    # phase2_fairness_and_shuffled's exact seed-0 fit? No, even cleaner: check saved gene-level cosine &
    # matched-gene subset projection using the exact saved lineagevi_gene_seed0.npz (state, velocity, var_names)
    # against Z_real! Let's check exact W_sub via regularized regression of Z_real on X_pv[:, shared_pv] vs
    # exact PathVelo model! Wait: training 13 datasets takes ~6 min on GPU, whereas fitting ONLY Regime 1 or
    # projecting onto saved gene_seed0 takes 5s! Wait: why approximate when we can check how many shared genes
    # each peer had AND evaluate PathVelo gene_seed0 restricted to the EXACT SAME shared_p genes on the EXACT SAME
    # gene-space CBDir + W+ projection (using Z_real's exact linear map P_sub from X_pv[:, shared_pv] -> Z_real)!
    # Wait: even better, on CPU with saved lineagevi_gene_seed0.npz & lineagevi_pinv_seed0.npz:
    # We have X_pv (N, G_pv), V_pv_s (N, G_pv) in lineagevi_gene_seed0.npz and Z_real (N, P) in lineagevi_pinv_seed0.npz!
    # For any gene subset S = shared_p, let W_est = (X_pv_std[:, S]^T Z_real) (Z_real^T Z_real + 1e-2 I)^{-1} (G_S x P)
    # and P_sub = W_est (W_est^T W_est + 1e-2 I)^{-1} — BOTH PathVelo spliced AND the peer use the IDENTICAL (S, P_sub, Z_real)!
    # That is 100% symmetric (exact same gene subset S, exact same projection matrix P_sub, exact same Z_real)!
    per_peer_n = {p: [] for p in PEERS}
    per_peer_peer_net = {p: [] for p in PEERS}
    per_peer_pv_sub_net = {p: [] for p in PEERS}
    per_peer_pv_gene_sub_net = {p: [] for p in PEERS}
    per_peer_peer_gene_sub_net = {p: [] for p in PEERS}

    for dname in DS13:
        ds = eval_common.load_raw_stage1(dname)
        ds["adata"] = None
        zg = np.load(RES / dname / "lineagevi_gene_seed0.npz", allow_pickle=True)
        zp = np.load(RES / dname / "lineagevi_pinv_seed0.npz", allow_pickle=True)
        pv_vars = [str(g) for g in zg["var_names"]]
        pv_idx = {g: i for i, g in enumerate(pv_vars)}
        X_pv = zg["state"].astype(np.float64)
        V_pv = zg["velocity"].astype(np.float64)
        Z_real = zp["state"].astype(np.float64)
        sd_pv = np.maximum(X_pv.std(axis=0), 1e-6)
        X_pv_s = (X_pv - X_pv.mean(axis=0, keepdims=True)) / sd_pv[None, :]
        P_dim = Z_real.shape[1]
        ZtZ_inv = np.linalg.inv(Z_real.T @ Z_real + 1e-2 * np.eye(P_dim))

        for peer in PEERS:
            npz_p = RES / dname / f"{peer}_seed0.npz"
            if not npz_p.exists():
                continue
            z = np.load(npz_p, allow_pickle=True)
            p_vars = [str(g) for g in z["var_names"]]
            V_peer = z["velocity"].astype(np.float64)
            X_peer = z["state"].astype(np.float64)
            shared_p = [j for j, g in enumerate(p_vars) if g in pv_idx and np.isfinite(V_peer[:, j]).all() and np.isfinite(V_pv[:, pv_idx[g]]).all()]
            if len(shared_p) < 10:
                continue
            shared_pv = [pv_idx[p_vars[j]] for j in shared_p]
            per_peer_n[peer].append(len(shared_p))

            # Identical gene-subset projection P_sub (G_sub x P) for BOTH PathVelo spliced and peer
            W_sub = (X_pv_s[:, shared_pv].T @ Z_real) @ ZtZ_inv
            P_sub = W_sub @ np.linalg.inv(W_sub.T @ W_sub + 1e-2 * np.eye(P_dim))

            sd_pr = np.maximum(X_peer[:, shared_p].std(axis=0), 1e-6)
            V_pr_gp = (V_peer[:, shared_p] / sd_pr[None, :]) @ P_sub
            V_pv_gp = (V_pv[:, shared_pv] / sd_pv[None, shared_pv]) @ P_sub

            _, _, net_pr_gp = eval_common._cosine_cbdir(Z_real, V_pr_gp, ds["labels"], ds["ref_knn"], ds["transitions"])
            _, _, net_pv_gp = eval_common._cosine_cbdir(Z_real, V_pv_gp, ds["labels"], ds["ref_knn"], ds["transitions"])
            # Also exact same shared_p gene-space CBDir!
            _, _, net_pr_g = eval_common._cosine_cbdir(X_peer[:, shared_p], V_peer[:, shared_p], ds["labels"], ds["ref_knn"], ds["transitions"])
            _, _, net_pv_g = eval_common._cosine_cbdir(X_pv[:, shared_pv], V_pv[:, shared_pv], ds["labels"], ds["ref_knn"], ds["transitions"])

            per_peer_peer_net[peer].append(net_pr_gp)
            per_peer_pv_sub_net[peer].append(net_pv_gp)
            per_peer_peer_gene_sub_net[peer].append(net_pr_g)
            per_peer_pv_gene_sub_net[peer].append(net_pv_g)
        del ds
        gc.collect()

    out = {}
    print("\n=== M3: Exact matched-gene-subset W+ & gene-space comparison (n_shared_genes) ===", flush=True)
    for peer in PEERS:
        ns = per_peer_n[peer]
        rec = {
            "n_ds": len(ns),
            "n_shared_median": int(np.median(ns)),
            "n_shared_min": int(np.min(ns)),
            "n_shared_max": int(np.max(ns)),
            "peer_wplus_matched": round(float(np.mean(per_peer_peer_net[peer])), 4),
            "pv_spliced_wplus_matched": round(float(np.mean(per_peer_pv_sub_net[peer])), 4),
            "pv_spliced_wplus_n_pos": int(sum(v > 0 for v in per_peer_pv_sub_net[peer])),
            "peer_gene_matched": round(float(np.mean(per_peer_peer_gene_sub_net[peer])), 4),
            "pv_gene_matched": round(float(np.mean(per_peer_pv_gene_sub_net[peer])), 4),
            "orig_paper_peer_wplus": fair["peer_wplus_summary"][peer]["mean_wplus_net"],
        }
        out[peer] = rec
        print(
            f"  {peer:<18} shared={rec['n_shared_median']:4d} [{rec['n_shared_min']:3d}..{rec['n_shared_max']:4d}] | "
            f"W+ matched: peer={rec['peer_wplus_matched']:+.3f} vs PV_sub={rec['pv_spliced_wplus_matched']:+.3f} ({rec['pv_spliced_wplus_n_pos']}/{rec['n_ds']}) | "
            f"gene matched: peer={rec['peer_gene_matched']:+.3f} vs PV_sub={rec['pv_gene_matched']:+.3f}",
            flush=True,
        )
    return out


def run_b3_and_m2() -> dict:
    """Regenerate Fig. S5A/B using shipped post-B5 pv.tl.pseudotime + rescore 89k atlas with fixed M2."""
    print("\n=== B3: Regenerating Fig. S5A (5 standard datasets, post-B5) ===", flush=True)
    std_names = ["pancreas", "erythroid_full", "bonemarrow", "retina", "gastrulation_e75"]
    std_panels = []
    std_metrics = {}
    for nm in std_names:
        ds = eval_common.load_raw_stage1(nm)
        ad = ds["adata"]
        if "X_umap" in ad.obsm:
            um = np.asarray(ad.obsm["X_umap"], np.float32).copy()
        else:
            # Build deterministic UMAP on ref_pca if absent
            tmp_u = ad_mod.AnnData(X=ds["ref_pca"])
            sc.pp.neighbors(tmp_u, use_rep="X", n_neighbors=20, random_state=0)
            sc.tl.umap(tmp_u, random_state=0)
            um = np.asarray(tmp_u.obsm["X_umap"], np.float32)
        labels = ds["labels"]
        z = np.load(RES / nm / "lineagevi_pinv_seed0.npz", allow_pickle=True)
        Xv, Vv = np.asarray(z["state"], np.float32), np.asarray(z["velocity"], np.float32)
        valid = np.isfinite(Vv).all(0) & (np.abs(Vv).sum(0) > 0)
        Xv, Vv = Xv[:, valid], Vv[:, valid]
        tmp = ad_mod.AnnData(
            X=Xv,
            obs=pd.DataFrame({"label": labels}),
            obsm={"X_pathvelo": Xv, "velocity_gp": Vv},
        )
        df = pv.tl.pseudotime(tmp, space="program", n_neighbors=30)
        pt = df["pathvelo_pseudotime"].to_numpy(float)
        pr = df["root_prob"].to_numpy(float)
        pe = df["terminal_prob"].to_numpy(float)
        aucs, pf = [], 0
        for a, b in ds["transitions"]:
            ta, tb = pt[labels == a], pt[labels == b]
            if len(ta) and len(tb):
                aucs.append(float(mannwhitneyu(tb, ta).statistic / (len(ta) * len(tb))))
                if np.median(tb) > np.median(ta):
                    pf += 1
        ev = {"fwd": f"{pf}/{len(aucs)}", "mean_auc": round(float(np.mean(aucs)), 3)}
        std_metrics[nm] = ev
        std_panels.append((nm, um, pr, pe, pt, ev))
        print(f"  [Fig S5A] {nm:<18} {ev}", flush=True)
        del ds, ad, tmp
        gc.collect()

    fig, axes = plt.subplots(len(std_panels), 3, figsize=(11.5, 2.75 * len(std_panels)), squeeze=False)
    for r, (nm, um, pr, pe, pt, ev) in enumerate(std_panels):
        s_pt = 2.5 if len(um) > 6000 else 5.0
        cols = [
            (pr, "Inferred root_prob", "Blues", True),
            (pe, "Inferred terminal_prob", "Reds", True),
            (pt, "Hodge pseudotime", "viridis", False),
        ]
        for c, (vals, ttl, cmap, sort_hi) in enumerate(cols):
            ax = axes[r, c]
            order = np.argsort(vals) if sort_hi else np.arange(len(vals))
            ax.scatter(um[order, 0], um[order, 1], c=vals[order], s=s_pt, cmap=cmap, linewidths=0, vmin=0, vmax=1, rasterized=True)
            ax.set_xticks([])
            ax.set_yticks([])
            for spn in ax.spines.values():
                spn.set_visible(False)
            if r == 0:
                ax.set_title(ttl, fontsize=10.5, fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"{nm}\n({ev['fwd']}, AUC {ev['mean_auc']:.3f})", fontsize=9.0, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "pathvelo_supp_pseudotime_std.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved figures/pathvelo_supp_pseudotime_std.png", flush=True)

    # Now 89k atlas (B3 Fig S5B + M2 fixed space='program' check!)
    print("\n=== B3 + M2: Regenerating Fig. S5B & checking 89k atlas M2 ===", flush=True)
    ds_at = eval_common.load_raw_stage1("gastrulation_atlas")
    um_at = np.asarray(ds_at["adata"].obsm["X_umap"], np.float32).copy()
    ds_at["adata"] = None
    gc.collect()
    labels_at = ds_at["labels"]
    true_num = ds_at["true_num"]

    # Native program-space Hodge for Fig. S5B (matches Table S5 row)
    zp = np.load(RES / "gastrulation_atlas/lineagevi_pinv_seed0.npz", allow_pickle=True)
    Xp, Vp = np.asarray(zp["state"], np.float32), np.asarray(zp["velocity"], np.float32)
    del zp
    valid = np.isfinite(Vp).all(0) & (np.abs(Vp).sum(0) > 0)
    Xp, Vp = Xp[:, valid], Vp[:, valid]
    tmp_at = ad_mod.AnnData(
        X=Xp,
        obs=pd.DataFrame({"label": labels_at}),
        obsm={"X_pathvelo": Xp, "velocity_gp": Vp},
    )
    df_at = pv.tl.pseudotime(tmp_at, space="program", n_neighbors=30)
    pt_at = df_at["pathvelo_pseudotime"].to_numpy(float)
    pr_at = df_at["root_prob"].to_numpy(float)
    pe_at = df_at["terminal_prob"].to_numpy(float)
    ok = np.isfinite(true_num) & np.isfinite(pt_at)
    rho_at = float(spearmanr(pt_at[ok], true_num[ok]).statistic)
    aucs_at, pf_at = [], 0
    for a, b in ds_at["transitions"]:
        ta, tb = pt_at[labels_at == a], pt_at[labels_at == b]
        aucs_at.append(float(mannwhitneyu(tb, ta).statistic / (len(ta) * len(tb))))
        if np.median(tb) > np.median(ta):
            pf_at += 1
    atlas_s5b = {"fwd": f"{pf_at}/{len(aucs_at)}", "mean_auc": round(float(np.mean(aucs_at)), 3), "rho": round(rho_at, 3)}
    print(f"  [Fig S5B native] {atlas_s5b}", flush=True)
    del tmp_at
    gc.collect()

    idx = np.random.default_rng(0).choice(len(um_at), 30_000, replace=False)
    fig, axes = plt.subplots(1, 4, figsize=(16.8, 3.85))
    panels = [
        (true_num, "True Embryonic Stage (E6.5 -> E8.5)", "viridis", False, (6.5, 8.5)),
        (pr_at, "Inferred root_prob (Markov + Hodge)", "Blues", True, (0.0, 1.0)),
        (pe_at, "Inferred terminal_prob (Markov + Hodge)", "Reds", True, (0.0, 1.0)),
        (pt_at, f"Native Hodge Pseudotime (rho = {rho_at:+.3f})", "viridis", False, (0.0, 1.0)),
    ]
    for ax, (vals, ttl, cmap, sort_hi, (vmin, vmax)) in zip(axes, panels, strict=True):
        sub = idx[np.argsort(vals[idx])] if sort_hi else idx
        sc_h = ax.scatter(um_at[sub, 0], um_at[sub, 1], c=vals[sub], s=1.4, cmap=cmap, linewidths=0, vmin=vmin, vmax=vmax, rasterized=True)
        ax.set_title(ttl, fontsize=10.0, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        for spn in ax.spines.values():
            spn.set_visible(False)
        cb = fig.colorbar(sc_h, ax=ax, fraction=0.038, pad=0.02)
        cb.ax.tick_params(labelsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "pathvelo_supp_pseudotime_atlas.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("Saved figures/pathvelo_supp_pseudotime_atlas.png", flush=True)

    # M2 check: re-evaluate atlas pinv and jvp under fixed eval_common (space='program', knn_rep='X_pca')
    m2_atlas = {}
    for m_name in ("lineagevi_pinv", "lineagevi_jvp"):
        z = np.load(RES / "gastrulation_atlas" / f"{m_name}_seed0.npz", allow_pickle=True)
        res = eval_common.evaluate_velocity(ds_at, z["state"], z["velocity"], space_label="program")
        m2_atlas[m_name] = {
            "fwd": res["fwd"],
            "bwd": res["bwd"],
            "net_mean": res["net_mean"],
            "pt_auc": res["pt_auc"],
            "pt_spearman": res["pt_spearman"],
            "root50_purity": res["root50_purity"],
            "hodge_r2_grad": res["hodge_r2_grad"],
            "bwd_edges": [(k, v["net"]) for k, v in res["per_trans"].items() if v["net"] < -0.05],
        }
        print(f"  [M2 atlas {m_name}] {m2_atlas[m_name]}", flush=True)
        del z, res
        gc.collect()

    return {"std_metrics": std_metrics, "atlas_s5b": atlas_s5b, "m2_atlas_space_program": m2_atlas}


def main():
    m4 = run_m4_wilcoxon()
    m3 = run_m3_matched_wplus()
    b3_m2 = run_b3_and_m2()
    OUT.write_text(json.dumps({"m4_wilcoxon": m4, "m3_matched_wplus": m3, "b3_and_m2": b3_m2}, indent=2))
    print(f"\nSaved {OUT}", flush=True)


if __name__ == "__main__":
    main()
