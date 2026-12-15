"""Pathway-Level In-Silico Perturbation Biology Showcase (Non-RegVelo, Zero External GRN).

Tests PathVelo's unique pathway-level perturbation API (`model.perturb_programs` with
downward/upward quantile clamping) on two classic multi-branching developmental systems:
  1. Mouse Pancreas Endocrinogenesis (Pre-endocrine & Ngn3 progenitors -> Alpha/Beta/Delta/Epsilon)
  2. Human CD34+ Bone Marrow Hematopoiesis (HSC_2 & Precursors -> Ery_2/Mono_2/DCs/CLP)

For every pathway perturbation (plus an unrelated negative-control pathway), computes:
  - Exact native velocity-tilted Markov absorption fate probabilities F = (I - Q)^{-1} R
    using the identical cosine-tilted transition kernel as `pv.tl.pseudotime` (zero CellRank
    dependency!), reporting mean fate-probability shifts Delta P(fate) on multipotent progenitors.
  - Cross-pathway downstream velocity shifts (strictly EXCLUDING the clamped program itself)
    and top shifted non-member / downstream genes, verifying genuine manifold-learned propagation
    through the kinetic rate network f(z) -> (alpha, beta, gamma).

Output:
  - results/perturb_biology_showcase_1seed.json (single-seed exploratory run; the 5-seed
    publication table results/perturb_biology_showcase.json is written by pancreas_68gp_null.py)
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
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

import pathvelo as pv

from benchmarks.common.eval_common import load_raw_stage1

warnings.filterwarnings("ignore")

ROOT = _BENCH_ROOT
OUT = ROOT / "results/perturb_biology_showcase_1seed.json"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _build_markov_kernel(X: np.ndarray, V: np.ndarray, knn: np.ndarray, scale: float = 5.0) -> sp.csr_matrix:
    """85% softmax-cosine (beta=5) + 15% uniform kNN velocity-tilted Markov kernel."""
    N, k = knn.shape
    Xv = np.asarray(X, np.float32)
    Vv = np.asarray(V, np.float32)
    # Standardize per dimension so all pathways contribute comparably
    std = np.maximum(Xv.std(axis=0, keepdims=True), 1e-6)
    Xs = Xv / std
    Vs = Vv / std

    rows = np.repeat(np.arange(N, dtype=np.int64), k)
    cols = knn.ravel().astype(np.int64)
    diff = Xs[cols] - Xs[rows]
    dn = np.maximum(np.linalg.norm(diff, axis=1), 1e-12)
    vn = np.maximum(np.linalg.norm(Vs[rows], axis=1), 1e-12)
    cos = (diff * Vs[rows]).sum(axis=1) / (dn * vn)
    cos = np.clip(cos, -1.0, 1.0)

    # Softmax over outgoing neighbors (pure velocity-tilted transition kernel)
    logits = (scale * cos).reshape(N, k)
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)

    # Blend 85% velocity kernel + 15% uniform kNN connectivity for guaranteed ergodicity
    probs = 0.85 * probs + 0.15 / float(k)
    return sp.csr_matrix((probs.ravel(), (rows, cols)), shape=(N, N), dtype=np.float64)


def _absorption_fate_probs(
    T: sp.csr_matrix, labels: np.ndarray, terminal_clusters: list[str], pt: np.ndarray, n_abs_per_fate: int = 35
) -> dict[str, np.ndarray]:
    """Exact absorbing Markov chain fate probabilities F = (I - Q)^{-1} R."""
    N = T.shape[0]
    abs_indices: list[int] = []
    abs_fate: list[int] = []
    for f_idx, cl in enumerate(terminal_clusters):
        idx_cl = np.flatnonzero(labels == cl)
        # Pick the most mature cells (highest baseline pseudotime) inside each terminal cluster
        n_pick = min(n_abs_per_fate, max(10, len(idx_cl) // 2))
        top_cl = idx_cl[np.argsort(-pt[idx_cl])[:n_pick]]
        abs_indices.extend(top_cl.tolist())
        abs_fate.extend([f_idx] * len(top_cl))

    abs_mask = np.zeros(N, dtype=bool)
    abs_mask[abs_indices] = True
    trans_idx = np.flatnonzero(~abs_mask)
    n_t = len(trans_idx)
    n_f = len(terminal_clusters)

    # Map absorbing cells to fate one-hot matrix B (N_abs x n_f)
    abs_arr = np.array(abs_indices, dtype=np.int64)
    B = np.zeros((len(abs_arr), n_f), dtype=np.float64)
    for r_i, f_i in enumerate(abs_fate):
        B[r_i, f_i] = 1.0

    Q = T[trans_idx][:, trans_idx].tocsc()
    R_raw = T[trans_idx][:, abs_arr].tocsr()
    R = R_raw @ B  # (n_t, n_f)

    I_minus_Q = sp.eye(n_t, format="csc") - Q
    # Solve (I - Q) F_t = R cleanly via sparse LU
    lu = spla.splu(I_minus_Q)
    F_t = np.column_stack([lu.solve(R[:, f]) for f in range(n_f)])
    F_t = np.clip(F_t, 0.0, 1.0)
    F_t /= np.maximum(F_t.sum(axis=1, keepdims=True), 1e-12)

    F = np.zeros((N, n_f), dtype=np.float64)
    F[trans_idx] = F_t
    F[abs_arr] = B
    return {cl: F[:, f_i] for f_i, cl in enumerate(terminal_clusters)}


def run_system(
    name: str,
    progenitor_clusters: list[str],
    terminal_clusters: list[str],
    perturb_specs: list[dict],
) -> dict:
    print(f"\n================ PATHWAY PERTURBATION BIOLOGY: {name} ================", flush=True)
    ds = load_raw_stage1(name)
    ad = ds["adata"].copy()
    pv.pp.preprocess(ad, ds["gmt"], batch_key=ds["batch_key"], n_unannotated=0)
    m = pv.PathVelo(ad, batch_key=ds["batch_key"], seed=0, device=DEV)
    m.fit(verbose=False)
    m.annotate()
    df_pt = pv.tl.pseudotime(ad, space="program")
    pt = df_pt["pathvelo_pseudotime"].to_numpy(float)

    X_gp = np.asarray(ad.obsm["X_pathvelo"], np.float32)
    V_gp = np.asarray(ad.obsm["velocity_gp"], np.float32)
    knn = np.asarray(ad.obsm["knn_indices"], np.int64)
    labels = ds["labels"]
    prog_mask = np.isin(labels, progenitor_clusters)

    T_base = _build_markov_kernel(X_gp, V_gp, knn, scale=5.0)
    F_base = _absorption_fate_probs(T_base, labels, terminal_clusters, pt)
    base_prog_fates = {cl: round(float(F_base[cl][prog_mask].mean()), 4) for cl in terminal_clusters}
    print(f"  Progenitors ({progenitor_clusters}, n={int(prog_mask.sum())}) baseline fates: {base_prog_fates}", flush=True)

    active_terms = list(m.program_names)
    out_perts = []
    for spec in perturb_specs:
        # Match program substrings cleanly
        subs = spec["substrings"]
        matched = [t for t in active_terms if any(s.lower() in t.lower() for s in subs)]
        if not matched:
            print(f"  [SKIP] {spec['label']}: no programs matched {subs}", flush=True)
            continue
        mode = spec["mode"]
        q = spec.get("quantile", 0.01)
        res = m.perturb_programs(matched, mode=mode, quantile=q)
        V_pert = np.asarray(res.after["velocity_gp"], np.float32)
        T_pert = _build_markov_kernel(X_gp, V_pert, knn, scale=5.0)
        F_pert = _absorption_fate_probs(T_pert, labels, terminal_clusters, pt)

        delta_fates = {
            cl: round(float(F_pert[cl][prog_mask].mean() - F_base[cl][prog_mask].mean()), 4)
            for cl in terminal_clusters
        }
        pert_fates = {cl: round(float(F_pert[cl][prog_mask].mean()), 4) for cl in terminal_clusters}

        # Top NON-CLAMPED downstream cross-pathway velocity shifts on progenitor cells!
        dv_prog = (res.after["velocity_gp"][prog_mask] - res.before["velocity_gp"][prog_mask]).mean(axis=0)
        non_clamped = [(active_terms[i], float(dv_prog[i])) for i in range(len(active_terms)) if active_terms[i] not in set(matched)]
        top_down_progs = sorted(non_clamped, key=lambda x: x[1])[:5]
        top_up_progs = sorted(non_clamped, key=lambda x: -x[1])[:5]

        # Top shifted genes in alpha-aware total velocity (vu + vs) on progenitor cells
        dv_gene = (res.after["velocity_total"][prog_mask] - res.before["velocity_total"][prog_mask]).mean(axis=0)
        # Check non-member genes of clamped pathways to prove cross-pathway gene propagation!
        clamped_idx = [active_terms.index(t) for t in matched]
        is_member = ad.varm["mask"][:, clamped_idx].sum(axis=1) > 0
        gene_names = list(m.var_names)
        non_mem_genes = [(gene_names[i], float(dv_gene[i])) for i in range(len(gene_names)) if not is_member[i]]
        top_down_genes = sorted(non_mem_genes, key=lambda x: x[1])[:6]
        top_up_genes = sorted(non_mem_genes, key=lambda x: -x[1])[:6]

        print(f"\n  [{spec['label']}] mode={mode} | matched={matched}", flush=True)
        print(f"    Delta P(fate) on progenitors: {delta_fates}", flush=True)
        print(f"    Top DOWN non-clamped pathways: {[(k, round(v, 3)) for k, v in top_down_progs[:4]]}", flush=True)
        print(f"    Top UP   non-clamped pathways: {[(k, round(v, 3)) for k, v in top_up_progs[:4]]}", flush=True)
        print(f"    Top DOWN non-member genes:     {[(k, round(v, 3)) for k, v in top_down_genes[:5]]}", flush=True)
        print(f"    Top UP   non-member genes:     {[(k, round(v, 3)) for k, v in top_up_genes[:5]]}", flush=True)

        out_perts.append(
            {
                "label": spec["label"],
                "mode": mode,
                "matched_programs": matched,
                "pert_prog_fates": pert_fates,
                "delta_prog_fates": delta_fates,
                "top_down_nonclamped_programs": [(k, round(v, 4)) for k, v in top_down_progs],
                "top_up_nonclamped_programs": [(k, round(v, 4)) for k, v in top_up_progs],
                "top_down_nonmember_genes": [(k, round(v, 4)) for k, v in top_down_genes],
                "top_up_nonmember_genes": [(k, round(v, 4)) for k, v in top_up_genes],
            }
        )

    return {
        "dataset": name,
        "progenitor_clusters": progenitor_clusters,
        "n_progenitors": int(prog_mask.sum()),
        "terminal_clusters": terminal_clusters,
        "base_prog_fates": base_prog_fates,
        "perturbations": out_perts,
    }


def main():
    res = {}
    res["pancreas"] = run_system(
        "pancreas",
        progenitor_clusters=["Ngn3 high EP", "Pre-endocrine"],
        terminal_clusters=["Alpha", "Beta", "Delta", "Epsilon"],
        perturb_specs=[
            {"label": "KO: Beta Cells", "substrings": ["Beta Cells"], "mode": "clamp_low"},
            {"label": "KO: Insulin Secretion", "substrings": ["Insulin secretion"], "mode": "clamp_low"},
            {"label": "KO: Alpha Cells", "substrings": ["Alpha Cells"], "mode": "clamp_low"},
            {"label": "KO: Delta Cells", "substrings": ["Delta Cells"], "mode": "clamp_low"},
            {"label": "OE: G2-M + E2F (Proliferation)", "substrings": ["G2-M Checkpoint", "E2F Targets"], "mode": "clamp_high"},
            {"label": "KO: Ductal Cells", "substrings": ["Ductal Cells"], "mode": "clamp_low"},
            {"label": "NegCtrl: Myogenesis / Bile Acid", "substrings": ["Myogenesis", "Bile Acid", "Coagulation", "Spermatogenesis"], "mode": "clamp_low"},
        ],
    )
    res["bonemarrow"] = run_system(
        "bonemarrow",
        progenitor_clusters=["HSC_2", "Precursors"],
        terminal_clusters=["Ery_2", "Mono_2", "DCs", "CLP"],
        perturb_specs=[
            {"label": "KO: Heme + Erythroid", "substrings": ["Heme Metabolism", "Erythroid", "Hemangioblast"], "mode": "clamp_low"},
            {"label": "KO: Monocytes + Macrophages", "substrings": ["Monocytes", "Macrophages"], "mode": "clamp_low"},
            {"label": "KO: Dendritic Cells", "substrings": ["Dendritic"], "mode": "clamp_low"},
            {"label": "OE: Heme Metabolism", "substrings": ["Heme Metabolism"], "mode": "clamp_high"},
            {"label": "NegCtrl: Pancreas / Spermatogenesis", "substrings": ["Spermatogenesis", "Pancreas Beta", "Bile Acid"], "mode": "clamp_low"},
        ],
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2))
    print(f"\nSaved {OUT}", flush=True)


if __name__ == "__main__":
    main()
