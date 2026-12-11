"""Full multi-stage Pijuan-Sala mouse gastrulation atlas benchmark (89,267 cells,
E6.5-E8.5, 34 cell types, 3 sequencing batches) with PathVelo v0.11.0.

Zero per-dataset hyperparameter tuning: runs unmodified PathVelo v0.11.0
defaults (shared u+s norm, n_neighbors=30, Convex1S r=0.10, antisymmetric
psi_ij, primal program_projection='pinv', general_panel.gmt; batch_size=1024
for atlas throughput, 3 full independent seeds per mode).

Compares:
  1. Pooled (batch_key=None) + structure-matched mask_shuffled control
  2. Within-batch calibrated (batch_key='sequencing.batch')

Evaluates:
  - Exact wall-clock timing of preprocess, training, and velocity graph on 89k cells
  - 31 pre-registered multi-lineage transitions across all 3 germ layers
  - Continuous non-label ground truth: real embryonic stage (E6.5 -> E8.5)
  - Per-sequencing-batch breakdown (Batch 1, Batch 2, Batch 3)
  - High-res seed-0 stream plots (published Pijuan-Sala colours + embryonic stage)
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
from benchmarks.common.paths import BENCH_ROOT as _BENCH_ROOT, SCRATCH_DIR as _SCRATCH_DIR  # noqa: E402

import gc
import itertools
import json
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scanpy as sc
import scvelo as scv
import torch

import pathvelo as pv

warnings.filterwarnings("ignore")

ROOT = _BENCH_ROOT
RAW = ROOT / "data/data/Gastrulation/gastrulation.h5ad"
GMT = ROOT / "gene_sets/general_panel.gmt"
SCRATCH = _SCRATCH_DIR
DEV = "cuda" if torch.cuda.is_available() else "cpu"

# Pre-registered canonical Pijuan-Sala et al. (2019) multi-lineage transitions
# spanning epiblast, primitive streak, endoderm/gut, mesoderm/cardiac,
# haematoendothelial/blood/erythroid, and neuroectoderm/brain/spinal cord/neural crest.
CANONICAL_TRANS = [
    # Core gastrulation & germ layer emergence
    ("Epiblast", "Primitive Streak"),
    ("Epiblast", "Rostral neurectoderm"),
    ("Epiblast", "Surface ectoderm"),
    ("Epiblast", "Caudal epiblast"),
    ("Primitive Streak", "Anterior Primitive Streak"),
    ("Primitive Streak", "Nascent mesoderm"),
    # Endoderm & axial mesoderm
    ("Anterior Primitive Streak", "Def. endoderm"),
    ("Anterior Primitive Streak", "Notochord"),
    ("Def. endoderm", "Gut"),
    # Mesoderm & cardiac
    ("Nascent mesoderm", "Mixed mesoderm"),
    ("Mixed mesoderm", "Intermediate mesoderm"),
    ("Mixed mesoderm", "ExE mesoderm"),
    ("Mixed mesoderm", "Pharyngeal mesoderm"),
    ("Mixed mesoderm", "Paraxial mesoderm"),
    ("Paraxial mesoderm", "Somitic mesoderm"),
    ("Pharyngeal mesoderm", "Cardiomyocytes"),
    ("ExE mesoderm", "Allantois"),
    ("ExE mesoderm", "Mesenchyme"),
    # Haematoendothelial, endothelium & erythroid
    ("Mixed mesoderm", "Haematoendothelial progenitors"),
    ("Haematoendothelial progenitors", "Endothelium"),
    ("Haematoendothelial progenitors", "Blood progenitors 1"),
    ("Blood progenitors 1", "Blood progenitors 2"),
    ("Blood progenitors 2", "Erythroid1"),
    ("Erythroid1", "Erythroid2"),
    ("Erythroid2", "Erythroid3"),
    # Neuroectoderm, brain, spinal cord & neural crest
    ("Rostral neurectoderm", "Forebrain/Midbrain/Hindbrain"),
    ("Forebrain/Midbrain/Hindbrain", "Neural crest"),
    ("Caudal epiblast", "NMP"),
    ("Caudal epiblast", "Caudal neurectoderm"),
    ("NMP", "Spinal cord"),
    ("NMP", "Somitic mesoderm"),
]


def unweighted_prog_baseline(ad: sc.AnnData) -> tuple[np.ndarray, np.ndarray]:
    mask = np.asarray(ad.varm["mask"], np.float32)
    counts = np.maximum(mask.sum(0), 1.0)
    tot = np.asarray(ad.layers["Mu"], np.float32) + np.asarray(ad.layers["Ms"], np.float32)
    gs = np.maximum(tot.std(0), 1e-6)
    vs = np.asarray(ad.layers["velocity"], np.float32)
    vu = np.asarray(ad.layers["velocity_u"], np.float32)
    return ((tot / gs) @ mask) / counts, (((vu + vs) / gs) @ mask) / counts


def compute_alt_projections(model: pv.PathVelo, out: dict[str, np.ndarray]):
    u = np.asarray(model.adata.layers["Mu"], np.float32)
    s = np.asarray(model.adata.layers["Ms"], np.float32)
    v_tot = (out["velocity_u"] + out["velocity"]).astype(np.float32)
    x_tot = (u + s).astype(np.float32)
    jvp_chunks, dual_chunks = [], []
    with torch.no_grad():
        for start in range(0, len(u), 2048):
            stop = start + 2048
            vt = torch.from_numpy(v_tot[start:stop]).to(model.device)
            xt = torch.from_numpy(x_tot[start:stop]).to(model.device)
            jvp_chunks.append(model.module.project_to_programs(vt, x=xt, method="jvp").cpu())
            dual_chunks.append(model.module.project_to_programs(vt, method="dual").cpu())
    return torch.cat(jvp_chunks).numpy(), torch.cat(dual_chunks).numpy()


def eval_continuous_stage(ad: sc.AnnData) -> dict[str, float]:
    """Continuous non-label ground truth: alignment with real embryonic stage (E6.5 -> E8.5)."""
    stage = ad.obs["stage"].astype(str).str.replace("E", "", regex=False).to_numpy(float)
    nb = np.asarray(ad.obsm["knn_indices"])[:, :10]
    res = {}
    for space, state_m, vel_m in (
        ("gene", np.asarray(ad.layers["Ms"], np.float32), np.asarray(ad.layers["velocity"], np.float32)),
        ("pinv", np.asarray(ad.obsm["X_pathvelo"], np.float32), np.asarray(ad.obsm["velocity_gp"], np.float32)),
        ("jvp", np.asarray(ad.obsm["X_pathvelo"], np.float32), np.asarray(ad.obsm["velocity_gp_jvp"], np.float32)),
    ):
        # Chunked to keep peak RAM low on 89k cells
        scores = np.empty(ad.n_obs, dtype=np.float32)
        has_dt = np.zeros(ad.n_obs, dtype=bool)
        for start in range(0, ad.n_obs, 4096):
            stop = min(ad.n_obs, start + 4096)
            nb_c = nb[start:stop]
            dt = stage[nb_c] - stage[start:stop, None]
            nz = dt != 0
            has_dt[start:stop] = nz.any(1)
            diff = state_m[nb_c] - state_m[start:stop, None, :]
            v = vel_m[start:stop, None, :]
            cos = (diff * v).sum(-1) / (
                np.linalg.norm(diff, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-12
            )
            scores[start:stop] = (cos * np.sign(dt)).sum(1) / np.maximum(nz.sum(1), 1)
        res[f"{space}_stage_pct_fwd"] = float(100.0 * (scores[has_dt] > 0).mean())
        res[f"{space}_stage_mean"] = float(scores[has_dt].mean())
        res["n_stage_boundary_cells"] = int(has_dt.sum())
    return res


def filter_present_transitions(ad: sc.AnnData, key: str, transitions: list[tuple[str, str]], min_cells: int = 20):
    lab = ad.obs[key].astype(str).to_numpy()
    nb = np.asarray(ad.obsm["knn_indices"])[:, :10]
    kept = []
    for a, b in transitions:
        ia = np.flatnonzero(lab == a)
        if len(ia) == 0:
            continue
        if int((lab[nb[ia]] == b).any(1).sum()) >= min_cells:
            kept.append((a, b))
    return kept


def run_mode(batch_key: str | None, *, seeds: int = 3, run_shuffled: bool = False):
    label = f"gastrulation_atlas[batch={batch_key}]" if batch_key else "gastrulation_atlas[pooled]"
    print(f"\n==================== {label} ====================", flush=True)
    t_load0 = time.time()
    ad = sc.read_h5ad(RAW)
    ad.var_names_make_unique()
    saved_umap = (
        ad.obsm["X_umap"].copy()
        if "X_umap" in ad.obsm
        else np.column_stack([ad.obs["umapX"].to_numpy(float), ad.obs["umapY"].to_numpy(float)]).astype(np.float32)
    )
    t_load = time.time() - t_load0

    t_pp0 = time.time()
    pv.pp.preprocess(ad, GMT, n_top_genes=2000, n_pcs=100, batch_key=batch_key)
    ad.obsm["X_umap"] = saved_umap
    t_pp = time.time() - t_pp0
    gc.collect()

    n_prog = ad.varm["mask"].shape[1]
    T = filter_present_transitions(ad, "celltype", CANONICAL_TRANS, min_cells=20)
    q_min = pv.pp.splicing_signal_quality(ad, batch_key=batch_key)
    print(
        f"  N={ad.n_obs}, G={ad.n_vars}, K={n_prog}, {len(T)}/{len(CANONICAL_TRANS)} trans | "
        f"load={t_load:.1f}s, preprocess={t_pp:.1f}s | q_min med={np.median(q_min):.3f} (>0.1: {100*(q_min>0.1).mean():.1f}%)",
        flush=True,
    )

    ng_l, np_pinv_l, np_jvp_l, np_dual_l, nb_l, r2_l, st_l = [], [], [], [], [], [], []
    fo_l, fp_pinv_l, fp_jvp_l = [], [], []
    s_np = np.asarray(ad.layers["Ms"], np.float32)
    ss_np = np.maximum(s_np.std(0), 1e-6)
    tot_np = np.asarray(ad.layers["Mu"], np.float32) + s_np
    tot_var = np.maximum(tot_np.var(0), 1e-12)
    seed0_pack = None
    fit_times = []

    # Subsample 20k indices deterministically for cross-seed cosine agreement (fast & exact)
    rng_ag = np.random.default_rng(42)
    ag_idx = np.sort(rng_ag.choice(ad.n_obs, min(20000, ad.n_obs), replace=False))

    for seed in range(seeds):
        t_f0 = time.time()
        m = pv.PathVelo(ad, batch_key=batch_key, seed=seed, device=DEV)
        m.fit(batch_size=1024, seed=seed)
        t_fit = time.time() - t_f0
        fit_times.append(t_fit)
        out = m.get_outputs(batch_size=4096)
        v_jvp, v_dual = compute_alt_projections(m, out)

        ad.layers["velocity"] = out["velocity"]
        ad.layers["velocity_u"] = out["velocity_u"]
        ad.obsm["X_pathvelo"] = out["latent"]
        ad.obsm["velocity_gp"] = out["velocity_gp"]
        ad.obsm["velocity_gp_jvp"] = v_jvp
        ad.obsm["velocity_gp_dual"] = v_dual

        r2 = 1.0 - ((out["reconstruction"] - tot_np) ** 2).mean(0) / tot_var
        r2_l.append(float(np.median(r2)))
        fo_l.append(out["velocity"][ag_idx] / ss_np)
        fp_pinv_l.append(out["velocity_gp"][ag_idx])
        fp_jvp_l.append(v_jvp[ag_idx])

        ng_l.append(pv.metrics.cross_boundary_correctness(ad, "celltype", T)["net"].to_numpy())
        np_pinv_l.append(
            pv.metrics.cross_boundary_correctness(
                ad, "celltype", T, state="X_pathvelo", velocity="velocity_gp"
            )["net"].to_numpy()
        )
        np_jvp_l.append(
            pv.metrics.cross_boundary_correctness(
                ad, "celltype", T, state="X_pathvelo", velocity="velocity_gp_jvp"
            )["net"].to_numpy()
        )
        np_dual_l.append(
            pv.metrics.cross_boundary_correctness(
                ad, "celltype", T, state="X_pathvelo", velocity="velocity_gp_dual"
            )["net"].to_numpy()
        )
        z_avg, v_avg = unweighted_prog_baseline(ad)
        ad.obsm["X_avg"] = z_avg
        ad.obsm["V_avg"] = v_avg
        nb_l.append(
            pv.metrics.cross_boundary_correctness(
                ad, "celltype", T, state="X_avg", velocity="V_avg"
            )["net"].to_numpy()
        )
        st = eval_continuous_stage(ad)
        st_l.append(st)
        print(
            f"  seed {seed} ({t_fit:.1f}s): gene={ng_l[-1].mean():+.3f} pinv={np_pinv_l[-1].mean():+.3f} "
            f"jvp={np_jvp_l[-1].mean():+.3f} dual={np_dual_l[-1].mean():+.3f} avg={nb_l[-1].mean():+.3f} "
            f"| R2={r2_l[-1]:.3f} | stage% g={st['gene_stage_pct_fwd']:.1f}% p={st['pinv_stage_pct_fwd']:.1f}% j={st['jvp_stage_pct_fwd']:.1f}%",
            flush=True,
        )

        if seed == 0:
            # Save lightweight copy for seed-0 stream plotting & per-batch breakdown
            seed0_pack = {
                "obs": ad.obs[["celltype", "stage", "sequencing.batch", "colour"]].copy(),
                "X_umap": ad.obsm["X_umap"].copy(),
                "X_pca": ad.obsm["X_pca"].copy(),
                "connectivities": ad.obsp["connectivities"].copy(),
                "distances": ad.obsp["distances"].copy(),
                "neighbors": dict(ad.uns["neighbors"]),
                "Ms": s_np.copy(),
                "velocity": out["velocity"].copy(),
                "X_pathvelo": out["latent"].copy(),
                "velocity_gp": out["velocity_gp"].copy(),
            }
        del m, out, v_jvp, v_dual, z_avg, v_avg
        torch.cuda.empty_cache()
        gc.collect()

    r2_sh, sh_pnet = None, None
    if run_shuffled:
        pv.pp.shuffle_gene_programs(ad, seed=0)
        m_sh = pv.PathVelo(ad, mask_key="mask_shuffled", batch_key=batch_key, seed=0, device=DEV)
        m_sh.fit(batch_size=1024, seed=0)
        out_sh = m_sh.get_outputs(batch_size=4096)
        r2_sh = float(np.median(1.0 - ((out_sh["reconstruction"] - tot_np) ** 2).mean(0) / tot_var))
        ad.obsm["X_pathvelo"] = out_sh["latent"]
        ad.obsm["velocity_gp"] = out_sh["velocity_gp"]
        sh_pnet = float(
            pv.metrics.cross_boundary_correctness(
                ad, "celltype", T, state="X_pathvelo", velocity="velocity_gp"
            )["net"].mean()
        )
        print(f"  shuffled control: R2={r2_sh:.3f} (vs real {np.mean(r2_l):.3f}), shuf_pnet={sh_pnet:+.3f}", flush=True)
        del m_sh, out_sh
        torch.cuda.empty_cache()
        gc.collect()

    def _tally(arr_list):
        a = np.array(arr_list)
        return (
            int((a > 0.02).all(0).sum()),
            int((a < -0.02).all(0).sum()),
            float(a.mean()),
            float((a.max(0) - a.min(0)).max()),
            a.mean(0),
        )

    gf, gb, gm, gs, g_tr = _tally(ng_l)
    pf, pb, pm, ps, p_tr = _tally(np_pinv_l)
    jf, jb, jm, js, j_tr = _tally(np_jvp_l)
    df, db, dm, _, _ = _tally(np_dual_l)
    bf, bb, bm, _, _ = _tally(nb_l)

    def _ag(vecs):
        return float(
            np.mean(
                [
                    np.median(
                        (vecs[i] * vecs[j]).sum(1)
                        / (np.linalg.norm(vecs[i], axis=1) * np.linalg.norm(vecs[j], axis=1) + 1e-12)
                    )
                    for i, j in itertools.combinations(range(seeds), 2)
                ]
            )
        )

    ga, pa_pinv, pa_jvp = _ag(fo_l), _ag(fp_pinv_l), _ag(fp_jvp_l)
    stage_summary = {
        k: round(float(np.mean([d[k] for d in st_l])), 3)
        for k in st_l[0]
    }
    print(
        f"  SUMMARY ({len(T)} trans): GENE {gf}/{len(T)}({gb}b) {gm:+.3f} (spr {gs:.2f}) | "
        f"PINV {pf}/{len(T)}({pb}b) {pm:+.3f} (spr {ps:.2f}) | JVP {jf}/{len(T)}({jb}b) {jm:+.3f} | "
        f"DUAL {df}/{len(T)}({db}b) {dm:+.3f} | AVG {bf}/{len(T)}({bb}b) {bm:+.3f}",
        flush=True,
    )
    print(
        f"  R2={np.mean(r2_l):.3f} | ag g={ga:.3f} pinv={pa_pinv:.3f} jvp={pa_jvp:.3f} | "
        f"stage% g={stage_summary['gene_stage_pct_fwd']:.1f}% ({stage_summary['gene_stage_mean']:+.3f}) "
        f"pinv={stage_summary['pinv_stage_pct_fwd']:.1f}% ({stage_summary['pinv_stage_mean']:+.3f}) "
        f"jvp={stage_summary['jvp_stage_pct_fwd']:.1f}% ({stage_summary['jvp_stage_mean']:+.3f})",
        flush=True,
    )
    print("  Per-transition (gene | pinv | jvp):", flush=True)
    for (a, b), vg, vp, vj in zip(T, g_tr, p_tr, j_tr):
        print(f"    {a:<30} -> {b:<28}: g={vg:+.3f}  p={vp:+.3f}  j={vj:+.3f}", flush=True)

    # Per-sequencing-batch breakdown on seed 0
    per_batch = {}
    batches = seed0_pack["obs"]["sequencing.batch"].astype(str).to_numpy()
    for b_id in sorted(np.unique(batches)):
        mask_b = batches == b_id
        sub = sc.AnnData(
            X=seed0_pack["Ms"][mask_b],
            obs=seed0_pack["obs"].iloc[mask_b].copy(),
        )
        sub.layers["Ms"] = seed0_pack["Ms"][mask_b]
        sub.layers["velocity"] = seed0_pack["velocity"][mask_b]
        sub.obsm["X_pathvelo"] = seed0_pack["X_pathvelo"][mask_b]
        sub.obsm["velocity_gp"] = seed0_pack["velocity_gp"][mask_b]
        sub.obsm["X_pca"] = seed0_pack["X_pca"][mask_b]
        pv.pp.neighbor_graph(sub, n_neighbors=30, n_pcs=min(100, sub.obsm["X_pca"].shape[1]))
        pv.pp.knn_indices(sub, k=20)
        tb = filter_present_transitions(sub, "celltype", T, min_cells=15)
        if tb:
            cg = pv.metrics.cross_boundary_correctness(sub, "celltype", tb)["net"].to_numpy()
            cp = pv.metrics.cross_boundary_correctness(
                sub, "celltype", tb, state="X_pathvelo", velocity="velocity_gp"
            )["net"].to_numpy()
            per_batch[b_id] = {
                "n": int(sub.n_obs),
                "n_trans": len(tb),
                "gene_fwd": int((cg > 0.02).sum()),
                "gene_bwd": int((cg < -0.02).sum()),
                "gene_mean": round(float(cg.mean()), 3),
                "pinv_fwd": int((cp > 0.02).sum()),
                "pinv_bwd": int((cp < -0.02).sum()),
                "pinv_mean": round(float(cp.mean()), 3),
            }
            print(
                f"  Batch {b_id} (n={sub.n_obs}, {len(tb)} trans): "
                f"gene {per_batch[b_id]['gene_fwd']}/{len(tb)}({per_batch[b_id]['gene_bwd']}b) {cg.mean():+.3f} | "
                f"pinv {per_batch[b_id]['pinv_fwd']}/{len(tb)}({per_batch[b_id]['pinv_bwd']}b) {cp.mean():+.3f}",
                flush=True,
            )
        del sub
        gc.collect()

    rec = {
        "label": label,
        "batch_key": batch_key,
        "n_obs": int(ad.n_obs),
        "n_vars": int(ad.n_vars),
        "n_prog": int(n_prog),
        "n_trans": len(T),
        "timing_sec": {
            "load": round(t_load, 1),
            "preprocess": round(t_pp, 1),
            "fit_mean": round(float(np.mean(fit_times)), 1),
        },
        "q_min_med": float(np.median(q_min)),
        "r2_real": float(np.mean(r2_l)),
        "r2_shuffled": r2_sh,
        "shuf_prog_mean": sh_pnet,
        "gene_fwd": gf, "gene_bwd": gb, "gene_mean": gm, "gene_spr": gs,
        "prog_fwd": pf, "prog_bwd": pb, "prog_mean": pm, "prog_spr": ps,
        "jvp_fwd": jf, "jvp_bwd": jb, "jvp_mean": jm, "jvp_spr": js,
        "dual_fwd": df, "dual_bwd": db, "dual_mean": dm,
        "avgbase_fwd": bf, "avgbase_bwd": bb, "avgbase_mean": bm,
        "seed_ag_gene": ga, "seed_ag_prog": pa_pinv, "seed_ag_jvp": pa_jvp,
        "stage_continuous": stage_summary,
        "per_trans_gene": {f"{a}->{b}": round(float(v), 3) for (a, b), v in zip(T, g_tr)},
        "per_trans_prog": {f"{a}->{b}": round(float(v), 3) for (a, b), v in zip(T, p_tr)},
        "per_trans_jvp": {f"{a}->{b}": round(float(v), 3) for (a, b), v in zip(T, j_tr)},
        "per_batch_seed0": per_batch,
    }
    del ad, s_np, tot_np
    gc.collect()
    return rec, seed0_pack


def render_atlas_streams(pack_pool: dict, pack_bat: dict) -> None:
    print("\nRendering 89k-cell atlas stream plots (n_jobs=16)...", flush=True)
    t0 = time.time()
    # Build published Pijuan-Sala celltype palette directly from obs['colour']
    df_col = pack_pool["obs"][["celltype", "colour"]].drop_duplicates("celltype")
    pal = {str(ct): (c if str(c).startswith("#") else f"#{c}") for ct, c in zip(df_col["celltype"], df_col["colour"])}

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 11.2))
    for col, (ttl, pk) in enumerate([
        ("Full Gastrulation Atlas (N=89,267, pooled)", pack_pool),
        ("Full Gastrulation Atlas (batch_key='sequencing.batch')", pack_bat),
    ]):
        obs = pk["obs"].copy()
        obs["celltype"] = obs["celltype"].astype("category")
        cats = list(obs["celltype"].cat.categories)
        ct_colors = [pal.get(str(c), "#888888") for c in cats]

        # Top row: Gene velocity (colored by published Pijuan-Sala celltype palette)
        ad_g = sc.AnnData(X=pk["Ms"], obs=obs)
        ad_g.layers["Ms"] = pk["Ms"]
        ad_g.layers["velocity"] = pk["velocity"]
        ad_g.obsm["X_umap"] = pk["X_umap"]
        ad_g.obsp["connectivities"] = pk["connectivities"]
        ad_g.obsp["distances"] = pk["distances"]
        ad_g.uns["neighbors"] = pk["neighbors"]
        ad_g.uns["celltype_colors"] = ct_colors
        t_vg = time.time()
        scv.tl.velocity_graph(ad_g, vkey="velocity", xkey="Ms", n_jobs=16)
        print(f"  {ttl} gene velocity_graph: {time.time() - t_vg:.1f}s", flush=True)
        scv.pl.velocity_embedding_stream(
            ad_g, basis="umap", color="celltype", vkey="velocity", ax=axes[0, col],
            show=False, legend_loc="on data", legend_fontsize=5.5,
            title=f"{ttl}\nGene velocity (34 cell types)", fontsize=9.5, density=1.4, size=6,
        )
        del ad_g
        gc.collect()

        # Bottom row: Program velocity (pinv), colored by embryonic stage E6.5 -> E8.5
        ad_p = sc.AnnData(X=pk["X_pathvelo"], obs=obs)
        ad_p.layers["Ms"] = pk["X_pathvelo"]
        ad_p.layers["velocity"] = pk["velocity_gp"]
        ad_p.obsm["X_umap"] = pk["X_umap"]
        ad_p.obsp["connectivities"] = pk["connectivities"]
        ad_p.obsp["distances"] = pk["distances"]
        ad_p.uns["neighbors"] = pk["neighbors"]
        t_vp = time.time()
        scv.tl.velocity_graph(ad_p, vkey="velocity", xkey="Ms", n_jobs=16)
        print(f"  {ttl} prog velocity_graph: {time.time() - t_vp:.1f}s", flush=True)
        scv.pl.velocity_embedding_stream(
            ad_p, basis="umap", color="stage", vkey="velocity", ax=axes[1, col],
            show=False, legend_loc="right margin" if col == 1 else "none", legend_fontsize=7,
            title=f"{ttl}\nProgram velocity (pinv, colored by embryonic stage E6.5-E8.5)", fontsize=9.2, density=1.4, size=6,
        )
        del ad_p
        gc.collect()

    fig.suptitle(
        "Full Mouse Gastrulation Atlas (Pijuan-Sala et al., N = 89,267, E6.5-E8.5, 3 Sequencing Batches): PathVelo v0.11.0",
        fontsize=12.0,
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_p = ROOT / "figures/v011_streams_gastrulation_atlas.png"
    fig.savefig(out_p, dpi=160)
    plt.close(fig)
    print(f"Saved atlas stream plot: {out_p} (total render {time.time() - t0:.1f}s)", flush=True)


def main() -> None:
    print(f"=== FULL MOUSE GASTRULATION ATLAS (N=89,267) LINEAGEVI v{pv.__version__} ({DEV}) ===", flush=True)
    r_pool, pk_pool = run_mode(None, seeds=3, run_shuffled=True)
    r_bat, pk_bat = run_mode("sequencing.batch", seeds=3, run_shuffled=False)

    out_json = ROOT / "results/v011_gastrulation_atlas_summary.json"
    out_json.write_text(json.dumps([r_pool, r_bat], indent=2))
    print(f"\nSaved JSON: {out_json}", flush=True)

    render_atlas_streams(pk_pool, pk_bat)


if __name__ == "__main__":
    main()
