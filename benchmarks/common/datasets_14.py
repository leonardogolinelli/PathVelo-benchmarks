"""End-to-end validation of PathVelo v0.11.0 across ALL 14 datasets:
  - 4 development datasets (pancreas, erythroid_batch2, gastrulation_e75, bonemarrow)
  - 10 held-out datasets (forebrain, retina, hindbrain_pons, small_intestine,
    hematopoiesis, dentategyrus, scnt_neurons, fucci_rpe1, rpe_phase, pbmc68k_ctrl)
  - Plus multi-batch `batch_key` ablations on small_intestine (Bamfile),
    fucci_rpe1 (Condition_Id, exp_type), and gastrulation_e75 (sequencing.batch).

Zero per-dataset tuning: every dataset uses v0.11.0 defaults
(`n_neighbors=30`, `shared_normalization=True`, `decoder_signs="convex"`,
`program_projection="pinv"`, `degradation="cell"`, 3 full independent seeds).

On the exact same trained seeds, also evaluates `program_projection="jvp"` and
legacy `"dual"` alongside the unweighted gene-set average baseline (`AVG_BASE`)
and size/overlap-matched `mask_shuffled` control.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
from benchmarks.common.paths import BENCH_ROOT as _BENCH_ROOT, SCRATCH_DIR as _SCRATCH_DIR  # noqa: E402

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
import scipy.sparse as sp
import scvelo as scv
import torch
import torch.nn.functional as F

import pathvelo as pv

warnings.filterwarnings("ignore")

ROOT = _BENCH_ROOT
DATA = ROOT / "data"
HUANG = ROOT / "cache/huang"
GENESETS = ROOT / "gene_sets"
GMT_GEN = GENESETS / "general_panel.gmt"
GMT_PAN = GENESETS / "pancreas_panel.gmt"
SCRATCH = _SCRATCH_DIR
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def build_ensg_map() -> dict[str, str]:
    ad32 = sc.read_h5ad(
        HUANG / "32_human_retinal_pigment_epithelial_cell_with_phase.h5ad", backed="r"
    )
    var = ad32.var.copy()
    ad32.file.close()
    mapping = {}
    for sym, ensg in zip(var.index.astype(str), var["Accession"].astype(str)):
        base = ensg.split(".")[0]
        if base not in mapping:
            mapping[base] = sym
    return mapping


def restore_raw_counts_if_prenorm(ad: sc.AnnData) -> None:
    if "initial_size_spliced" not in ad.obs or "initial_size_unspliced" not in ad.obs:
        return
    for layer, col in (("spliced", "initial_size_spliced"), ("unspliced", "initial_size_unspliced")):
        mat = ad.layers[layer]
        sample = mat[:200].toarray() if sp.issparse(mat) else np.asarray(mat[:200])
        if np.allclose(sample, np.round(sample), atol=1e-3):
            continue
        init = ad.obs[col].to_numpy(np.float64)
        scale = (init / max(float(np.median(init)), 1e-8)).astype(np.float32)
        if sp.issparse(mat):
            rec = sp.diags(scale) @ mat.tocsr()
            rec.data = np.rint(rec.data).astype(np.float32)
            ad.layers[layer] = rec
        else:
            ad.layers[layer] = np.rint(np.asarray(mat, np.float32) * scale[:, None]).astype(
                np.float32
            )


def unweighted_prog_baseline(ad: sc.AnnData) -> tuple[np.ndarray, np.ndarray]:
    mask = np.asarray(ad.varm["mask"], np.float32)
    counts = np.maximum(mask.sum(0), 1.0)
    tot = np.asarray(ad.layers["Mu"], np.float32) + np.asarray(ad.layers["Ms"], np.float32)
    gs = np.maximum(tot.std(0), 1e-6)
    vs = np.asarray(ad.layers["velocity"], np.float32)
    vu = np.asarray(ad.layers["velocity_u"], np.float32)
    return ((tot / gs) @ mask) / counts, (((vu + vs) / gs) @ mask) / counts


def filter_present_transitions(
    ad: sc.AnnData, key: str, transitions: list[tuple[str, str]], min_cells: int = 10
):
    lab = ad.obs[key].astype(str).to_numpy()
    nb = np.asarray(ad.obsm["knn_indices"])
    kept = []
    for a, b in transitions:
        ia = np.flatnonzero(lab == a)
        if len(ia) == 0:
            continue
        if int((lab[nb[ia]] == b).any(1).sum()) >= min_cells:
            kept.append((a, b))
    return kept


def load_dataset(name: str, ensg_map: dict[str, str], batch_key: str | None = None):
    gmt = GMT_GEN
    if name == "pancreas":
        ad = sc.read_h5ad(DATA / "Pancreas/endocrinogenesis_day15.h5ad")
        gmt = GMT_PAN
        key = "clusters"
        T = [
            ("Ductal", "Ngn3 low EP"),
            ("Ngn3 low EP", "Ngn3 high EP"),
            ("Ngn3 high EP", "Pre-endocrine"),
            ("Pre-endocrine", "Alpha"),
            ("Pre-endocrine", "Beta"),
            ("Pre-endocrine", "Delta"),
            ("Pre-endocrine", "Epsilon"),
        ]
        kind, split = "lineage", "dev"
    elif name == "erythroid_batch2":
        ad = sc.read_h5ad(DATA / "data/Gastrulation/erythroid_lineage.h5ad")
        ad = ad[ad.obs["sequencing.batch"].astype(str) == "2"].copy()
        key = "celltype"
        T = [
            ("Blood progenitors 1", "Blood progenitors 2"),
            ("Blood progenitors 2", "Erythroid1"),
            ("Erythroid1", "Erythroid2"),
            ("Erythroid2", "Erythroid3"),
        ]
        kind, split = "lineage", "dev"
    elif name == "gastrulation_e75":
        ad = sc.read_h5ad(DATA / "data/Gastrulation/gastrulation_e75.h5ad")
        key = "celltype"
        T = [
            ("Epiblast", "Primitive Streak"),
            ("Primitive Streak", "Nascent mesoderm"),
            ("Epiblast", "Rostral neurectoderm"),
            ("Haematoendothelial progenitors", "Blood progenitors 1"),
            ("Blood progenitors 1", "Blood progenitors 2"),
        ]
        kind, split = "lineage", "dev"
    elif name == "bonemarrow":
        ad = sc.read_h5ad(DATA / "data/BoneMarrow/human_cd34_bone_marrow.h5ad")
        key = "clusters"
        T = None
        kind, split = "lineage", "dev"
    elif name == "forebrain":
        ad = sc.read_h5ad(HUANG / "7_human_Forebrain_with_celltype.h5ad")
        key = "cell_type"
        T = [
            ("Radial glia", "Neuroblast"),
            ("Neuroblast", "Immature neuron"),
            ("Immature neuron", "Neuron"),
        ]
        kind, split = "lineage", "heldout"
    elif name == "retina":
        ad = sc.read_h5ad(HUANG / "17_mouse_Retina_GSM3466902.h5ad")
        key = "cell_type"
        T = [
            ("Progenitor", "Neuroblast"),
            ("Neuroblast", "RGC"),
            ("Neuroblast", "AC/HC"),
            ("Neuroblast", "PR"),
        ]
        kind, split = "lineage", "heldout"
    elif name == "hindbrain_pons":
        ad = sc.read_h5ad(HUANG / "19_mouse_Hindbrain_pons_SRP135960.h5ad")
        key = "cell_type"
        T = [("OPCs", "COPs"), ("COPs", "NFOLs"), ("NFOLs", "MFOLs")]
        kind, split = "lineage", "heldout"
    elif name == "small_intestine":
        ad = sc.read_h5ad(HUANG / "6_mouse_SmallIntestinalEpithelium_GSE92332_addUmap.h5ad")
        key = "cell_type"
        T = [
            ("Stem", "TA.Early"),
            ("TA.Early", "Enterocyte.Progenitor.Early"),
            ("Enterocyte.Progenitor.Early", "Enterocyte.Progenitor.Late"),
            ("Enterocyte.Progenitor.Late", "Enterocyte.Immature.Proximal"),
            ("Enterocyte.Progenitor.Late", "Enterocyte.Immature.Distal"),
            ("Enterocyte.Immature.Proximal", "Enterocyte.Mature.Proximal"),
            ("Enterocyte.Immature.Distal", "Enterocyte.Mature.Distal"),
            ("Stem", "Goblet"),
            ("Stem", "Paneth"),
            ("Stem", "Endocrine"),
            ("Stem", "Tuft"),
        ]
        kind, split = "lineage", "heldout"
    elif name == "hematopoiesis":
        ad = sc.read_h5ad(HUANG / "41_mouse_hematopoiesis_GSE140802.h5ad")
        restore_raw_counts_if_prenorm(ad)
        key = "cell_type"
        T = [
            ("Undifferentiated", "Neutrophil"),
            ("Undifferentiated", "Neu-like-monocyte"),
            ("Undifferentiated", "DC-like-monocyte"),
            ("Undifferentiated", "Baso"),
            ("Undifferentiated", "Meg"),
            ("Undifferentiated", "Mast"),
            ("Undifferentiated", "Erythroid"),
        ]
        kind, split = "lineage", "heldout"
    elif name == "dentategyrus":
        try:
            ad = scv.datasets.dentategyrus(
                file_path=str(ROOT / "data/DentateGyrus/dentategyrus.h5ad")
            )
        except Exception:
            ad = sc.read_h5ad(HUANG / "42_mouse_DentateGyrus_GSE95753.h5ad")
            restore_raw_counts_if_prenorm(ad)
        key = "clusters" if "clusters" in ad.obs else "cell_type"
        T = [
            ("nIPC", "Neuroblast"),
            ("Neuroblast", "Granule immature"),
            ("Granule immature", "Granule mature"),
            ("Radial Glia-like", "Astrocytes"),
            ("OPC", "OL"),
        ]
        kind, split = "lineage", "heldout"
    elif name == "scnt_neurons":
        ad = sc.read_h5ad(HUANG / "18_mouse_NeuronGenesis_GSE141851.h5ad")
        key = "cell_type"
        T = [("0", "15"), ("15", "30"), ("30", "60"), ("60", "120")]
        kind, split = "timecourse", "heldout"
    elif name == "fucci_rpe1":
        ad = sc.read_h5ad(HUANG / "13_mouse_REP1-FUCCI_GSE128365_addUmap.h5ad")
        ad.var_names = [ensg_map.get(g.split(".")[0], g) for g in ad.var_names.astype(str)]
        ad.var_names_make_unique()
        pos = ad.obs["Cell_cycle_relativePos"].to_numpy(float)
        ad.obs["fucci_q"] = np.where(
            pos < 0.25, "Q1", np.where(pos < 0.50, "Q2", np.where(pos < 0.75, "Q3", "Q4"))
        )
        key = "fucci_q"
        T = [("Q1", "Q2"), ("Q2", "Q3"), ("Q3", "Q4"), ("Q4", "Q1")]
        kind, split = "cycle", "heldout"
    elif name == "rpe_phase":
        ad = sc.read_h5ad(HUANG / "32_human_retinal_pigment_epithelial_cell_with_phase.h5ad")
        key = "phase"
        T = [("G1", "S"), ("S", "G2M"), ("G2M", "G1")]
        kind, split = "cycle", "heldout"
    elif name == "pbmc68k_ctrl":
        ad = sc.read_h5ad(HUANG / "49_human_blood_SRP073767_addUmap.h5ad")
        rng = np.random.default_rng(0)
        keep = np.sort(rng.choice(ad.n_obs, 5000, replace=False))
        ad = ad[keep].copy()
        key = "cell_type"
        T = []
        kind, split = "control", "heldout"
    else:
        raise ValueError(name)

    ad.var_names_make_unique()
    saved_umap = None
    if "X_umap" in ad.obsm:
        saved_umap = ad.obsm["X_umap"].copy()
    elif "umapX" in ad.obs and "umapY" in ad.obs:
        saved_umap = np.column_stack(
            [ad.obs["umapX"].to_numpy(float), ad.obs["umapY"].to_numpy(float)]
        ).astype(np.float32)

    # Pure v0.11.0 defaults: n_neighbors=30, shared_normalization=True, k=20
    pv.pp.preprocess(ad, gmt, n_top_genes=2000, n_pcs=100, batch_key=batch_key)
    if saved_umap is not None:
        ad.obsm["X_umap"] = saved_umap
    elif "X_umap" not in ad.obsm:
        sc.tl.umap(ad)

    if T is None and name == "bonemarrow":
        lab = ad.obs[key].astype(str).to_numpy()
        nb10 = np.asarray(ad.obsm["knn_indices"])[:, :10]
        pt = ad.obs["palantir_pseudotime"].to_numpy(float)
        med = {c: float(np.median(pt[lab == c])) for c in np.unique(lab)}
        T = sorted(
            [
                (a, b)
                for a in med
                for b in med
                if a != b
                and med[b] - med[a] > 0.02
                and (lab[nb10[lab == a]] == b).any(1).sum() >= 30
            ],
            key=lambda ab: (med[ab[0]], med[ab[1]]),
        )
    return ad, key, T, kind, split


def eval_continuous_fucci(ad: sc.AnnData, vel_prog_key: str = "velocity_gp"):
    pos = ad.obs["Cell_cycle_relativePos"].to_numpy(float)
    theta = 2.0 * np.pi * pos
    nb = np.asarray(ad.obsm["knn_indices"])[:, :10]
    dth = np.arctan2(np.sin(theta[nb] - theta[:, None]), np.cos(theta[nb] - theta[:, None]))
    res = {}
    for space, state_m, vel_m in (
        (
            "gene",
            np.asarray(ad.layers["Ms"], np.float32),
            np.asarray(ad.layers["velocity"], np.float32),
        ),
        (
            "prog",
            np.asarray(ad.obsm["X_pathvelo"], np.float32),
            np.asarray(ad.obsm[vel_prog_key], np.float32),
        ),
    ):
        diff = state_m[nb] - state_m[:, None, :]
        cos = (diff * vel_m[:, None, :]).sum(-1) / (
            np.linalg.norm(diff, axis=-1) * np.linalg.norm(vel_m, axis=-1, keepdims=True) + 1e-12
        )
        score = (cos * np.sign(dth)).mean(1)
        res[f"{space}_circ_pct_fwd"] = float(100.0 * (score > 0).mean())
        res[f"{space}_circ_mean"] = float(score.mean())
    terms = list(ad.uns["terms"])
    leads = {}
    for target in ("HALLMARK_G2M_CHECKPOINT", "HALLMARK_E2F_TARGETS"):
        if target in terms:
            p = terms.index(target)
            act = ad.obsm["X_pathvelo"][:, p]
            vel = ad.obsm[vel_prog_key][:, p]
            c_a = np.mean(act * np.cos(theta)), np.mean(act * np.sin(theta))
            c_v = np.mean(vel * np.cos(theta)), np.mean(vel * np.sin(theta))
            phi_a = np.arctan2(c_a[1], c_a[0])
            phi_v = np.arctan2(c_v[1], c_v[0])
            leads[target] = round(
                float(np.degrees(np.arctan2(np.sin(phi_a - phi_v), np.cos(phi_a - phi_v)))), 1
            )
    res["program_phase_leads_deg"] = leads
    return res


def eval_continuous_time(ad: sc.AnnData):
    t = ad.obs["cell_type"].astype(float).to_numpy()
    nb = np.asarray(ad.obsm["knn_indices"])[:, :10]
    dt = t[nb] - t[:, None]
    has_dt = (dt != 0).any(1)
    res = {}
    for space, state_m, vel_m in (
        (
            "gene",
            np.asarray(ad.layers["Ms"], np.float32),
            np.asarray(ad.layers["velocity"], np.float32),
        ),
        (
            "prog",
            np.asarray(ad.obsm["X_pathvelo"], np.float32),
            np.asarray(ad.obsm["velocity_gp"], np.float32),
        ),
    ):
        diff = state_m[nb] - state_m[:, None, :]
        cos = (diff * vel_m[:, None, :]).sum(-1) / (
            np.linalg.norm(diff, axis=-1) * np.linalg.norm(vel_m, axis=-1, keepdims=True) + 1e-12
        )
        sc_t = (cos * np.sign(dt)).sum(1) / np.maximum((dt != 0).sum(1), 1)
        res[f"{space}_time_pct_fwd"] = float(100.0 * (sc_t[has_dt] > 0).mean())
        res[f"{space}_time_mean"] = float(sc_t[has_dt].mean())
    return res


def compute_alt_projections(model: pv.PathVelo, out: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Compute JVP and legacy dual program velocities on the exact same trained model."""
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


def run_case(
    name: str,
    ensg_map: dict[str, str],
    *,
    batch_key: str | None = None,
    seeds: int = 3,
    run_shuffled: bool = True,
):
    label = f"{name}[batch={batch_key}]" if batch_key else name
    t0 = time.time()
    ad, key, T_raw, kind, split = load_dataset(name, ensg_map, batch_key=batch_key)
    n_prog = ad.varm["mask"].shape[1]

    if kind == "control":
        lab = ad.obs[key].astype(str).to_numpy()
        nb = np.asarray(ad.obsm["knn_indices"])[:, :10]
        cats = sorted(np.unique(lab))
        T = [
            (a, b)
            for i, a in enumerate(cats)
            for b in cats[i + 1 :]
            if (lab[nb[lab == a]] == b).any(1).sum() >= 30
            and (lab[nb[lab == b]] == a).any(1).sum() >= 30
        ]
    elif name == "bonemarrow":
        T = T_raw
    else:
        T = filter_present_transitions(ad, key, T_raw, min_cells=10)

    print(
        f"\n==================== {label} ({split}/{kind}: N={ad.n_obs}, G={ad.n_vars}, K={n_prog}, {len(T)} trans) ====================",
        flush=True,
    )
    q_min = pv.pp.splicing_signal_quality(ad, batch_key=batch_key)
    print(f"  q_min median={np.median(q_min):.3f}, frac>0.1={100*(q_min>0.1).mean():.1f}%", flush=True)

    dpt = None
    if name == "pancreas":
        lab = ad.obs[key].astype(str).to_numpy()
        in_root = np.flatnonzero(lab == "Ductal")
        pcs = np.asarray(ad.obsm["X_pca"])[in_root]
        tmp = ad.copy()
        tmp.uns["iroot"] = int(in_root[np.argmin(((pcs - pcs.mean(0)) ** 2).sum(1))])
        sc.tl.diffmap(tmp)
        sc.tl.dpt(tmp)
        dpt = np.nan_to_num(tmp.obs["dpt_pseudotime"].to_numpy(float), nan=0.0, posinf=1.0)

    ng_l, np_pinv_l, np_jvp_l, np_dual_l, nb_l, r2_l = [], [], [], [], [], []
    fo_l, fp_pinv_l, fp_jvp_l = [], [], []
    cont_l, pan_clusters_l = [], []
    s_np = np.asarray(ad.layers["Ms"], np.float32)
    ss_np = np.maximum(s_np.std(0), 1e-6)
    tot_np = np.asarray(ad.layers["Mu"], np.float32) + s_np
    nb10 = np.asarray(ad.obsm["knn_indices"])[:, :10]
    seed0_ad = None

    for seed in range(seeds):
        ad_s = ad.copy()
        m = pv.PathVelo(ad_s, batch_key=batch_key, seed=seed, device=DEV)
        m.fit(seed=seed)
        m.annotate()
        out = m.get_outputs()
        v_jvp, v_dual = compute_alt_projections(m, out)
        ad_s.obsm["velocity_gp_jvp"] = v_jvp
        ad_s.obsm["velocity_gp_dual"] = v_dual

        r2 = 1.0 - ((out["reconstruction"] - tot_np) ** 2).mean(0) / np.maximum(
            tot_np.var(0), 1e-12
        )
        r2_l.append(float(np.median(r2)))
        fo_l.append(ad_s.layers["velocity"] / ss_np)
        fp_pinv_l.append(ad_s.obsm["velocity_gp"])
        fp_jvp_l.append(v_jvp)

        if T:
            ng_l.append(pv.metrics.cross_boundary_correctness(ad_s, key, T)["net"].to_numpy())
            np_pinv_l.append(
                pv.metrics.cross_boundary_correctness(
                    ad_s, key, T, state="X_pathvelo", velocity="velocity_gp"
                )["net"].to_numpy()
            )
            np_jvp_l.append(
                pv.metrics.cross_boundary_correctness(
                    ad_s, key, T, state="X_pathvelo", velocity="velocity_gp_jvp"
                )["net"].to_numpy()
            )
            np_dual_l.append(
                pv.metrics.cross_boundary_correctness(
                    ad_s, key, T, state="X_pathvelo", velocity="velocity_gp_dual"
                )["net"].to_numpy()
            )
            z_avg, v_avg = unweighted_prog_baseline(ad_s)
            ad_s.obsm["X_avg"] = z_avg
            ad_s.obsm["V_avg"] = v_avg
            nb_l.append(
                pv.metrics.cross_boundary_correctness(
                    ad_s, key, T, state="X_avg", velocity="V_avg"
                )["net"].to_numpy()
            )
        if name == "fucci_rpe1":
            cont_l.append(eval_continuous_fucci(ad_s))
        elif name == "scnt_neurons":
            cont_l.append(eval_continuous_time(ad_s))
        if dpt is not None:
            lab = ad_s.obs[key].astype(str).to_numpy()
            diff_s = torch.from_numpy(s_np)[nb10] - torch.from_numpy(s_np).unsqueeze(1)
            cos = F.cosine_similarity(
                diff_s, torch.from_numpy(ad_s.layers["velocity"]).unsqueeze(1), dim=-1
            )
            ddpt = torch.from_numpy(dpt.astype(np.float32))[nb10] - torch.from_numpy(
                dpt.astype(np.float32)
            ).unsqueeze(1)
            a_s = (cos * ddpt).mean(1).numpy()
            pan_clusters_l.append(
                {
                    c: float(100.0 * (a_s[lab == c] > 0).mean())
                    for c in ("Ngn3 high EP", "Pre-endocrine", "Alpha", "Beta", "Delta", "Epsilon")
                }
            )
        if seed == 0:
            seed0_ad = ad_s.copy()

    r2_sh, sh_pnet = None, None
    if run_shuffled:
        ad_sh = ad.copy()
        pv.pp.shuffle_gene_programs(ad_sh, seed=0)
        m_sh = pv.PathVelo(
            ad_sh, mask_key="mask_shuffled", batch_key=batch_key, seed=0, device=DEV
        )
        m_sh.fit(seed=0)
        out_sh = m_sh.get_outputs()
        r2_sh = float(
            np.median(
                1.0
                - ((out_sh["reconstruction"] - tot_np) ** 2).mean(0)
                / np.maximum(tot_np.var(0), 1e-12)
            )
        )
        if T:
            ad_sh.obsm["X_pathvelo"] = out_sh["latent"]
            ad_sh.obsm["velocity_gp"] = out_sh["velocity_gp"]
            sh_pnet = float(
                pv.metrics.cross_boundary_correctness(
                    ad_sh, key, T, state="X_pathvelo", velocity="velocity_gp"
                )["net"].mean()
            )

    def _ag(vecs):
        return float(
            np.mean(
                [
                    np.median(
                        (vecs[i] * vecs[j]).sum(1)
                        / (
                            np.linalg.norm(vecs[i], axis=1) * np.linalg.norm(vecs[j], axis=1)
                            + 1e-12
                        )
                    )
                    for i, j in itertools.combinations(range(seeds), 2)
                ]
            )
        )

    ga, pa_pinv, pa_jvp = _ag(fo_l), _ag(fp_pinv_l), _ag(fp_jvp_l)
    rec = {
        "label": label,
        "name": name,
        "batch_key": batch_key,
        "split": split,
        "kind": kind,
        "n_obs": int(ad.n_obs),
        "n_vars": int(ad.n_vars),
        "n_prog": int(n_prog),
        "n_trans": len(T),
        "r2_real": float(np.mean(r2_l)),
        "r2_shuffled": r2_sh,
        "seed_ag_gene": ga,
        "seed_ag_prog": pa_pinv,
        "seed_ag_jvp": pa_jvp,
        "q_min_med": float(np.median(q_min)),
    }

    if kind == "control":
        ng = np.array(ng_l)
        np_ = np.array(np_pinv_l)
        coh = float(pv.metrics.in_cluster_coherence(seed0_ad, key).mean())
        rec |= {
            "ctrl_gene_abs_net_mean": float(np.abs(ng).mean()) if len(T) else float("nan"),
            "ctrl_gene_abs_net_max": float(np.abs(ng).max()) if len(T) else float("nan"),
            "ctrl_prog_abs_net_mean": float(np.abs(np_).mean()) if len(T) else float("nan"),
            "ctrl_in_cluster_coh": coh,
        }
        print(
            f"  NEG CTRL ({len(T)} pairs): gene mean|net|={rec['ctrl_gene_abs_net_mean']:.3f} "
            f"(max={rec['ctrl_gene_abs_net_max']:.3f}) | coh={coh:.3f} | "
            f"R2={rec['r2_real']:.3f} vs shuf={r2_sh:.3f} | ag g={ga:.3f} p={pa_pinv:.3f}",
            flush=True,
        )
    else:
        ng = np.array(ng_l)
        n_pinv = np.array(np_pinv_l)
        n_jvp = np.array(np_jvp_l)
        n_dual = np.array(np_dual_l)
        nb_ = np.array(nb_l)

        def _tally(arr):
            return (
                int((arr > 0.02).all(0).sum()),
                int((arr < -0.02).all(0).sum()),
                float(arr.mean()),
                float((arr.max(0) - arr.min(0)).max()),
            )

        gf, gb, gm, gs = _tally(ng)
        pf, pb, pm, ps = _tally(n_pinv)
        jf, jb, jm, js = _tally(n_jvp)
        df, db, dm, _ = _tally(n_dual)
        bf, bb, bm, _ = _tally(nb_)
        rec |= {
            "gene_fwd": gf,
            "gene_bwd": gb,
            "gene_mean": gm,
            "gene_spr": gs,
            "prog_fwd": pf,
            "prog_bwd": pb,
            "prog_mean": pm,
            "prog_spr": ps,
            "jvp_fwd": jf,
            "jvp_bwd": jb,
            "jvp_mean": jm,
            "jvp_spr": js,
            "dual_fwd": df,
            "dual_bwd": db,
            "dual_mean": dm,
            "avgbase_fwd": bf,
            "avgbase_bwd": bb,
            "avgbase_mean": bm,
            "shuf_prog_mean": sh_pnet,
            "per_trans_gene": {f"{a}->{b}": round(float(v), 3) for (a, b), v in zip(T, ng.mean(0))},
            "per_trans_prog": {
                f"{a}->{b}": round(float(v), 3) for (a, b), v in zip(T, n_pinv.mean(0))
            },
            "per_trans_jvp": {
                f"{a}->{b}": round(float(v), 3) for (a, b), v in zip(T, n_jvp.mean(0))
            },
        }
        shuf_str = f" vs shuf={r2_sh:.3f} (shuf_pnet={sh_pnet:+.3f})" if r2_sh is not None else ""
        print(
            f"  GENE {gf:2d}/{len(T)}({gb}b) {gm:+.3f} (spr {gs:.2f}) | "
            f"PINV {pf:2d}/{len(T)}({pb}b) {pm:+.3f} (spr {ps:.2f}) | "
            f"JVP {jf:2d}/{len(T)}({jb}b) {jm:+.3f} | "
            f"DUAL {df:2d}/{len(T)}({db}b) {dm:+.3f} | "
            f"AVG {bf:2d}/{len(T)}({bb}b) {bm:+.3f}",
            flush=True,
        )
        print(
            f"  R2 real={rec['r2_real']:.3f}{shuf_str} | ag g={ga:.3f} pinv={pa_pinv:.3f} jvp={pa_jvp:.3f}",
            flush=True,
        )
        print(
            "    gene:",
            " ".join(f"{a[:6]}->{b[:6]}:{v:+.2f}" for (a, b), v in zip(T, ng.mean(0))),
            flush=True,
        )
        print(
            "    pinv:",
            " ".join(f"{a[:6]}->{b[:6]}:{v:+.2f}" for (a, b), v in zip(T, n_pinv.mean(0))),
            flush=True,
        )
        if pan_clusters_l:
            mean_cl = {k: round(float(np.mean([d[k] for d in pan_clusters_l])), 1) for k in pan_clusters_l[0]}
            rec["pancreas_interior_pct"] = mean_cl
            print("    pancreas interior % fwd:", mean_cl, flush=True)
        if cont_l:
            if name == "fucci_rpe1":
                rec["continuous"] = {
                    "gene_circ_pct": float(np.mean([c["gene_circ_pct_fwd"] for c in cont_l])),
                    "prog_circ_pct": float(np.mean([c["prog_circ_pct_fwd"] for c in cont_l])),
                    "gene_circ_mean": float(np.mean([c["gene_circ_mean"] for c in cont_l])),
                    "prog_circ_mean": float(np.mean([c["prog_circ_mean"] for c in cont_l])),
                    "leads_deg": cont_l[0]["program_phase_leads_deg"],
                }
                c = rec["continuous"]
                print(
                    f"    FUCCI CIRC: gene={c['gene_circ_pct']:.1f}% ({c['gene_circ_mean']:+.3f}), "
                    f"pinv={c['prog_circ_pct']:.1f}% ({c['prog_circ_mean']:+.3f}), leads={c['leads_deg']}",
                    flush=True,
                )
            elif name == "scnt_neurons":
                rec["continuous"] = {
                    "gene_time_pct": float(np.mean([c["gene_time_pct_fwd"] for c in cont_l])),
                    "prog_time_pct": float(np.mean([c["prog_time_pct_fwd"] for c in cont_l])),
                    "gene_time_mean": float(np.mean([c["gene_time_mean"] for c in cont_l])),
                    "prog_time_mean": float(np.mean([c["prog_time_mean"] for c in cont_l])),
                }
                c = rec["continuous"]
                print(
                    f"    scNT REAL TIME: gene={c['gene_time_pct']:.1f}% ({c['gene_time_mean']:+.3f}), "
                    f"pinv={c['prog_time_pct']:.1f}% ({c['prog_time_mean']:+.3f})",
                    flush=True,
                )
    print(f"  elapsed {time.time() - t0:.1f}s", flush=True)
    return rec, (seed0_ad, key, kind)


def render_grid(items: list[tuple[str, sc.AnnData, str, str]], out_path: Path, suptitle: str):
    fig, axes = plt.subplots(2, len(items), figsize=(5.0 * len(items), 9.4))
    if len(items) == 1:
        axes = axes[:, None]
    for col, (title_nm, ad_s, key, kind) in enumerate(items):
        ad_g = ad_s.copy()
        scv.tl.velocity_graph(ad_g, vkey="velocity", xkey="Ms", n_jobs=4)
        scv.pl.velocity_embedding_stream(
            ad_g,
            basis="umap",
            color=key,
            vkey="velocity",
            ax=axes[0, col],
            show=False,
            legend_loc="on data" if "intestine" not in title_nm and "fucci" not in title_nm else "none",
            legend_fontsize=6,
            title=f"{title_nm}\nGene velocity",
            fontsize=9,
            density=1.1,
        )
        if ad_s.obsm["X_pathvelo"].shape[1] >= 2:
            ad_p = sc.AnnData(X=ad_s.obsm["X_pathvelo"], obs=ad_s.obs.copy())
            ad_p.layers["Ms"] = ad_s.obsm["X_pathvelo"]
            ad_p.layers["velocity"] = ad_s.obsm["velocity_gp"]
            ad_p.obsm["X_umap"] = ad_s.obsm["X_umap"]
            ad_p.obsp["connectivities"] = ad_s.obsp["connectivities"]
            ad_p.obsp["distances"] = ad_s.obsp["distances"]
            ad_p.uns["neighbors"] = ad_s.uns["neighbors"]
            scv.tl.velocity_graph(ad_p, vkey="velocity", xkey="Ms", n_jobs=4)
            scv.pl.velocity_embedding_stream(
                ad_p,
                basis="umap",
                color=key,
                vkey="velocity",
                ax=axes[1, col],
                show=False,
                legend_loc="none",
                title=f"{title_nm}\nProgram velocity (pinv)",
                fontsize=9,
                density=1.1,
            )
        else:
            axes[1, col].text(
                0.5, 0.5, f"{title_nm}\nK={ad_s.obsm['X_pathvelo'].shape[1]} program", ha="center", va="center"
            )
            axes[1, col].axis("off")
    fig.suptitle(suptitle, fontsize=13, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved stream grid: {out_path}", flush=True)


def main() -> None:
    print(f"=== LINEAGEVI v{pv.__version__} FULL 14-DATASET VALIDATION (device={DEV}) ===", flush=True)
    ensg_map = build_ensg_map()

    dev_names = ["pancreas", "erythroid_batch2", "gastrulation_e75", "bonemarrow"]
    heldout_names = [
        "forebrain",
        "retina",
        "hindbrain_pons",
        "small_intestine",
        "hematopoiesis",
        "dentategyrus",
        "scnt_neurons",
        "fucci_rpe1",
        "rpe_phase",
        "pbmc68k_ctrl",
    ]
    batch_ablations = [
        ("small_intestine", "Bamfile"),
        ("fucci_rpe1", "Condition_Id"),
        ("fucci_rpe1", "exp_type"),
        ("gastrulation_e75", "sequencing.batch"),
    ]

    summary = []
    seed0 = {}

    for nm in dev_names + heldout_names:
        rec, s0 = run_case(nm, ensg_map, batch_key=None, seeds=3, run_shuffled=True)
        summary.append(rec)
        seed0[nm] = s0

    for nm, bkey in batch_ablations:
        rec, s0 = run_case(nm, ensg_map, batch_key=bkey, seeds=3, run_shuffled=False)
        summary.append(rec)
        seed0[f"{nm}[batch={bkey}]"] = s0

    # Print clear summary tallies
    def print_tally(title: str, recs: list[dict]):
        tot_t = sum(r["n_trans"] for r in recs)
        print(f"\n=== {title} ({len(recs)} datasets, {tot_t} transitions) ===", flush=True)
        for col, lbl in (
            ("gene", "GENE    "),
            ("prog", "PINV    "),
            ("jvp", "JVP     "),
            ("dual", "DUAL(10)"),
            ("avgbase", "AVG_BASE"),
        ):
            f = sum(r[f"{col}_fwd"] for r in recs)
            b = sum(r[f"{col}_bwd"] for r in recs)
            m = float(np.mean([r[f"{col}_mean"] for r in recs]))
            print(f"  {lbl}: {f:2d}/{tot_t} fwd ({b:2d} bwd, {tot_t-f-b:2d} mid) | ds-mean={m:+.3f}", flush=True)
        r2r = np.mean([r["r2_real"] for r in recs if r["r2_shuffled"] is not None])
        r2s = np.mean([r["r2_shuffled"] for r in recs if r["r2_shuffled"] is not None])
        print(f"  R2 GAIN : real={r2r:.3f} vs shuffled={r2s:.3f}", flush=True)

    default_recs = [r for r in summary if r["batch_key"] is None]
    print_tally("DEV 4 DATASETS (v0.11.0 defaults)", [r for r in default_recs if r["split"] == "dev"])
    print_tally(
        "HELD-OUT 9 DIRECTIONAL/CYCLIC (v0.11.0 defaults)",
        [r for r in default_recs if r["split"] == "heldout" and r["kind"] != "control"],
    )
    print_tally(
        "ALL 13 DIRECTIONAL/CYCLIC POOLED (v0.11.0 defaults)",
        [r for r in default_recs if r["kind"] != "control"],
    )

    # Also tally with batch_key applied on multi-batch replicate datasets (small_intestine + fucci_rpe1)
    by_label = {r["label"]: r for r in summary}
    batched_heldout = [
        by_label["small_intestine[batch=Bamfile]"] if r["name"] == "small_intestine"
        else by_label["fucci_rpe1[batch=Condition_Id]"] if r["name"] == "fucci_rpe1"
        else r
        for r in default_recs
        if r["split"] == "heldout" and r["kind"] != "control"
    ]
    print_tally("HELD-OUT 9 WITH batch_key ON MULTI-BATCH REPLICATES", batched_heldout)

    out_json = ROOT / "results/v011_all14_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved summary JSON: {out_json}", flush=True)

    # Render stream-plot grids
    render_grid(
        [(nm, *seed0[nm]) for nm in dev_names],
        SCRATCH / "v011_streams_dev4.png",
        "PathVelo v0.11.0 (4 Dev Datasets, nb=30, Primal pinv): Gene (Top) vs Program (Bottom)",
    )
    render_grid(
        [(nm, *seed0[nm]) for nm in heldout_names[:5]],
        SCRATCH / "v011_streams_heldout1.png",
        "PathVelo v0.11.0 (Held-Out Part 1, nb=30, Primal pinv): Gene (Top) vs Program (Bottom)",
    )
    render_grid(
        [(nm, *seed0[nm]) for nm in heldout_names[5:]],
        SCRATCH / "v011_streams_heldout2.png",
        "PathVelo v0.11.0 (Held-Out Part 2, nb=30, Primal pinv): Gene (Top) vs Program (Bottom)",
    )
    render_grid(
        [
            ("dentategyrus (v0.11 nb=30)", *seed0["dentategyrus"]),
            ("fucci_rpe1 (pooled)", *seed0["fucci_rpe1"]),
            ("fucci_rpe1 (batch=Condition_Id)", *seed0["fucci_rpe1[batch=Condition_Id]"]),
            ("small_intestine (batch=Bamfile)", *seed0["small_intestine[batch=Bamfile]"]),
        ],
        SCRATCH / "v011_streams_upgrades.png",
        "PathVelo v0.11.0 Key Upgrades: Dentate Gyrus (nb=30) & Within-Batch Calibration (batch_key)",
    )


if __name__ == "__main__":
    main()
