"""Shared lightweight dataset loader across ALL 5 isolated benchmark conda environments.

Depends ONLY on `numpy`, `scipy`, `scanpy` (zero `torch`/`lineagevi`/`scvi` imports),
guaranteeing that EVERY baseline (PathVelo, scVelo, veloVI, UniTVelo, RegVelo,
cell2fate, cellDancer) receives the EXACT SAME raw integer counts, cell ordering,
gene symbols, cluster labels, and batch keys across all 15 datasets:
  - Core 6: pancreas, erythroid_full, gastrulation_e75, bonemarrow, pbmc68k_ctrl, gastrulation_atlas
  - Held-out 9 (Huang et al., bioRxiv 2026, doi:10.64898/2026.01.03.697314): forebrain, retina, hindbrain_pons,
    small_intestine, hematopoiesis, dentategyrus, scnt_neurons, fucci_rpe1, rpe_phase
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
from benchmarks.common.paths import BENCH_ROOT as _BENCH_ROOT, SCRATCH_DIR as _SCRATCH_DIR  # noqa: E402

from pathlib import Path

import numpy as np
import scanpy as sc
import scipy.sparse as sp

ROOT = _BENCH_ROOT
DATA = ROOT / "data"
HUANG = ROOT / "cache/huang"

CORE_DATASETS = [
    "pancreas",
    "erythroid_full",
    "gastrulation_e75",
    "bonemarrow",
    "pbmc68k_ctrl",
    "gastrulation_atlas",
]

HUANG_HELDOUT_DATASETS = [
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

ALL_DATASETS = CORE_DATASETS + HUANG_HELDOUT_DATASETS

_ENSG_MAP_CACHE: dict[str, str] | None = None


def _get_ensg_map() -> dict[str, str]:
    global _ENSG_MAP_CACHE
    if _ENSG_MAP_CACHE is not None:
        return _ENSG_MAP_CACHE
    ad32 = sc.read_h5ad(
        HUANG / "32_human_retinal_pigment_epithelial_cell_with_phase.h5ad", backed="r"
    )
    var = ad32.var.copy()
    ad32.file.close()
    mapping: dict[str, str] = {}
    for sym, ensg in zip(var.index.astype(str), var["Accession"].astype(str)):
        base = ensg.split(".")[0]
        if base not in mapping:
            mapping[base] = sym
    _ENSG_MAP_CACHE = mapping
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


def load_raw_dataset(name: str) -> tuple[sc.AnnData, str, str | None]:
    """Return `(ad_raw, cluster_key, batch_key)` identically across all conda envs."""
    bkey: str | None = None
    if name == "pancreas":
        ad = sc.read_h5ad(DATA / "Pancreas/endocrinogenesis_day15.h5ad")
        key = "clusters"
    elif name == "erythroid_full":
        ad = sc.read_h5ad(DATA / "data/Gastrulation/erythroid_lineage.h5ad")
        key = "celltype"
        bkey = "sequencing.batch"
    elif name == "erythroid_batch2":
        ad = sc.read_h5ad(DATA / "data/Gastrulation/erythroid_lineage.h5ad")
        ad = ad[ad.obs["sequencing.batch"].astype(str) == "2"].copy()
        key = "celltype"
    elif name == "gastrulation_e75":
        ad = sc.read_h5ad(DATA / "data/Gastrulation/gastrulation_e75.h5ad")
        key = "celltype"
        bkey = "sequencing.batch"
    elif name == "bonemarrow":
        ad = sc.read_h5ad(DATA / "data/BoneMarrow/human_cd34_bone_marrow.h5ad")
        key = "clusters"
    elif name == "pbmc68k_ctrl":
        ad = sc.read_h5ad(HUANG / "49_human_blood_SRP073767_addUmap.h5ad")
        rng = np.random.default_rng(0)
        keep = np.sort(rng.choice(ad.n_obs, 5000, replace=False))
        ad = ad[keep].copy()
        key = "cell_type"
    elif name == "gastrulation_atlas":
        ad = sc.read_h5ad(DATA / "data/Gastrulation/gastrulation.h5ad")
        key = "celltype"
        bkey = "sequencing.batch"
    elif name == "forebrain":
        ad = sc.read_h5ad(HUANG / "7_human_Forebrain_with_celltype.h5ad")
        key = "cell_type"
    elif name == "retina":
        ad = sc.read_h5ad(HUANG / "17_mouse_Retina_GSM3466902.h5ad")
        key = "cell_type"
    elif name == "hindbrain_pons":
        ad = sc.read_h5ad(HUANG / "19_mouse_Hindbrain_pons_SRP135960.h5ad")
        key = "cell_type"
    elif name == "small_intestine":
        ad = sc.read_h5ad(HUANG / "6_mouse_SmallIntestinalEpithelium_GSE92332_addUmap.h5ad")
        key = "cell_type"
        bkey = "Bamfile" if "Bamfile" in ad.obs else None
    elif name == "hematopoiesis":
        ad = sc.read_h5ad(HUANG / "41_mouse_hematopoiesis_GSE140802.h5ad")
        restore_raw_counts_if_prenorm(ad)
        key = "cell_type"
    elif name == "dentategyrus":
        dg_local = DATA / "DentateGyrus/dentategyrus.h5ad"
        if dg_local.exists():
            ad = sc.read_h5ad(dg_local)
        else:
            ad = sc.read_h5ad(HUANG / "42_mouse_DentateGyrus_GSE95753.h5ad")
            restore_raw_counts_if_prenorm(ad)
        key = "clusters" if "clusters" in ad.obs else "cell_type"
    elif name == "scnt_neurons":
        ad = sc.read_h5ad(HUANG / "18_mouse_NeuronGenesis_GSE141851.h5ad")
        key = "cell_type"
    elif name == "fucci_rpe1":
        ad = sc.read_h5ad(HUANG / "13_mouse_REP1-FUCCI_GSE128365_addUmap.h5ad")
        ensg_map = _get_ensg_map()
        ad.var_names = [ensg_map.get(g.split(".")[0], g) for g in ad.var_names.astype(str)]
        pos = ad.obs["Cell_cycle_relativePos"].to_numpy(float)
        ad.obs["fucci_q"] = np.where(
            pos < 0.25, "Q1", np.where(pos < 0.50, "Q2", np.where(pos < 0.75, "Q3", "Q4"))
        )
        key = "fucci_q"
        bkey = "Condition_Id" if "Condition_Id" in ad.obs else None
    elif name == "rpe_phase":
        ad = sc.read_h5ad(HUANG / "32_human_retinal_pigment_epithelial_cell_with_phase.h5ad")
        key = "phase"
    else:
        raise ValueError(f"Unknown dataset: {name}")

    ad.var_names_make_unique()
    ad.obs_names_make_unique()
    return ad, key, bkey
