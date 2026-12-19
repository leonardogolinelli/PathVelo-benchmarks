"""3-seed query-to-reference mapping benchmark: PathVelo map_query() vs expiMap & scVI (scArches).

Evaluates leak-free reference -> query transfer across five biological scenarios:
  1. `immune_lso`: Human Immune Atlas (hold out bone marrow `Oetjen_U` + shallow PBMC `Freytag` + Smart-seq2 `Villani` if present)
  2. `pancreas_smarter_celseq2`: Adult Human Pancreas (hold out endocrine-only `smarter` [0% exocrine] + `celseq2`)
  3. `lung_lso`: Human Lung Atlas (hold out `A6` [10x Biopsy] + `B4` [Drop-seq transplant] + `6` [10x Transplant])
  4. `immune_to_kang_ifn`: Healthy Human Immune reference -> external Kang 2018 IFN-beta PBMCs (`kang_ctrl` + `kang_stim`)
  5. `kang_unbatched_ref`: Single-batch unbatched reference (`kang_ctrl`, B_ref=0) -> `kang_stim`

Also evaluates:
  - Missing-gene degradation curves (`drop_frac in {0.0, 0.10, 0.20}` on `immune_lso` & `pancreas_smarter_celseq2`)
  - Official `scib-metrics` on `concat(ref, query)` for the three atlas leave-study-out splits
  - Exact zero-shot (`epochs=0`) vs default adapter (`epochs=100, ridge_in_subspace=0.5`) comparison

Usage:
    python benchmarks/expression_integration/benchmark_query_mapping.py \
        --scenarios immune_lso pancreas_smarter_celseq2 lung_lso immune_to_kang_ifn kang_unbatched_ref \
        --seeds 0 1 2 \
        --scvi-python /path/to/exprbench/bin/python \
        --scarches-python /path/to/exprbench/bin/python \
        --eval-python /path/to/exprbench/bin/python
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
import warnings
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

from benchmarks.common.paths import CACHE_DIR, DATA_DIR, RESULTS_DIR
from benchmarks.expression_integration.prepare_atlases import ATLAS_REGISTRY

warnings.filterwarnings("ignore")

DEFAULT_DATA_DIR = DATA_DIR / "expression"
DEFAULT_WORK_DIR = CACHE_DIR / "expression_query_mapping"
DEFAULT_OUT_DIR = RESULTS_DIR / "expression_integration"

ALL_SCENARIOS = [
    "immune_lso",
    "pancreas_smarter_celseq2",
    "lung_lso",
    "immune_to_kang_ifn",
    "kang_unbatched_ref",
]


def _int_counts_csr(mat) -> sp.csr_matrix:
    m = sp.csr_matrix(mat, dtype=np.float32)
    m.data = np.rint(np.maximum(m.data, 0.0))
    return m


def _int_counts_dense(mat) -> np.ndarray:
    arr = mat.toarray() if sp.issparse(mat) else np.asarray(mat)
    return np.rint(np.maximum(arr.astype(np.float32, copy=False), 0.0)).astype(
        np.float32
    )


def _cohen_d(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    return float((a.mean() - b.mean()) / np.sqrt(0.5 * (a.var() + b.var()) + 1e-12))


def _eval_query_metrics(
    ref_z: np.ndarray,
    ref_ct: np.ndarray,
    qry_z: np.ndarray,
    qry_ct: np.ndarray,
    qry_bt: np.ndarray,
    *,
    program_names: list[str] | None = None,
    scenario: str = "",
) -> dict[str, float]:
    """Query-focused accuracy, macro-F1, query-to-ref mixing, centroid ratio, and biology checks."""
    knn = KNeighborsClassifier(n_neighbors=15, metric="euclidean", n_jobs=8).fit(
        ref_z, ref_ct
    )
    pred = knn.predict(qry_z)
    shared = np.isin(qry_ct, np.unique(ref_ct))
    acc = (
        float(accuracy_score(qry_ct[shared], pred[shared]))
        if shared.any()
        else float("nan")
    )
    mf1 = (
        float(f1_score(qry_ct[shared], pred[shared], average="macro", zero_division=0))
        if shared.any()
        else float("nan")
    )

    # Query-to-reference 15-NN mixing on concat(ref, qry)
    z_all = np.vstack([ref_z, qry_z])
    is_ref = np.zeros(len(z_all), dtype=bool)
    is_ref[: len(ref_z)] = True
    nn = NearestNeighbors(n_neighbors=16, metric="euclidean", n_jobs=8).fit(z_all)
    nb = nn.kneighbors(qry_z, return_distance=False)[:, 1:]
    ref_frac_per_cell = is_ref[nb].mean(axis=1)
    q2r_frac = float(ref_frac_per_cell.mean())
    p_ref = np.clip(ref_frac_per_cell, 1e-6, 1.0 - 1e-6)
    simpson = p_ref**2 + (1.0 - p_ref) ** 2
    q_ilisi = float(
        np.median(1.0 / simpson - 1.0)
    )  # normalized to [0, 1] for 2-domain (ref vs qry)

    # Normalized centroid shift ratio across shared cell types
    ct_ratios = []
    for c in sorted(set(ref_ct) & set(qry_ct)):
        rm, qm = ref_ct == c, qry_ct == c
        if int(rm.sum()) >= 20 and int(qm.sum()) >= 20:
            c_ref = ref_z[rm].mean(axis=0)
            c_qry = qry_z[qm].mean(axis=0)
            rad = float(np.median(np.linalg.norm(ref_z[rm] - c_ref, axis=1)))
            if rad > 1e-6:
                ct_ratios.append(float(np.linalg.norm(c_qry - c_ref) / rad))
    cent_ratio = float(np.median(ct_ratios)) if ct_ratios else float("nan")

    out: dict[str, float] = {
        "acc": round(acc, 4),
        "macro_f1": round(mf1, 4),
        "q2r_frac": round(q2r_frac, 4),
        "q_ilisi": round(q_ilisi, 4),
        "cent_ratio": round(cent_ratio, 4),
    }

    if scenario == "pancreas_smarter_celseq2":
        sm = qry_bt == "smarter"
        if int(sm.sum()) > 0:
            out["smarter_acc"] = round(float(accuracy_score(qry_ct[sm], pred[sm])), 4)
            out["smarter_exo_leak"] = round(
                float(np.isin(pred[sm], ["acinar", "ductal"]).mean()), 4
            )

    if scenario in ("immune_to_kang_ifn", "kang_unbatched_ref") and program_names:
        all_ifn = [i for i, n in enumerate(program_names) if "interferon" in n.lower()]
        ab_exact = [
            i
            for i, n in enumerate(program_names)
            if n.lower() == "interferon alpha beta signaling"
        ]
        ab_idx = ab_exact or [
            i
            for i, n in enumerate(program_names)
            if "interferon alpha beta" in n.lower()
        ]
        if all_ifn:
            if scenario == "immune_to_kang_ifn":
                stim = qry_bt == "kang_stim"
                ctrl = qry_bt == "kang_ctrl"
                mono = np.array(
                    ["cd14" in c.lower() and "mono" in c.lower() for c in qry_ct]
                )
                have_mono = (
                    int((mono & stim).sum()) >= 10 and int((mono & ctrl).sum()) >= 10
                )
                d_all_map = {
                    p: _cohen_d(qry_z[stim, p], qry_z[ctrl, p]) for p in all_ifn
                }
                best_p = max(all_ifn, key=lambda p: abs(d_all_map[p]))
                out["ifn_best_abs_d"] = round(abs(d_all_map[best_p]), 3)
                if have_mono:
                    out["ifn_best_abs_d_cd14_mono"] = round(
                        abs(
                            _cohen_d(
                                qry_z[mono & stim, best_p], qry_z[mono & ctrl, best_p]
                            )
                        ),
                        3,
                    )
                if ab_idx:
                    p_ab = ab_idx[0]
                    out["ifn_ab_signed_d"] = round(d_all_map[p_ab], 3)
                    if have_mono:
                        out["ifn_ab_signed_d_cd14_mono"] = round(
                            _cohen_d(
                                qry_z[mono & stim, p_ab], qry_z[mono & ctrl, p_ab]
                            ),
                            3,
                        )
            else:
                mono_q = np.array(
                    ["cd14" in c.lower() and "mono" in c.lower() for c in qry_ct]
                )
                mono_r = np.array(
                    ["cd14" in c.lower() and "mono" in c.lower() for c in ref_ct]
                )
                have_mono = int(mono_q.sum()) >= 10 and int(mono_r.sum()) >= 10
                d_all_map = {p: _cohen_d(qry_z[:, p], ref_z[:, p]) for p in all_ifn}
                best_p = max(all_ifn, key=lambda p: abs(d_all_map[p]))
                out["ifn_best_abs_d"] = round(abs(d_all_map[best_p]), 3)
                if have_mono:
                    out["ifn_best_abs_d_cd14_mono"] = round(
                        abs(_cohen_d(qry_z[mono_q, best_p], ref_z[mono_r, best_p])), 3
                    )
                if ab_idx:
                    p_ab = ab_idx[0]
                    out["ifn_ab_signed_d"] = round(d_all_map[p_ab], 3)
                    if have_mono:
                        out["ifn_ab_signed_d_cd14_mono"] = round(
                            _cohen_d(qry_z[mono_q, p_ab], ref_z[mono_r, p_ab]), 3
                        )
    return out


def _drop_genes_from_query(
    qry_raw: ad.AnnData, ref_vars: list[str], drop_frac: float
) -> ad.AnnData:
    if drop_frac <= 0.0:
        return qry_raw
    rng = np.random.default_rng(1000 + round(drop_frac * 100))
    drop_set = set(
        rng.choice(
            ref_vars, size=round(drop_frac * len(ref_vars)), replace=False
        ).tolist()
    )
    keep = [g not in drop_set for g in qry_raw.var_names]
    return qry_raw[:, keep].copy()


def _prepare_split(scenario: str, data_dir: Path, work_dir: Path) -> Path:
    import pathvelo as pv
    import scanpy as sc

    sdir = work_dir / scenario
    meta_path = sdir / "split_meta.json"
    if (
        meta_path.exists()
        and (sdir / "ref.h5ad").exists()
        and (sdir / "qry_raw.h5ad").exists()
    ):
        return sdir
    sdir.mkdir(parents=True, exist_ok=True)

    if scenario == "immune_lso":
        raw = ad.read_h5ad(data_dir / str(ATLAS_REGISTRY["immune"]["filename"]))
        bkey, lkey, clayer = "batch", "final_annotation", "counts"
        avail = set(raw.obs[bkey].astype(str).unique())
        held = [b for b in ("Oetjen_U", "Freytag", "Villani") if b in avail]
        is_q = raw.obs[bkey].astype(str).isin(held).to_numpy()
        ref_raw, qry_raw = raw[~is_q].copy(), raw[is_q].copy()
        qry_raw.X = qry_raw.layers[clayer].copy()
        del qry_raw.layers[clayer]
        ref_bkey, qry_bkey, qry_lkey = bkey, bkey, lkey
    elif scenario == "pancreas_smarter_celseq2":
        raw = ad.read_h5ad(data_dir / str(ATLAS_REGISTRY["pancreas"]["filename"]))
        bkey, lkey, clayer = "tech", "celltype", "counts"
        held = ["smarter", "celseq2"]
        is_q = raw.obs[bkey].astype(str).isin(held).to_numpy()
        ref_raw, qry_raw = raw[~is_q].copy(), raw[is_q].copy()
        qry_raw.X = qry_raw.layers[clayer].copy()
        del qry_raw.layers[clayer]
        ref_bkey, qry_bkey, qry_lkey = bkey, bkey, lkey
    elif scenario == "lung_lso":
        raw = ad.read_h5ad(data_dir / str(ATLAS_REGISTRY["lung"]["filename"]))
        bkey, lkey, clayer = "batch", "cell_type", "counts"
        held = ["A6", "B4", "6"]
        is_q = raw.obs[bkey].astype(str).isin(held).to_numpy()
        ref_raw, qry_raw = raw[~is_q].copy(), raw[is_q].copy()
        qry_raw.X = qry_raw.layers[clayer].copy()
        del qry_raw.layers[clayer]
        ref_bkey, qry_bkey, qry_lkey = bkey, bkey, lkey
    elif scenario == "immune_to_kang_ifn":
        ref_raw = ad.read_h5ad(data_dir / str(ATLAS_REGISTRY["immune"]["filename"]))
        qry_raw = ad.read_h5ad(data_dir / str(ATLAS_REGISTRY["kang"]["filename"]))
        bkey, lkey, clayer = "batch", "final_annotation", "counts"
        # Harmonize Kang labels to Immune Atlas nomenclature for shared accuracy/F1
        ct_map = {
            "CD14+ Monocytes": "CD14+ Monocytes",
            "CD16+ Monocytes": "CD16+ Monocytes",
            "CD4+ T cells": "CD4+ T cells",
            "CD8+ T cells": "CD8+ T cells",
            "NK cells": "NK cells",
            "B": "CD20+ B cells",
            "DC": "Monocyte-derived dendritic cells",
            "T": "CD4+ T cells",
        }
        qry_raw.obs["batch"] = np.where(
            qry_raw.obs["condition"].astype(str) == "stimulated",
            "kang_stim",
            "kang_ctrl",
        )
        qry_raw.obs["final_annotation"] = (
            qry_raw.obs["cell_type"].astype(str).map(lambda c: ct_map.get(c, c))
        )
        ref_bkey, qry_bkey, qry_lkey = bkey, "batch", "final_annotation"
    elif scenario == "kang_unbatched_ref":
        kang = ad.read_h5ad(data_dir / str(ATLAS_REGISTRY["kang"]["filename"]))
        is_stim = (kang.obs["condition"].astype(str) == "stimulated").to_numpy()
        ref_raw, qry_raw = kang[~is_stim].copy(), kang[is_stim].copy()
        ref_raw.layers["counts"] = ref_raw.X.copy()
        clayer, lkey = "counts", "cell_type"
        ref_bkey, qry_bkey, qry_lkey = None, "condition", "cell_type"
    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    # Strict leak-free preprocessing on reference ONLY.
    pv.pp.preprocess(
        ref_raw,
        "reactome",
        mode="expression",
        layer=clayer,
        batch_key=ref_bkey,
        n_top_genes=2000,
    )
    ref_raw.layers["counts_int"] = _int_counts_csr(ref_raw.layers[clayer])
    a_pca = ad.AnnData(X=ref_raw.X.copy())
    sc.pp.pca(a_pca, n_comps=30, random_state=0)
    ref_raw.obsm["X_pca"] = np.asarray(a_pca.obsm["X_pca"], dtype=np.float32)

    ref_raw.write_h5ad(sdir / "ref.h5ad")
    qry_raw.write_h5ad(sdir / "qry_raw.h5ad")
    meta = {
        "scenario": scenario,
        "n_ref": int(ref_raw.n_obs),
        "n_qry": int(qry_raw.n_obs),
        "n_ref_genes": int(ref_raw.n_vars),
        "n_ref_programs": int(ref_raw.varm["mask"].shape[1]),
        "ref_batch_key": ref_bkey,
        "ref_label_key": lkey,
        "qry_batch_key": qry_bkey,
        "qry_label_key": qry_lkey,
        "ref_target_sum": ref_raw.uns["pathvelo_preprocess"].get("target_sum"),
        "ref_batches": (
            sorted(ref_raw.obs[ref_bkey].astype(str).unique().tolist())
            if ref_bkey is not None
            else []
        ),
        "qry_batches": sorted(qry_raw.obs[qry_bkey].astype(str).unique().tolist()),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(
        f"[{scenario}] Prepared leak-free split: ref={ref_raw.shape} ({len(meta['ref_batches'])} batches) "
        f"-> qry={qry_raw.shape} ({meta['qry_batches']})",
        flush=True,
    )
    return sdir


def _run_pathvelo_scenario(
    sdir: Path, seed: int, *, drop_fracs: tuple[float, ...], force: bool = False
) -> list[dict]:
    import pathvelo as pv
    import torch

    meta = json.loads((sdir / "split_meta.json").read_text())
    scenario = meta["scenario"]
    out_dir = sdir / f"pathvelo_s{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_ad = ad.read_h5ad(sdir / "ref.h5ad")
    qry_raw = ad.read_h5ad(sdir / "qry_raw.h5ad")
    ref_ckpt = out_dir / "ref.pt"
    ref_z_path = out_dir / "ref_z.npy"

    if not ref_ckpt.exists() or not ref_z_path.exists() or force:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        t0 = time.perf_counter()
        ref_m = pv.PathVelo(
            ref_ad, mode="expression", batch_key=meta["ref_batch_key"], seed=seed
        )
        ref_m.fit(seed=seed)
        ref_z = ref_m.get_outputs()["latent"].astype(np.float32)
        ref_t = time.perf_counter() - t0
        ref_m.save(ref_ckpt, include_residual_latent=False)
        np.save(ref_z_path, ref_z)
        (out_dir / "ref_meta.json").write_text(json.dumps({"ref_t_s": round(ref_t, 2)}))
        del ref_m
        gc.collect()
    else:
        ref_z = np.load(ref_z_path)
        ref_t = json.loads((out_dir / "ref_meta.json").read_text())["ref_t_s"]

    # Always map through the disk-loaded reference-only API (load_reference -> map_query).
    ref_loaded = pv.PathVelo.load_reference(ref_ckpt)
    ref_vars = list(ref_loaded.var_names)
    prog_names = list(ref_loaded.program_names)
    ref_ct = ref_ad.obs[meta["ref_label_key"]].astype(str).to_numpy()
    qry_ct = qry_raw.obs[meta["qry_label_key"]].astype(str).to_numpy()
    qry_bt = qry_raw.obs[meta["qry_batch_key"]].astype(str).to_numpy()

    rows = []
    configs: list[tuple[str, int, float, float, str, str]] = [
        ("pathvelo_zeroshot", 0, 0.5, 0.0, "reference", "pathvelo_zeroshot")
    ]
    for df in drop_fracs:
        configs.append(
            (f"pathvelo_drop{int(df * 100)}", 100, 0.5, df, "reference", "pathvelo")
        )
    if scenario == "immune_to_kang_ifn":
        configs.append(
            ("pathvelo_stdnorm", 100, 0.5, 0.0, "standard_normal", "pathvelo_stdnorm")
        )

    for tag, ep, ridge, df, q_prior, m_label in configs:
        zp = out_dir / f"qry_z_{tag}.npy"
        mp = out_dir / f"meta_{tag}.json"
        if zp.exists() and mp.exists() and not force:
            rows.append(json.loads(mp.read_text()))
            continue
        q_in = _drop_genes_from_query(qry_raw, ref_vars, df)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        t0 = time.perf_counter()
        q_m = ref_loaded.map_query(
            q_in,
            batch_key=meta["qry_batch_key"],
            epochs=ep,
            ridge_in_subspace=ridge,
            prior=q_prior,
            seed=seed,
        )
        qry_z = q_m.get_outputs()["latent"].astype(np.float32)
        qt = time.perf_counter() - t0
        np.save(zp, qry_z)
        metrics = _eval_query_metrics(
            ref_z,
            ref_ct,
            qry_z,
            qry_ct,
            qry_bt,
            program_names=prog_names,
            scenario=scenario,
        )
        row = {
            "scenario": scenario,
            "method": m_label,
            "drop_frac": df,
            "seed": seed,
            "tag": tag,
            "ref_t_s": round(ref_t, 2),
            "qry_t_s": round(qt, 2),
            **metrics,
        }
        mp.write_text(json.dumps(row, indent=2))
        rows.append(row)
        print(
            f"  [{scenario} s={seed}] {tag:22s} ({qt:4.1f}s) | acc={row['acc']:.4f} "
            f"f1={row['macro_f1']:.4f} q2r={row['q2r_frac']:.3f} qLISI={row['q_ilisi']:.3f} "
            f"cDist={row['cent_ratio']:.3f}",
            flush=True,
        )
        del q_m
    del ref_loaded
    gc.collect()
    return rows


def _worker_expimap(
    sdir: Path, seed: int, drop_fracs: list[float], force: bool
) -> None:
    if not hasattr(ad, "read"):
        ad.read = ad.read_h5ad
    import scarches as sca
    import torch

    meta = json.loads((sdir / "split_meta.json").read_text())
    scenario = meta["scenario"]
    out_dir = sdir / f"expimap_s{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    ref = ad.read_h5ad(sdir / "ref.h5ad")
    qry_raw = ad.read_h5ad(sdir / "qry_raw.h5ad")
    ref_vars = list(ref.var_names)
    prog_names = [str(t) for t in ref.uns["terms"]]

    bkey = meta["ref_batch_key"] or "_single_batch"
    ref_dir = out_dir / "ref_model"
    ref_z_path = out_dir / "ref_z.npy"

    if not ref_dir.exists() or not ref_z_path.exists() or force:
        ref_run = ref.copy()
        ref_run.X = _int_counts_dense(ref_run.layers["counts"])
        ref_run.varm["I"] = np.asarray(ref_run.varm["mask"], dtype=np.float32)
        if meta["ref_batch_key"] is None:
            ref_run.obs[bkey] = "ref_0"
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        t0 = time.perf_counter()
        model = sca.models.EXPIMAP(
            adata=ref_run,
            condition_key=bkey,
            hidden_layer_sizes=[256, 256, 256],
            recon_loss="nb",
            soft_mask=False,
        )
        model.train(
            n_epochs=400,
            batch_size=256,
            alpha_epoch_anneal=100,
            alpha=0.7,
            alpha_kl=0.5,
            weight_decay=0.0,
            use_early_stopping=True,
            monitor_only_val=False,
            early_stopping_kwargs={
                "early_stopping_metric": "val_unweighted_loss",
                "threshold": 0,
                "patience": 50,
                "reduce_lr": True,
                "lr_patience": 13,
                "lr_factor": 0.1,
            },
            seed=seed,
            print_progress=False,
        )
        ref_z = model.get_latent(mean=True, only_active=False).astype(np.float32)
        ref_t = time.perf_counter() - t0
        model.save(str(ref_dir), overwrite=True)
        np.save(ref_z_path, ref_z)
        (out_dir / "ref_meta.json").write_text(json.dumps({"ref_t_s": round(ref_t, 2)}))
    else:
        ref_z = np.load(ref_z_path)
        ref_t = json.loads((out_dir / "ref_meta.json").read_text())["ref_t_s"]

    ref_ct = ref.obs[meta["ref_label_key"]].astype(str).to_numpy()
    qry_ct = qry_raw.obs[meta["qry_label_key"]].astype(str).to_numpy()
    qry_bt = qry_raw.obs[meta["qry_batch_key"]].astype(str).to_numpy()

    for df in drop_fracs:
        tag = f"expimap_drop{int(df * 100)}"
        zp = out_dir / f"qry_z_{tag}.npy"
        mp = out_dir / f"meta_{tag}.json"
        if zp.exists() and mp.exists() and not force:
            continue
        q_sub = _drop_genes_from_query(qry_raw, ref_vars, df)
        q_map = {str(g): i for i, g in enumerate(q_sub.var_names)}
        src_csr = sp.csr_matrix(q_sub.X, dtype=np.float32)
        obs_pos = [j for j, g in enumerate(ref_vars) if g in q_map]
        src_cols = [q_map[ref_vars[j]] for j in obs_pos]
        out_dense = np.zeros((q_sub.n_obs, len(ref_vars)), dtype=np.float32)
        out_dense[:, obs_pos] = np.rint(np.maximum(src_csr[:, src_cols].toarray(), 0.0))
        qa = ad.AnnData(X=out_dense, obs=q_sub.obs.copy())
        qa.var_names = ref_vars
        if meta["ref_batch_key"] is None:
            qa.obs[bkey] = qry_bt

        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        t0 = time.perf_counter()
        q_model = sca.models.EXPIMAP.load_query_data(qa, str(ref_dir), freeze=True)
        q_model.train(
            n_epochs=200,
            batch_size=256,
            alpha_epoch_anneal=50,
            weight_decay=0.0,
            use_early_stopping=True,
            monitor_only_val=False,
            early_stopping_kwargs={
                "early_stopping_metric": "val_unweighted_loss",
                "threshold": 0,
                "patience": 30,
                "reduce_lr": True,
                "lr_patience": 10,
                "lr_factor": 0.1,
            },
            seed=seed,
            print_progress=False,
        )
        qry_z = q_model.get_latent(mean=True, only_active=False).astype(np.float32)
        qt = time.perf_counter() - t0
        np.save(zp, qry_z)
        metrics = _eval_query_metrics(
            ref_z,
            ref_ct,
            qry_z,
            qry_ct,
            qry_bt,
            program_names=prog_names,
            scenario=scenario,
        )
        row = {
            "scenario": scenario,
            "method": "expimap",
            "drop_frac": df,
            "seed": seed,
            "tag": tag,
            "ref_t_s": round(ref_t, 2),
            "qry_t_s": round(qt, 2),
            **metrics,
        }
        mp.write_text(json.dumps(row, indent=2))
        print(
            f"  [{scenario} s={seed}] {tag:22s} ({qt:4.1f}s) | acc={row['acc']:.4f} "
            f"f1={row['macro_f1']:.4f} q2r={row['q2r_frac']:.3f} qLISI={row['q_ilisi']:.3f}",
            flush=True,
        )


def _worker_scvi(sdir: Path, seed: int, drop_fracs: list[float], force: bool) -> None:
    import scvi
    import torch

    meta = json.loads((sdir / "split_meta.json").read_text())
    scenario = meta["scenario"]
    out_dir = sdir / f"scvi_s{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    ref = ad.read_h5ad(sdir / "ref.h5ad")
    qry_raw = ad.read_h5ad(sdir / "qry_raw.h5ad")
    ref_vars = list(ref.var_names)

    bkey = meta["ref_batch_key"] or "_single_batch"
    ref_dir = out_dir / "ref_model"
    ref_z_path = out_dir / "ref_z.npy"

    if not ref_dir.exists() or not ref_z_path.exists() or force:
        ref_run = ref.copy()
        if meta["ref_batch_key"] is None:
            ref_run.obs[bkey] = "ref_0"
        scvi.settings.seed = seed
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        t0 = time.perf_counter()
        scvi.model.SCVI.setup_anndata(ref_run, layer="counts_int", batch_key=bkey)
        model = scvi.model.SCVI(
            ref_run,
            n_layers=2,
            n_latent=30,
            gene_likelihood="nb",
            use_layer_norm="both",
            use_batch_norm="none",
            encode_covariates=True,
            deeply_inject_covariates=False,
        )
        model.train(
            max_epochs=400,
            batch_size=256,
            early_stopping=True,
            enable_progress_bar=False,
        )
        ref_z = model.get_latent_representation().astype(np.float32)
        ref_t = time.perf_counter() - t0
        model.save(str(ref_dir), overwrite=True)
        np.save(ref_z_path, ref_z)
        (out_dir / "ref_meta.json").write_text(json.dumps({"ref_t_s": round(ref_t, 2)}))
    else:
        ref_z = np.load(ref_z_path)
        ref_t = json.loads((out_dir / "ref_meta.json").read_text())["ref_t_s"]

    ref_ct = ref.obs[meta["ref_label_key"]].astype(str).to_numpy()
    qry_ct = qry_raw.obs[meta["qry_label_key"]].astype(str).to_numpy()
    qry_bt = qry_raw.obs[meta["qry_batch_key"]].astype(str).to_numpy()

    for df in drop_fracs:
        tag = f"scvi_drop{int(df * 100)}"
        zp = out_dir / f"qry_z_{tag}.npy"
        mp = out_dir / f"meta_{tag}.json"
        if zp.exists() and mp.exists() and not force:
            continue
        qa = _drop_genes_from_query(qry_raw, ref_vars, df).copy()
        qa.layers["counts_int"] = _int_counts_csr(qa.X)
        if meta["ref_batch_key"] is None:
            qa.obs[bkey] = qry_bt
        scvi.settings.seed = seed
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        t0 = time.perf_counter()
        scvi.model.SCVI.prepare_query_anndata(qa, str(ref_dir))
        q_model = scvi.model.SCVI.load_query_data(qa, str(ref_dir))
        q_model.train(
            max_epochs=200,
            batch_size=256,
            plan_kwargs={"weight_decay": 0.0},
            early_stopping=True,
            enable_progress_bar=False,
        )
        qry_z = q_model.get_latent_representation().astype(np.float32)
        qt = time.perf_counter() - t0
        np.save(zp, qry_z)
        metrics = _eval_query_metrics(
            ref_z, ref_ct, qry_z, qry_ct, qry_bt, program_names=None, scenario=scenario
        )
        row = {
            "scenario": scenario,
            "method": "scvi",
            "drop_frac": df,
            "seed": seed,
            "tag": tag,
            "ref_t_s": round(ref_t, 2),
            "qry_t_s": round(qt, 2),
            **metrics,
        }
        mp.write_text(json.dumps(row, indent=2))
        print(
            f"  [{scenario} s={seed}] {tag:22s} ({qt:4.1f}s) | acc={row['acc']:.4f} "
            f"f1={row['macro_f1']:.4f} q2r={row['q2r_frac']:.3f} qLISI={row['q_ilisi']:.3f}",
            flush=True,
        )


def _worker_scib_concat(sdir: Path, seeds: list[int]) -> None:
    import scanpy as sc
    import scib_metrics.nearest_neighbors._dataclass as _scib_nn_dc
    import umap.umap_ as _umap_mod
    from scib_metrics.benchmark import BatchCorrection, Benchmarker, BioConservation

    _orig_fss = _umap_mod.fuzzy_simplicial_set

    def _contiguous_fss(X, n_neighbors, random_state, metric, *args, **kwargs):
        if "knn_indices" in kwargs and kwargs["knn_indices"] is not None:
            kwargs["knn_indices"] = np.ascontiguousarray(kwargs["knn_indices"])
        if "knn_dists" in kwargs and kwargs["knn_dists"] is not None:
            kwargs["knn_dists"] = np.ascontiguousarray(
                kwargs["knn_dists"], dtype=np.float32
            )
        return _orig_fss(X, n_neighbors, random_state, metric, *args, **kwargs)

    _umap_mod.fuzzy_simplicial_set = _contiguous_fss
    _scib_nn_dc.fuzzy_simplicial_set = _contiguous_fss

    meta = json.loads((sdir / "split_meta.json").read_text())
    scenario = meta["scenario"]
    ref = ad.read_h5ad(sdir / "ref.h5ad")
    qry_raw = ad.read_h5ad(sdir / "qry_raw.h5ad")

    # Build concat(ref, qry) with log1p PCA on shared reference genes for PCR baseline.
    ref_vars = list(ref.var_names)
    q_map = {str(g): i for i, g in enumerate(qry_raw.var_names)}
    q_cols = [q_map[g] for g in ref_vars]
    q_sub = sp.csr_matrix(qry_raw.X, dtype=np.float32)[:, q_cols].toarray()
    tot = np.asarray(qry_raw.X.sum(axis=1)).ravel().astype(np.float64)
    ts = float(meta["ref_target_sum"] or 1e4)
    q_log = np.log1p(
        q_sub * (ts / np.where(tot > 0, tot, 1.0)).astype(np.float32)[:, None]
    )
    r_log = (
        ref.X.toarray() if sp.issparse(ref.X) else np.asarray(ref.X, dtype=np.float32)
    )

    cat_x = np.vstack([r_log, q_log])
    obs_cat = pd.DataFrame(
        {
            "batch": np.concatenate(
                [
                    ref.obs[meta["ref_batch_key"]].astype(str).to_numpy(),
                    qry_raw.obs[meta["qry_batch_key"]].astype(str).to_numpy(),
                ]
            ),
            "label": np.concatenate(
                [
                    ref.obs[meta["ref_label_key"]].astype(str).to_numpy(),
                    qry_raw.obs[meta["qry_label_key"]].astype(str).to_numpy(),
                ]
            ),
        }
    )
    cat = ad.AnnData(X=cat_x, obs=obs_cat)
    sc.pp.pca(cat, n_comps=30, random_state=0)

    rows = []
    for seed in seeds:
        emb_keys = ["X_pca"]
        key_map = {"X_pca": "unintegrated_pca"}
        specs = [
            (
                "pathvelo",
                sdir / f"pathvelo_s{seed}" / "ref_z.npy",
                sdir / f"pathvelo_s{seed}" / "qry_z_pathvelo_drop0.npy",
            ),
            (
                "pathvelo_zeroshot",
                sdir / f"pathvelo_s{seed}" / "ref_z.npy",
                sdir / f"pathvelo_s{seed}" / "qry_z_pathvelo_zeroshot.npy",
            ),
            (
                "expimap",
                sdir / f"expimap_s{seed}" / "ref_z.npy",
                sdir / f"expimap_s{seed}" / "qry_z_expimap_drop0.npy",
            ),
            (
                "scvi",
                sdir / f"scvi_s{seed}" / "ref_z.npy",
                sdir / f"scvi_s{seed}" / "qry_z_scvi_drop0.npy",
            ),
        ]
        for m_name, rp, qp in specs:
            if rp.exists() and qp.exists():
                k = f"X_{m_name}_s{seed}"
                cat.obsm[k] = np.vstack([np.load(rp), np.load(qp)]).astype(np.float32)
                emb_keys.append(k)
                key_map[k] = m_name

        bm = Benchmarker(
            cat,
            batch_key="batch",
            label_key="label",
            embedding_obsm_keys=emb_keys,
            pre_integrated_embedding_obsm_key="X_pca",
            bio_conservation_metrics=BioConservation(),
            batch_correction_metrics=BatchCorrection(),
            n_jobs=8,
        )
        bm.benchmark()
        df = bm.get_results(min_max_scale=False)
        for k, m_name in key_map.items():
            if k not in df.index:
                continue
            row: dict[str, object] = {
                "scenario": scenario,
                "method": m_name,
                "seed": seed,
            }
            for col in df.columns:
                try:
                    row[str(col)] = float(df.loc[k, col])
                except (TypeError, ValueError):
                    pass
            rows.append(row)
        for k in emb_keys:
            if k != "X_pca":
                del cat.obsm[k]

    out_df = pd.DataFrame(rows)
    out_df.to_csv(sdir / "scib_concat_per_seed.csv", index=False)
    print(
        f"  [{scenario}] Saved {sdir / 'scib_concat_per_seed.csv'} ({len(out_df)} rows)",
        flush=True,
    )


def _run_subproc(python_bin: str, args: list[str]) -> None:
    subprocess.run([python_bin, str(Path(__file__).resolve()), *args], check=True)


def _aggregate(scenarios: list[str], work_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    q_rows = []
    scib_dfs = []
    for sc_name in scenarios:
        sdir = work_dir / sc_name
        for p in sorted(sdir.glob("*/meta_*.json")):
            if p.name != "ref_meta.json":
                q_rows.append(json.loads(p.read_text()))
        sp_csv = sdir / "scib_concat_per_seed.csv"
        if sp_csv.exists():
            scib_dfs.append(pd.read_csv(sp_csv))

    if q_rows:
        qdf = pd.DataFrame(q_rows)
        qdf.to_csv(out_dir / "query_mapping_per_seed.csv", index=False)
        num_cols = [
            c
            for c in qdf.columns
            if c not in ("scenario", "method", "drop_frac", "seed", "tag")
        ]
        sum_rows = []
        for (sc_name, method, df_val), grp in qdf.groupby(
            ["scenario", "method", "drop_frac"], sort=False
        ):
            row: dict[str, object] = {
                "scenario": sc_name,
                "method": method,
                "drop_frac": df_val,
                "n_seeds": len(grp),
            }
            for col in num_cols:
                vals = grp[col].dropna().to_numpy(dtype=np.float64)
                if len(vals):
                    row[f"{col}_mean"] = round(float(vals.mean()), 4)
                    row[f"{col}_sd"] = round(float(vals.std(ddof=0)), 4)
            sum_rows.append(row)
        sdf = pd.DataFrame(sum_rows)
        sdf.to_csv(out_dir / "query_mapping_summary.csv", index=False)
        print("\n=== Query-Mapping Summary (mean ± SD) ===", flush=True)
        show = [
            c
            for c in (
                "scenario",
                "method",
                "drop_frac",
                "acc_mean",
                "macro_f1_mean",
                "q2r_frac_mean",
                "q_ilisi_mean",
                "ifn_best_abs_d_mean",
                "ifn_best_abs_d_cd14_mono_mean",
                "ifn_ab_signed_d_mean",
                "smarter_acc_mean",
                "qry_t_s_mean",
            )
            if c in sdf.columns
        ]
        print(sdf[show].to_string(index=False), flush=True)

    if scib_dfs:
        cdf = pd.concat(scib_dfs, ignore_index=True)
        cdf.to_csv(out_dir / "query_scib_concat_per_seed.csv", index=False)
        num_cols = [c for c in cdf.columns if c not in ("scenario", "method", "seed")]
        csum = []
        for (sc_name, method), grp in cdf.groupby(["scenario", "method"], sort=False):
            row = {"scenario": sc_name, "method": method, "n_seeds": len(grp)}
            for col in num_cols:
                vals = grp[col].dropna().to_numpy(dtype=np.float64)
                if len(vals):
                    row[f"{col}_mean"] = round(float(vals.mean()), 4)
                    row[f"{col}_sd"] = round(float(vals.std(ddof=0)), 4)
            csum.append(row)
        csdf = pd.DataFrame(csum)
        csdf.to_csv(out_dir / "query_scib_concat_summary.csv", index=False)
        print("\n=== concat(ref, query) scIB-metrics Summary ===", flush=True)
        show = [
            c
            for c in (
                "scenario",
                "method",
                "Total_mean",
                "Total_sd",
                "Bio conservation_mean",
                "Batch correction_mean",
            )
            if c in csdf.columns
        ]
        print(csdf[show].to_string(index=False), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="3-seed query-to-reference mapping benchmark."
    )
    ap.add_argument(
        "--scenarios", nargs="+", choices=ALL_SCENARIOS, default=ALL_SCENARIOS
    )
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument(
        "--methods",
        nargs="+",
        choices=["pathvelo", "expimap", "scvi"],
        default=["pathvelo", "expimap", "scvi"],
    )
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--peer-python", type=str, default=None)
    ap.add_argument("--scvi-python", type=str, default=None)
    ap.add_argument("--scarches-python", type=str, default=None)
    ap.add_argument("--eval-python", type=str, default=None)
    ap.add_argument("--only-eval", action="store_true")
    ap.add_argument("--force", action="store_true")
    # Internal worker dispatch
    ap.add_argument(
        "--worker", choices=["expimap", "scvi", "scib_concat"], default=None
    )
    ap.add_argument("--worker-sdir", type=Path, default=None)
    ap.add_argument("--worker-seed", type=int, default=0)
    ap.add_argument("--worker-drops", type=float, nargs="+", default=[0.0])
    args = ap.parse_args()

    if args.worker == "expimap":
        _worker_expimap(
            args.worker_sdir, args.worker_seed, args.worker_drops, args.force
        )
        return
    if args.worker == "scvi":
        _worker_scvi(args.worker_sdir, args.worker_seed, args.worker_drops, args.force)
        return
    if args.worker == "scib_concat":
        _worker_scib_concat(args.worker_sdir, args.seeds)
        return

    scvi_py = args.scvi_python or args.peer_python or sys.executable
    scarches_py = args.scarches_python or args.peer_python or sys.executable
    eval_py = args.eval_python or args.peer_python or sys.executable

    for sc_name in args.scenarios:
        sdir = _prepare_split(sc_name, args.data_dir, args.work_dir)
        drops = (
            (0.0, 0.10, 0.20)
            if sc_name in ("immune_lso", "pancreas_smarter_celseq2")
            else (0.0,)
        )
        if not args.only_eval:
            for seed in args.seeds:
                if "pathvelo" in args.methods:
                    _run_pathvelo_scenario(
                        sdir, seed, drop_fracs=drops, force=args.force
                    )
                if "expimap" in args.methods:
                    _run_subproc(
                        scarches_py,
                        [
                            "--worker",
                            "expimap",
                            "--worker-sdir",
                            str(sdir),
                            "--worker-seed",
                            str(seed),
                            "--worker-drops",
                            *[str(d) for d in drops],
                            *(["--force"] if args.force else []),
                        ],
                    )
                if "scvi" in args.methods:
                    _run_subproc(
                        scvi_py,
                        [
                            "--worker",
                            "scvi",
                            "--worker-sdir",
                            str(sdir),
                            "--worker-seed",
                            str(seed),
                            "--worker-drops",
                            *[str(d) for d in drops],
                            *(["--force"] if args.force else []),
                        ],
                    )
        if sc_name in ("immune_lso", "pancreas_smarter_celseq2", "lung_lso"):
            _run_subproc(
                eval_py,
                [
                    "--worker",
                    "scib_concat",
                    "--worker-sdir",
                    str(sdir),
                    "--seeds",
                    *[str(s) for s in args.seeds],
                ],
            )

    _aggregate(args.scenarios, args.work_dir, args.out_dir)


if __name__ == "__main__":
    main()
