"""Check 1 (Part A — `pathvelo-gpu` env): Fit PathVelo on RegVelo's `zebrafish_nc` (697 cells)
using the exact same `zebrafish_grn.csv` converted into a TF-regulon GMT, and save baseline +
perturbed velocities across all 19 real CRISPR knockout groups for unified CellRank GPCCA
depletion-score benchmarking against official RegVelo 1.0 (Part B).
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
from benchmarks.common.paths import BENCH_ROOT as _BENCH_ROOT, SCRATCH_DIR as _SCRATCH_DIR  # noqa: E402

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import torch

import pathvelo as pv

warnings.filterwarnings("ignore")

ROOT = _BENCH_ROOT
CACHE = ROOT / "cache/regvelo_perturb"
OUT = CACHE / "lvi_zebrafish_outputs.npz"

# All 19 experimental CRISPR sgRNA groups from `zebrafish_perturb.h5ad` whose TFs exist in zebrafish_nc
CRISPR_GROUPS: dict[str, list[str]] = {
    "mitfa": ["mitfa"],
    "tfec": ["tfec"],
    "mitfa_tfec": ["mitfa", "tfec"],
    "mitfa_tfec_tfeb": ["mitfa", "tfec", "tfeb"],
    "tfec_mitfa_bhlhe40": ["tfec", "mitfa", "bhlhe40"],
    "fli1a": ["fli1a"],
    "ets1": ["ets1"],
    "elk3": ["elk3"],
    "etv2": ["etv2"],
    "erf": ["erf"],
    "elf1": ["elf1"],
    "erf_erfl3": ["erf", "erfl3"],
    "fli1a_elk3": ["fli1a", "elk3"],
    "fli1a_etv2": ["fli1a", "etv2"],
    "fli1a_erf_erfl3": ["fli1a", "erf", "erfl3"],
    "nr2f2": ["nr2f2"],
    "nr2f5": ["nr2f5"],
    "rarga": ["rarga"],
    "rxraa": ["rxraa"],
    "ebf3a": ["ebf3a"],
}


def main():
    ad = sc.read_h5ad(CACHE / "zebrafish_nc.h5ad")
    grn = pd.read_csv(CACHE / "zebrafish_grn.csv", index_col=0)

    # Convert zebrafish_grn (rows = TFs, cols = target genes) into a TF-regulon GMT dict.
    # Include the TF itself in its own regulon so the regulon latent directly tracks TF + targets.
    tf_gmt: dict[str, list[str]] = {}
    ad_genes = set(ad.var_names)
    for tf in grn.index:
        row = grn.loc[tf]
        targets = [g for g in row.index[row.to_numpy() != 0] if g in ad_genes]
        if tf in ad_genes and tf not in targets:
            targets = [tf] + targets
        if len(targets) >= 5:
            tf_gmt[str(tf)] = targets
    print(f"Built TF-regulon GMT: {len(tf_gmt)} regulons", flush=True)

    # Preprocess keeping up to 3,000 HVGs so all CRISPR TFs and their target genes are well represented
    pv.pp.preprocess(
        ad,
        tf_gmt,
        n_top_genes=3000,
        min_shared_counts=10,
        min_genes_per_program=5,
        n_unannotated=0,
    )
    print(f"Preprocessed zebrafish_nc: {ad.n_obs} cells x {ad.n_vars} genes, {len(ad.uns['terms'])} TF regulons", flush=True)

    model = pv.PathVelo(ad, seed=0)
    model.fit(verbose=False)
    base = model.get_outputs()

    # Verify baseline directional sanity against real embryonic somite stage (3ss -> 21-22ss)
    model.annotate(ad)
    df_pt = pv.tl.pseudotime(ad, space="program", n_neighbors=20)
    stage_map = {"3ss": 3, "6-7ss": 6.5, "10ss": 10, "12-13ss": 12.5, "17-18ss": 17.5, "21-22ss": 21.5}
    st = ad.obs["stage"].astype(str).map(stage_map).to_numpy(float)
    from scipy.stats import spearmanr
    rho_st = float(spearmanr(df_pt["pathvelo_pseudotime"].to_numpy(float), st).statistic)
    print(f"PathVelo zebrafish_nc baseline Hodge PT vs real somite stage rho = {rho_st:+.3f}", flush=True)

    # Save baseline matrices
    save_dict: dict[str, np.ndarray] = {
        "obs_names": np.asarray(list(ad.obs_names), dtype=object),
        "var_names": np.asarray(list(ad.var_names), dtype=object),
        "program_names": np.asarray(list(model.program_names), dtype=object),
        "Ms": np.asarray(ad.layers["Ms"], dtype=np.float32),
        "Mu": np.asarray(ad.layers["Mu"], dtype=np.float32),
        "X_pca": np.asarray(ad.obsm["X_pca"], dtype=np.float32),
        "base_vs": base["velocity"].astype(np.float32),
        "base_vtot": (base["velocity"] + base["velocity_u"]).astype(np.float32),
        "base_z": base["latent"].astype(np.float32),
        "base_vgp": base["velocity_gp"].astype(np.float32),
        "base_stage_rho": np.float64(rho_st),
    }

    # Precompute 1st-percentile low floor per program for proper downward KO clamp
    z_base = base["latent"]
    z_q01 = np.quantile(z_base, 0.01, axis=0).astype(np.float32)
    z_q01_t = torch.from_numpy(z_q01).to(model.device)
    c_ratio = model.module.capture_ratio.detach().cpu().numpy()
    inv_t = float(1.0 / model.module.time_scale.item())
    u_all = np.asarray(ad.layers["Mu"], dtype=np.float32)
    s_all = np.asarray(ad.layers["Ms"], dtype=np.float32)

    all_cells = np.arange(ad.n_obs)
    available_genes = set(model.var_names)
    available_progs = set(model.program_names)
    meta_groups = {}

    for grp, tfs in CRISPR_GROUPS.items():
        g_pres = [t for t in tfs if t in available_genes]
        p_pres = [t for t in tfs if t in available_progs]
        meta_groups[grp] = {"tfs": tfs, "genes_present": g_pres, "progs_present": p_pres}

        # 1 & 2: Current API perturb_genes(value=0.0) -> vs and vtot (vu + vs)
        if g_pres:
            res_g = model.perturb_genes(g_pres, value=0.0)
            save_dict[f"pgene_vs__{grp}"] = res_g.after["velocity"].astype(np.float32)
            save_dict[f"pgene_vtot__{grp}"] = (res_g.after["velocity"] + res_g.after["velocity_u"]).astype(np.float32)

        # 3: Current API perturb_programs(value=0.0) -> vs
        if p_pres:
            res_p0 = model.perturb_programs(p_pres, value=0.0)
            save_dict[f"pprog0_vs__{grp}"] = res_p0.after["velocity"].astype(np.float32)

            # 4, 5, 6, 7: Upgraded downward KO clamp z_p <- min(z_p, q01)
            cols = [model.program_names.index(p) for p in p_pres]

            def _clamp_down(lat: torch.Tensor, _cols=cols) -> torch.Tensor:
                for c_idx in _cols:
                    lat[:, c_idx] = torch.minimum(lat[:, c_idx], z_q01_t[c_idx])
                return lat

            aft = model._run(all_cells, edit_latent=_clamp_down)
            save_dict[f"pprogc_vs__{grp}"] = aft["velocity"].astype(np.float32)
            save_dict[f"pprogc_vtot__{grp}"] = (aft["velocity"] + aft["velocity_u"]).astype(np.float32)
            save_dict[f"pprogc_vgp__{grp}"] = aft["velocity_gp"].astype(np.float32)
            # 1-step alpha-aware spliced velocity: u_next = max(u + dt * vu_pert, 0), vs_1step = (beta/c)*u_next - gamma*s
            # Choose adaptive dt so median |dt * vu| matches ~25% of u scale
            dt = 0.5 / max(inv_t, 1e-6)
            u_next = np.maximum(u_all + dt * aft["velocity_u"], 0.0)
            vs_1step = (aft["beta"] / c_ratio[None, :]) * u_next - aft["gamma"] * s_all
            save_dict[f"pprogc_vs1step__{grp}"] = vs_1step.astype(np.float32)

    np.savez_compressed(OUT, **save_dict)
    (CACHE / "lvi_zebrafish_groups.json").write_text(json.dumps(meta_groups, indent=2))
    n_g = sum(1 for v in meta_groups.values() if v["genes_present"])
    n_p = sum(1 for v in meta_groups.values() if v["progs_present"])
    print(f"Saved {OUT} ({n_g}/{len(CRISPR_GROUPS)} gene-KOs, {n_p}/{len(CRISPR_GROUPS)} regulon-KOs)", flush=True)


if __name__ == "__main__":
    main()
