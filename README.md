# PathVelo Benchmarks

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25304640-blue.svg)](https://doi.org/10.5281/zenodo.25304640)

Reproducibility scripts, unified evaluators, and frozen environment lockfiles for
the PathVelo preprint (*"Mapping program-level transcriptional dynamics across
development with PathVelo"*).

- **Preprint:** [doi:10.5281/zenodo.25304640](https://doi.org/10.5281/zenodo.25304640)
- **Core PathVelo package:** [leonardogolinelli/PathVelo](https://github.com/leonardogolinelli/PathVelo) · [PyPI (`pip install pathvelo`)](https://pypi.org/project/pathvelo/) (MIT license)

## Setup

1. Install **PathVelo** and benchmark dependencies using the frozen lockfiles in
   [`envs/`](envs/):

   | Environment | Python | Methods | Lockfile |
   | --- | --- | --- | --- |
   | `pathvelo-gpu` | 3.11 | PathVelo (`v0.15.0`), scVelo, shared evaluator | [`envs/pathvelo-gpu.txt`](envs/pathvelo-gpu.txt) |
   | `velobench` | 3.10 | `scVelo`, `veloVI`, `Dynamo 1.4.1` | [`envs/velobench.txt`](envs/velobench.txt) |
   | `velobench-utv` | 3.10 | `UniTVelo 0.2.5.2` | [`envs/velobench-utv.txt`](envs/velobench-utv.txt) |
   | `velobench-c2f` | 3.9 | `cell2fate`, `cellDancer 1.1.7` | [`envs/velobench-c2f.txt`](envs/velobench-c2f.txt) |
   | `velobench-rgv` | 3.10 | `RegVelo 1.0`, `CellRank` GPCCA CRISPR eval | [`envs/velobench-rgv.txt`](envs/velobench-rgv.txt) |
   | `exprbench` | 3.11 | `scVI 1.4.2`, `expiMap` (`scArches 0.6.1`), `scib-metrics 0.5.10` (Preprint v2 expression benchmarks) | [`envs/exprbench.txt`](envs/exprbench.txt) |

   Create each environment with `conda` and pass the matching PyTorch wheel index so `+cu121` / `+cu113` tags resolve directly:

   ```bash
   conda create -n pathvelo-gpu python=3.11 -y
   conda run -n pathvelo-gpu pip install --extra-index-url https://download.pytorch.org/whl/cu121 -r envs/pathvelo-gpu.txt

   conda create -n velobench python=3.10 -y
   conda run -n velobench pip install --extra-index-url https://download.pytorch.org/whl/cu121 -r envs/velobench.txt

   conda create -n velobench-utv python=3.10 -y
   conda run -n velobench-utv pip install -r envs/velobench-utv.txt

   conda create -n velobench-c2f python=3.9 -y
   conda run -n velobench-c2f pip install --extra-index-url https://download.pytorch.org/whl/cu113 -r envs/velobench-c2f.txt

   conda create -n velobench-rgv python=3.10 -y
   conda run -n velobench-rgv pip install --extra-index-url https://download.pytorch.org/whl/cu121 -r envs/velobench-rgv.txt

   # Optional Preprint v2 expression integration & query-mapping peer environment:
   conda create -n exprbench python=3.11 -y
   conda run -n exprbench pip install --extra-index-url https://download.pytorch.org/whl/cu121 -r envs/exprbench.txt
   ```

   *(CPU / macOS single-dataset smoke tests: the lockfiles above pin Linux CUDA wheels to reproduce the exact GPU benchmark environment. To smoke-test `PathVelo` + `scVelo` on CPU without CUDA wheels, install a `"torch>=2.1"` CPU wheel + `pip install "pathvelo[examples]" "pandas<3"` (`scvelo 0.3.4`'s dynamical mode requires `pandas<3`), run `prepare_core_datasets.py --only pancreas` and `prepare_gene_sets.py`, then run `python benchmarks/baselines/run_pathvelo.py --datasets pancreas` directly in that virtualenv.)*

2. Download all public benchmark datasets and assemble gene-set panels into the
   benchmark working directory (defaults to the repo root, or override with
   `export PATHVELO_BENCH_ROOT=/path/to/workdir`):

   ```bash
   # In the primary `pathvelo-gpu` environment:
   python benchmarks/common/prepare_gene_sets.py      # Enrichr GMTs + general_panel / pancreas_panel
   python benchmarks/common/prepare_core_datasets.py  # 6 core scVelo datasets (Pancreas, BoneMarrow, Gastrulation, DentateGyrus)
   bash benchmarks/common/fetch_huang_datasets.sh     # Held-out Huang et al. datasets (Zenodo 18205008)
   python benchmarks/common/prepare_labeling_data.py  # GEO GSE141851 neurons + GSE128365 organoids

   # In the `velobench-rgv` environment (for the zebrafish CRISPR benchmark):
   python benchmarks/common/prepare_zebrafish_data.py # regvelo.datasets zebrafish_nc, zebrafish_perturb, zebrafish_grn
   ```

   Every script is idempotent (skips files already present unless `--force` is
   passed) and writes directly into `$PATHVELO_BENCH_ROOT/{gene_sets,data,cache}/`.

## Repository layout

### Shared infrastructure (`benchmarks/common/`)
- `paths.py` — centralized `PATHVELO_BENCH_ROOT` and optional `PATHVELO_SRC` resolution.
- `eval_common.py` — unified CBDir (`score`, `reverse`, anti-symmetric `net`), `ICVCoh`, antisymmetric Helmholtz–Hodge pseudotime, shared-gene subset, and $W^+$ projection evaluators.
- `huang_loader.py`, `datasets_14.py`, `gastrulation_atlas.py` — dataset loaders and canonical lineage transition registries (15 datasets including the 89,267-cell mouse gastrulation atlas).
- `prepare_gene_sets.py` — downloads Enrichr GMT libraries and assembles `general_panel.gmt` and `pancreas_panel.gmt`.
- `prepare_core_datasets.py` — downloads the 6 core `scvelo.datasets` `.h5ad` files (`pancreas`, `bonemarrow`, `erythroid_full`, `gastrulation_e75`, `gastrulation_atlas`, `dentategyrus`).
- `fetch_huang_datasets.sh` — downloads the held-out Huang et al. (Zenodo 18205008) `.h5ad` files (`forebrain`, `retina`, `hindbrain_pons`, `small_intestine`, `hematopoiesis`, `dentategyrus`, `scnt_neurons`, `fucci_rpe1`, `rpe_phase`, `pbmc68k_ctrl`).
- `prepare_labeling_data.py` — downloads raw GEO count tables (GSE141851, GSE128365) and builds `cache/labeling/scnt_neurons_4su.h5ad` and `cache/labeling/sceu_organoid.h5ad`.
- `prepare_zebrafish_data.py` — downloads `zebrafish_nc.h5ad`, `zebrafish_perturb.h5ad`, and `zebrafish_grn.csv` via `regvelo.datasets` (`velobench-rgv` env).

### 15-dataset × 7-peer-family benchmarks (`benchmarks/baselines/`)
- `run_pathvelo.py`, `run_velovi.py`, `run_celldancer.py`, `run_unitvelo.py`, `run_cell2fate.py`, `run_regvelo.py` — Stage-1 runners across all 15 datasets.
- `run_all15.sh` — sequential orchestrator across the five isolated conda environments.
- `evaluate_all.py` — aggregates standardized `.npz` velocity outputs across all methods and 3 seeds.
- `rescore_hodge_stats.py`, `rescore_atlas_hodge.py` — unified antisymmetric Helmholtz–Hodge rescoring and paired Wilcoxon/Holm statistics.
- `plot_baselines.py` — baseline benchmark plots.

### Fairness, negative controls, and reproducibility audits (`benchmarks/controls/`)
- `fairness_and_shuffled.py` — strictly pooled single-panel (`general_panel.gmt`) fairness and size/overlap-matched `mask_shuffled` controls.
- `pbmc_null_expanded.py` — expanded 3-panel (`GO_BP`, `Reactome`, `general_panel`) mature PBMC 68k negative control.
- `reproducibility_audit.py` — separate-kNN out-of-sample bi-CV and reproducibility audits.
- `supplementary_audits.py` — shared-gene parity, $W^+$ projection parity, atlas `pinv`/`jvp` checks, and supplementary figure/table regeneration.
- `top_velocity_programs.py` — unbiased per-stage top `velocity_gp` ranking on mouse pancreas.
- `program_contributions_audit.py` — exact additive per-gene attributions (`program_contributions`) for mouse pancreas and three-batch erythroid (Supplementary Table S12).

### Metabolic-labeling benchmarks (`benchmarks/labeling/`)
- `run_dynamo.py` — `Dynamo 1.4.1` metabolic-labeling runner on scEU-seq RPE1-FUCCI, scNT-seq neurons, and scEU-seq intestinal organoids.
- `benchmark_labeling_matched.py` — unified shared-graph head-to-head comparison of PathVelo `mode="labeling"` vs. splicing and `Dynamo 1.4.1`.
- `benchmark_labeling_and_sparse_gmt.py` — sparse-GMT `n_unannotated=16` rescue (WikiPathways) and metabolic-labeling / cycle-diagnostic benchmarks.

### Orthogonal residual gene-program benchmarks (`benchmarks/residual/`)
- `benchmark_residual_suite.py` — shipped raw-verified Horn `fit_residual_programs("auto")` 14-dataset, pure Poisson noise, and 4-module held-out recovery benchmark.
- `benchmark_residual_vs_pca_nmf.py` — residual GP vs. PCA/NMF baselines and generic MSigDB Hallmark discovery benchmark.

### Perturbation & CRISPR benchmarks (`benchmarks/perturbation/`)
- `zebrafish_eval_utils.py`, `run_pathvelo_zebrafish.py`, `run_regvelo_official.py`, `eval_crispr_19ko.py` — matched 19-KO and 20-KO zebrafish neural crest CRISPR benchmark against official hard-GRN `RegVelo 1.0`.
- `pancreas_68gp_null.py` — 5-seed GRN-free absorbing Markov fate redirection (`results/perturb_biology_showcase.json`) and unified 68-program single-program clamp null (`results/phase2_pancreas_all68_clamps.json`) read by `make_figures.py`.
- `pancreas_fate_redirection.py` — standalone 1-seed exploratory fate-redirection script (`results/perturb_biology_showcase_1seed.json`) and shared Markov absorption helpers.
- `export_crispr_ko_table.py` — per-KO pigment depletion table (`results/check1_crispr_per_ko.json`) read by `make_figures.py` (run after `run_pathvelo_zebrafish.py`).

### Expression-only atlas integration, query-to-reference mapping & interpretability (`benchmarks/expression_integration/`)
- `prepare_atlases.py` — downloads the three official scIB human atlases (Immune, Pancreas, Lung) and Kang et al. (2018) IFN-$\beta$ PBMCs.
- `benchmark_integration.py` — 3-atlas × 3-seed integration benchmark (`PathVelo v0.18.0`, `expiMap`, `scVI`, `PCA`) with exact Reactome HVG/mask parity, official `scib-metrics`, and optional compact reference checkpoint export (`--export-references`).
- `benchmark_query_mapping.py` — 5-scenario × 3-seed leak-free query-to-reference mapping benchmark (`PathVelo.load_reference().map_query()` vs. `expiMap/scArches` and `scVI/scArches`), including 0%/10%/20% missing-HVG curves, `prior="standard_normal"` perturbation transfer, and `concat(ref, query)` `scib-metrics`.
- `benchmark_kang_ifn.py` — 3-seed Kang 2018 IFN-$\beta$ Reactome ranking, MSigDB Hallmark held-out IFN orthogonal residual discovery (`fit_residual_programs("auto")`), and size/overlap-matched `mask_shuffled` controls.
- `tables/` & `README.md` — verified 3-seed per-seed and mean ± SD CSV/JSON tables and full summary (see [`benchmarks/expression_integration/README.md`](benchmarks/expression_integration/README.md)).

### Publication figures (`benchmarks/figures/`)
- `make_figures.py` — generates the benchmark, atlas, labeling, residual and perturbation figures from saved JSON/NPZ outputs (not every manuscript figure; stream, direction and program-trend panels are not covered here). Note that saved `.npz`/JSON keys `lineagevi_gene`, `lineagevi_pinv`, and `lineagevi_jvp` denote `PathVelo (gene)`, `PathVelo (pinv)`, and `PathVelo (jvp)`.

## End-to-end reproduction order

After running the dataset download scripts above, execute the benchmark stages in this order before calling `make_figures.py` (for a quick single-dataset smoke test of Stage 1, run `python benchmarks/baselines/run_pathvelo.py --datasets pancreas`):

```bash
# 1. Stage-1 15-dataset baselines across all 5 environments + unified Hodge rescoring
bash benchmarks/baselines/run_all15.sh
conda run -n pathvelo-gpu python benchmarks/baselines/evaluate_all.py
conda run -n pathvelo-gpu python benchmarks/baselines/rescore_hodge_stats.py
conda run -n pathvelo-gpu python benchmarks/baselines/rescore_atlas_hodge.py

# 2. Controlled ablations & expanded PBMC 68k negative control
conda run -n pathvelo-gpu python benchmarks/controls/fairness_and_shuffled.py
conda run -n pathvelo-gpu python benchmarks/controls/pbmc_null_expanded.py

# 3. Metabolic-labeling head-to-head vs. Dynamo 1.4.1
conda run -n pathvelo-gpu python benchmarks/labeling/benchmark_labeling_matched.py --step pathvelo
conda run -n velobench python benchmarks/labeling/benchmark_labeling_matched.py --step dynamo
conda run -n pathvelo-gpu python benchmarks/labeling/benchmark_labeling_matched.py --step score

# 4. Orthogonal residual gene-program & PCA/NMF benchmarks
conda run -n pathvelo-gpu python benchmarks/residual/benchmark_residual_vs_pca_nmf.py

# 5. Zebrafish CRISPR & 5-seed pancreas/bone-marrow pathway perturbation benchmarks
conda run -n pathvelo-gpu python benchmarks/perturbation/run_pathvelo_zebrafish.py
conda run -n velobench-rgv python benchmarks/perturbation/run_regvelo_official.py
conda run -n velobench-rgv python benchmarks/perturbation/eval_crispr_19ko.py
conda run -n velobench-rgv python benchmarks/perturbation/export_crispr_ko_table.py
conda run -n pathvelo-gpu python benchmarks/perturbation/pancreas_68gp_null.py

# 6. Render Figures 2, 3, 4, 6, 7, and 8 into figures/
conda run -n pathvelo-gpu python benchmarks/figures/make_figures.py

# 7. Mode="expression" 3-atlas integration, query mapping & Kang IFN-beta benchmarks (Preprint v2; pathvelo>=0.18.0)
PEER_PY=$(conda run -n exprbench which python)
conda run -n pathvelo-gpu python benchmarks/expression_integration/prepare_atlases.py
conda run -n pathvelo-gpu python benchmarks/expression_integration/benchmark_integration.py --atlases immune pancreas lung --seeds 0 1 2 --peer-python "$PEER_PY"
conda run -n pathvelo-gpu python benchmarks/expression_integration/benchmark_query_mapping.py --seeds 0 1 2 --peer-python "$PEER_PY"
conda run -n pathvelo-gpu python benchmarks/expression_integration/benchmark_kang_ifn.py --seeds 0 1 2
```

## Citation

If you use these benchmarks or PathVelo in your research, please cite the preprint:

> Golinelli, L. (2026). *Mapping program-level transcriptional dynamics across development with PathVelo*. Zenodo. https://doi.org/10.5281/zenodo.25304640

```bibtex
@misc{golinelli2026pathvelo,
  author       = {Golinelli, Leonardo},
  title        = {Mapping program-level transcriptional dynamics across development with {PathVelo}},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25304640},
  url          = {https://doi.org/10.5281/zenodo.25304640}
}
```

## License

MIT
