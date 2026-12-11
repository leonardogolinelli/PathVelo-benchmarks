# PathVelo Benchmarks

Reproducibility scripts, unified evaluators, and frozen environment lockfiles for
the PathVelo preprint (*"Mapping program-level transcriptional dynamics across
development with PathVelo"*).

- **Core PathVelo package:** [leonardogolinelli/PathVelo](https://github.com/leonardogolinelli/PathVelo) (MIT license)

## Setup

1. Install **PathVelo** and benchmark dependencies using the frozen lockfiles in
   [`envs/`](envs/):

   | Environment | Python | Methods | Lockfile |
   | --- | --- | --- | --- |
   | `pathvelo-gpu` | 3.11 | PathVelo, scVelo, shared evaluator | [`envs/pathvelo-gpu.txt`](envs/pathvelo-gpu.txt) |
   | `velobench` | 3.10 | `scVelo`, `veloVI`, `Dynamo 1.4.1` | [`envs/velobench.txt`](envs/velobench.txt) |
   | `velobench-utv` | 3.10 | `UniTVelo 0.2.5.2` | [`envs/velobench-utv.txt`](envs/velobench-utv.txt) |
   | `velobench-c2f` | 3.9 | `cell2fate`, `cellDancer 1.1.7` | [`envs/velobench-c2f.txt`](envs/velobench-c2f.txt) |
   | `velobench-rgv` | 3.10 | `RegVelo 1.0`, `CellRank` GPCCA CRISPR eval | [`envs/velobench-rgv.txt`](envs/velobench-rgv.txt) |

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

### Metabolic-labeling benchmarks (`benchmarks/labeling/`)
- `run_dynamo.py` — `Dynamo 1.4.1` metabolic-labeling runner on scEU-seq RPE1-FUCCI, scNT-seq neurons, and scEU-seq intestinal organoids.
- `benchmark_labeling_matched.py` — unified shared-graph head-to-head comparison of PathVelo `mode="labeling"` vs. splicing and `Dynamo 1.4.1`.
- `benchmark_labeling_and_sparse_gmt.py` — sparse-GMT `n_unannotated=16` rescue (WikiPathways) and metabolic-labeling / cycle-diagnostic benchmarks.

### Orthogonal residual gene-program benchmarks (`benchmarks/residual/`)
- `benchmark_residual_suite.py` — shipped raw-verified Horn `fit_residual_programs("auto")` 14-dataset, pure Poisson noise, and 4-module held-out recovery benchmark.
- `benchmark_residual_vs_pca_nmf.py` — residual GP vs. PCA/NMF baselines and generic MSigDB Hallmark discovery benchmark.

### Perturbation & CRISPR benchmarks (`benchmarks/perturbation/`)
- `zebrafish_eval_utils.py`, `run_pathvelo_zebrafish.py`, `run_regvelo_official.py`, `eval_crispr_19ko.py` — matched 19-KO and 20-KO zebrafish neural crest CRISPR benchmark against official hard-GRN `RegVelo 1.0`.
- `pancreas_fate_redirection.py`, `pancreas_68gp_null.py` — GRN-free absorbing Markov fate redirection and unified 5-seed 68-program single-program clamp null on mouse pancreas.
- `export_crispr_ko_table.py` — per-KO pigment depletion table read by `make_figures.py` (run after `run_pathvelo_zebrafish.py`).

### Publication figures (`benchmarks/figures/`)
- `make_figures.py` — generates the benchmark, atlas, labeling, residual and perturbation figures from saved JSON/NPZ outputs (not every manuscript figure; stream, direction and program-trend panels are not covered here).

## License

MIT
