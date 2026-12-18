# Mode=`"expression"` Atlas Integration & Query-to-Reference Benchmarks (Preprint v2)

Reproducible scripts for evaluating PathVelo (`v0.18.0+`, `mode="expression"`) against
`expiMap` (`scArches 0.6.1`, NB masked pathway baseline) and `scVI` (`scvi-tools 1.4.2`,
30-D unconstrained nonlinear NB reference) across three canonical human scIB atlases and
Kang et al. (2018) IFN-$\beta$ PBMCs.

## Environment setup

Keep the frozen Preprint v1 velocity environments untouched and create one isolated
environment for `scvi-tools`, `scArches`, and `scib-metrics`:

```bash
conda create -n exprbench python=3.11 -y
conda run -n exprbench pip install --extra-index-url https://download.pytorch.org/whl/cu121 -r envs/exprbench.txt
```

## 1. Download public datasets

Downloads the three official scIB human atlases (`doi:10.6084/m9.figshare.12420968.v8`)
and Kang et al. (2018) IFN-$\beta$ PBMCs into `$PATHVELO_BENCH_ROOT/data/expression/`:

```bash
conda run -n pathvelo-gpu python benchmarks/expression_integration/prepare_atlases.py
```

## 2. 3-Atlas × 3-Seed Integration Benchmark (`benchmark_integration.py`)

Evaluates `PathVelo` (`batch_key`), `PathVelo` (unbatched ablation), `expiMap`, and `scVI`
across Human Immune (`Immune_ALL_human.h5ad`, 33,506 cells, 10 batches), Adult Human
Pancreas (`human_pancreas_norm_complexBatch.h5ad`, 16,382 cells, 9 batches), and Human
Lung (`Lung_atlas_public.h5ad`, 32,472 cells, 16 batches) over seeds `0, 1, 2` using exact
Reactome gene + mask parity and official `scib-metrics`:

```bash
PEER_PY=$(conda run -n exprbench which python)
conda run -n pathvelo-gpu python benchmarks/expression_integration/benchmark_integration.py \
    --atlases immune pancreas lung --seeds 0 1 2 \
    --peer-python "$PEER_PY" --export-references
```

Passing `--export-references` additionally exports compact (~10–15 MB, no cell data) pretrained
reference checkpoints under `results/expression_integration/references/` with embedded
upstream dataset citations and license fields in `license_metadata`.

## 3. 3-Seed Query-to-Reference Mapping Benchmark (`benchmark_query_mapping.py`)

Evaluates leak-free reference $\to$ query transfer via `PathVelo.load_reference().map_query()`
(both zero-shot `epochs=0` and default adapters `epochs=100, ridge_in_subspace=0.5`) vs.
`expiMap` and `scVI` (`scArches` surgery) across five scenarios, including 0%/10%/20%
missing-HVG curves and official `concat(ref, query)` `scib-metrics`:

```bash
PEER_PY=$(conda run -n exprbench which python)
conda run -n pathvelo-gpu python benchmarks/expression_integration/benchmark_query_mapping.py \
    --seeds 0 1 2 --peer-python "$PEER_PY"
```

## 4. Kang 2018 IFN-$\beta$ Interpretability, Held-Out ISG Recovery & Shuffled Control (`benchmark_kang_ifn.py`)

Evaluates two bundled offline gene-set panels over seeds `0, 1, 2`:
1. **Reactome (`465` programs):** full `mode="expression"` differential pathway ranking
   (`pv.tl.differential`) vs. size- and overlap-matched `mask_shuffled` control
   (`pv.pp.shuffle_gene_programs`).
2. **MSigDB Hallmark (`47` non-hierarchical programs):** full `mode="expression"` vs.
   held-out IFN (`Interferon Alpha Response` + `Interferon Gamma Response` removed while
   retaining the exact same HVGs) + `fit_residual_programs("auto")` de novo orthogonal ISG
   recovery vs. `mask_shuffled` negative control.

```bash
conda run -n pathvelo-gpu python benchmarks/expression_integration/benchmark_kang_ifn.py --seeds 0 1 2
```
