#!/usr/bin/env bash
# Sequential zero-overlap orchestrator for all 15 datasets x 7 external peer families.
# Runs across the five isolated conda environments defined in envs/*.txt.
# Configure paths via environment variables:
#   CONDA_ENVS_DIR      Directory containing conda envs (default: auto-detected via `conda info --base`, else $HOME/miniconda3/envs)
#   PATHVELO_BENCH_ROOT Benchmark working directory (default: repository root)
#   PATHVELO_SRC        Optional path to PathVelo/src for envs without pip-installed pathvelo

set -u
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
export PATHVELO_BENCH_ROOT="${PATHVELO_BENCH_ROOT:-$REPO_ROOT}"
if [ -n "${CONDA_ENVS_DIR:-}" ]; then
  CONDA="$CONDA_ENVS_DIR"
else
  CONDA_BASE="$(conda info --base 2>/dev/null || true)"
  if [ -n "$CONDA_BASE" ] && [ -d "$CONDA_BASE/envs" ]; then
    CONDA="$CONDA_BASE/envs"
  else
    CONDA="$HOME/miniconda3/envs"
  fi
fi

ts() { date "+%Y-%m-%d %H:%M:%S"; }

echo "[$(ts)] === STAGE A: PathVelo (3-seed) + scVelo (stoch/dyn) across all 15 datasets ==="
"$CONDA/pathvelo-gpu/bin/python" "$SCRIPT_DIR/run_pathvelo.py"
echo "[$(ts)] === STAGE A DONE (exit=$?) ==="

echo "[$(ts)] === STAGE B: veloVI (3-seed) across all 15 datasets ==="
"$CONDA/velobench/bin/python" "$SCRIPT_DIR/run_velovi.py"
echo "[$(ts)] === STAGE B DONE (exit=$?) ==="

echo "[$(ts)] === STAGE C: UniTVelo unified (deterministic) across all 15 datasets ==="
TF_USE_LEGACY_KERAS=1 TF_FORCE_GPU_ALLOW_GROWTH=true   "$CONDA/velobench-utv/bin/python" "$SCRIPT_DIR/run_unitvelo.py"
echo "[$(ts)] === STAGE C DONE (exit=$?) ==="

echo "[$(ts)] === STAGE D: cell2fate (3-seed core / 1-seed Huang + atlas) ==="
PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128   "$CONDA/velobench-c2f/bin/python" "$SCRIPT_DIR/run_cell2fate.py"
echo "[$(ts)] === STAGE D DONE (exit=$?) ==="

echo "[$(ts)] === STAGE E: cellDancer (3-seed core / 1-seed Huang) ==="
"$CONDA/velobench-c2f/bin/python" "$SCRIPT_DIR/run_celldancer.py"
echo "[$(ts)] === STAGE E DONE (exit=$?) ==="

echo "[$(ts)] === STAGE F: RegVelo 1.0 (1-seed across all 14 non-atlas datasets) ==="
"$CONDA/velobench-rgv/bin/python" "$SCRIPT_DIR/run_regvelo.py"
echo "[$(ts)] === STAGE F DONE (exit=$?) ==="

echo "[$(ts)] === STAGE G: Unified evaluation + publication figures ==="
CUDA_VISIBLE_DEVICES="" "$CONDA/pathvelo-gpu/bin/python" "$SCRIPT_DIR/evaluate_all.py"
CUDA_VISIBLE_DEVICES="" "$CONDA/pathvelo-gpu/bin/python" "$SCRIPT_DIR/plot_baselines.py"
echo "[$(ts)] === ALL STAGES COMPLETE ==="
