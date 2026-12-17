#!/usr/bin/env bash
# Download selected real datasets from Huang et al. (Zenodo 18205008) into $PATHVELO_BENCH_ROOT/cache/huang.
set -euo pipefail

FORCE=0
for arg in "$@"; do
  case "$arg" in
    --force) FORCE=1 ;;
    -h|--help)
      echo "Usage: bash benchmarks/common/fetch_huang_datasets.sh [--force]"
      echo "Downloads Huang et al. (Zenodo 18205008) .h5ad datasets into \$PATHVELO_BENCH_ROOT/cache/huang."
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg" >&2
      echo "Usage: bash benchmarks/common/fetch_huang_datasets.sh [--force]" >&2
      exit 2
      ;;
  esac
done

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BENCH_ROOT="${PATHVELO_BENCH_ROOT:-$REPO_ROOT}"
mkdir -p "$BENCH_ROOT/cache/huang" "$BENCH_ROOT/results"
cd "$BENCH_ROOT/cache/huang"

cleanup_part() { rm -f "$BENCH_ROOT/cache/huang"/*.h5ad.part; }
trap cleanup_part EXIT

for f in \
  42_mouse_DentateGyrus_GSE95753 \
  7_human_Forebrain_with_celltype \
  9_mouse_Adult_testis_with_celltype \
  17_mouse_Retina_GSM3466902 \
  19_mouse_Hindbrain_pons_SRP135960 \
  6_mouse_SmallIntestinalEpithelium_GSE92332_addUmap \
  13_mouse_REP1-FUCCI_GSE128365_addUmap \
  32_human_retinal_pigment_epithelial_cell_with_phase \
  33_human_A549_cell_line_with_phase \
  41_mouse_hematopoiesis_GSE140802 \
  49_human_blood_SRP073767_addUmap \
  18_mouse_NeuronGenesis_GSE141851 \
  4_mouse_BoneMarrow_with_celltype; do
  if [ "$FORCE" -eq 1 ] || [ ! -s "$f.h5ad" ]; then
    tmp="$f.h5ad.part"
    rm -f "$tmp"
    curl -fSL --retry 3 --retry-delay 5 --max-time 3600 -A "generic-client" \
      -o "$tmp" "https://zenodo.org/records/18205008/files/$f.h5ad?download=1"
    mv "$tmp" "$f.h5ad"
  fi
  echo "$f $(du -h "$f.h5ad" | cut -f1)"
done
echo done > "$BENCH_ROOT/results/huang_fetch.done"
