#!/usr/bin/env bash
# Download selected real datasets from Huang et al. (Zenodo 18205008) into $PATHVELO_BENCH_ROOT/cache/huang.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BENCH_ROOT="${PATHVELO_BENCH_ROOT:-$REPO_ROOT}"
mkdir -p "$BENCH_ROOT/cache/huang" "$BENCH_ROOT/results"
cd "$BENCH_ROOT/cache/huang"

for f in   42_mouse_DentateGyrus_GSE95753   7_human_Forebrain_with_celltype   9_mouse_Adult_testis_with_celltype   17_mouse_Retina_GSM3466902   19_mouse_Hindbrain_pons_SRP135960   6_mouse_SmallIntestinalEpithelium_GSE92332_addUmap   13_mouse_REP1-FUCCI_GSE128365_addUmap   32_human_retinal_pigment_epithelial_cell_with_phase   33_human_A549_cell_line_with_phase   41_mouse_hematopoiesis_GSE140802   49_human_blood_SRP073767_addUmap   18_mouse_NeuronGenesis_GSE141851   4_mouse_BoneMarrow_with_celltype; do
  [ -s "$f.h5ad" ] || curl -sL --retry 3 --max-time 3600 -A "generic-client" -o "$f.h5ad"     "https://zenodo.org/records/18205008/files/$f.h5ad?download=1"
  echo "$f $(du -h "$f.h5ad" | cut -f1)"
done
echo done > "$BENCH_ROOT/results/huang_fetch.done"
