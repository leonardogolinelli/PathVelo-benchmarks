"""Download core scVelo benchmark datasets into $PATHVELO_BENCH_ROOT/data/.

Populates the exact file paths read by ``benchmarks/common/huang_loader.py``
and ``benchmarks/common/gastrulation_atlas.py``:
  - pancreas:           data/Pancreas/endocrinogenesis_day15.h5ad
  - bonemarrow:         data/data/BoneMarrow/human_cd34_bone_marrow.h5ad
  - erythroid_full:     data/data/Gastrulation/erythroid_lineage.h5ad
  - gastrulation_e75:   data/data/Gastrulation/gastrulation_e75.h5ad
  - gastrulation_atlas: data/data/Gastrulation/gastrulation.h5ad
  - dentategyrus:       data/DentateGyrus/dentategyrus.h5ad

Usage:
    python benchmarks/common/prepare_core_datasets.py
    python benchmarks/common/prepare_core_datasets.py --only pancreas bonemarrow
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import scvelo as scv  # noqa: E402

from benchmarks.common.paths import DATA_DIR  # noqa: E402

CORE_SPECS: dict[str, tuple[str, Path]] = {
    "pancreas": ("pancreas", DATA_DIR / "Pancreas/endocrinogenesis_day15.h5ad"),
    "bonemarrow": ("bonemarrow", DATA_DIR / "data/BoneMarrow/human_cd34_bone_marrow.h5ad"),
    "erythroid_full": (
        "gastrulation_erythroid",
        DATA_DIR / "data/Gastrulation/erythroid_lineage.h5ad",
    ),
    "gastrulation_e75": (
        "gastrulation_e75",
        DATA_DIR / "data/Gastrulation/gastrulation_e75.h5ad",
    ),
    "gastrulation_atlas": ("gastrulation", DATA_DIR / "data/Gastrulation/gastrulation.h5ad"),
    "dentategyrus": ("dentategyrus", DATA_DIR / "DentateGyrus/dentategyrus.h5ad"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--only",
        nargs="+",
        choices=list(CORE_SPECS),
        default=None,
        help="Optional subset of core datasets to download.",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if present.")
    args = parser.parse_args()

    selected = args.only or list(CORE_SPECS)
    for name in selected:
        fn_name, dest = CORE_SPECS[name]
        if dest.is_file() and dest.stat().st_size > 0 and not args.force:
            print(f"[skip] {name}: already present at {dest}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"[fetch] {name} via scvelo.datasets.{fn_name} -> {dest}", flush=True)
        loader = getattr(scv.datasets, fn_name)
        adata = loader(file_path=str(dest))
        print(f"        saved {adata.shape[0]} cells x {adata.shape[1]} genes", flush=True)


if __name__ == "__main__":
    main()
