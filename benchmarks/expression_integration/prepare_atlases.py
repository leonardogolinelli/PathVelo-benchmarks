"""Download and validate public human scRNA-seq atlases for mode='expression' benchmarks.

Downloads up to four canonical public datasets into `$PATHVELO_BENCH_ROOT/data/expression/`:
  1. `Immune_ALL_human.h5ad`   — scIB Human Immune Atlas (33,506 cells, 10 batches, 16 cell types)
  2. `human_pancreas_norm_complexBatch.h5ad` — scIB Adult Human Pancreas (16,382 cells, 9 batches, 14 cell types)
  3. `Lung_atlas_public.h5ad`  — scIB Human Lung Atlas (32,472 cells, 16 batches, 17 cell types)
  4. `kang_tutorial.h5ad`      — Kang et al. 2018 IFN-beta PBMCs (13,576 cells, ctrl/stim, 8 cell types)

Idempotent: skips files that already exist unless `--force` is passed.

Usage:
    python benchmarks/expression_integration/prepare_atlases.py
    python benchmarks/expression_integration/prepare_atlases.py --only lung kang
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from benchmarks.common.paths import DATA_DIR

EXPR_DATA_DIR = DATA_DIR / "expression"

ATLAS_REGISTRY: dict[str, dict[str, object]] = {
    "immune": {
        "filename": "Immune_ALL_human.h5ad",
        "kind": "http",
        "url": "https://ndownloader.figshare.com/files/25717328",
        "batch_key": "batch",
        "label_key": "final_annotation",
        "counts_layer": "counts",
        "citation": (
            "Luecken et al., Nature Methods 2022 (scIB, doi:10.6084/m9.figshare.12420968.v8); "
            "primary studies: Oetjen 2018, Freytag 2018, Sun 2019, 10x Genomics, Villani 2017."
        ),
    },
    "pancreas": {
        "filename": "human_pancreas_norm_complexBatch.h5ad",
        "kind": "http",
        "url": "https://ndownloader.figshare.com/files/24539828",
        "batch_key": "tech",
        "label_key": "celltype",
        "counts_layer": "counts",
        "citation": (
            "Luecken et al., Nature Methods 2022 (scIB, doi:10.6084/m9.figshare.12420968.v8); "
            "primary studies: Baron 2016, Muraro 2016, Grun 2016, Segerstolpe 2016, "
            "Lawlor 2017, Xin 2016."
        ),
    },
    "lung": {
        "filename": "Lung_atlas_public.h5ad",
        "kind": "http",
        "url": "https://ndownloader.figshare.com/files/24539942",
        "batch_key": "batch",
        "label_key": "cell_type",
        "counts_layer": "counts",
        "citation": (
            "Luecken et al., Nature Methods 2022 (scIB, doi:10.6084/m9.figshare.12420968.v8); "
            "primary studies: Vieira Braga et al. 2019 (10x Biopsy/Transplant & Drop-seq)."
        ),
    },
    "kang": {
        "filename": "kang_tutorial.h5ad",
        "kind": "gdrive",
        "gdrive_id": "1t3oMuUfueUz_caLm5jmaEYjBxVNSsfxG",
        "url": "https://drive.google.com/uc?id=1t3oMuUfueUz_caLm5jmaEYjBxVNSsfxG",
        "batch_key": "condition",
        "label_key": "cell_type",
        "counts_layer": None,
        "citation": (
            "Kang et al., Nature Biotechnology 2018 (GEO GSE96583); "
            "scArches/expiMap tutorial bundle (Lotfollahi et al., Nature Cell Biology 2023)."
        ),
    },
}


def _download_http(url: str, dst: Path) -> None:
    tmp = dst.with_suffix(dst.suffix + ".part")
    if shutil.which("curl"):
        subprocess.run(["curl", "-fSL", "-o", str(tmp), url], check=True)
    else:
        urllib.request.urlretrieve(url, tmp)
    tmp.replace(dst)


def _download_gdrive(gdrive_id: str, dst: Path) -> None:
    tmp = dst.with_suffix(dst.suffix + ".part")
    try:
        import gdown  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "gdown is required to download Google Drive bundles; install with `pip install gdown`."
        ) from exc
    out = gdown.download(id=gdrive_id, output=str(tmp), quiet=False)
    if out is None or not tmp.exists():
        raise RuntimeError(f"Failed to download Google Drive file id={gdrive_id!r}.")
    tmp.replace(dst)


def prepare_atlases(names: list[str], data_dir: Path, force: bool = False) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        spec = ATLAS_REGISTRY[name]
        dst = data_dir / str(spec["filename"])
        if dst.exists() and not force:
            print(
                f"[skip] {name}: {dst} already exists ({dst.stat().st_size / 1e6:.1f} MB)"
            )
            continue
        print(f"[download] {name} -> {dst}", flush=True)
        if spec["kind"] == "http":
            _download_http(str(spec["url"]), dst)
        else:
            try:
                _download_gdrive(str(spec["gdrive_id"]), dst)
            except Exception:
                if "figshare_fallback" in spec:
                    print(f"  falling back to Figshare URL for {name}...", flush=True)
                    _download_http(str(spec["figshare_fallback"]), dst)
                else:
                    raise
        print(f"[ok] {name}: {dst.stat().st_size / 1e6:.1f} MB", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download public scIB/Kang expression atlases."
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=list(ATLAS_REGISTRY.keys()),
        default=list(ATLAS_REGISTRY.keys()),
    )
    parser.add_argument("--data-dir", type=Path, default=EXPR_DATA_DIR)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    prepare_atlases(args.only, args.data_dir, force=args.force)


if __name__ == "__main__":
    main()
