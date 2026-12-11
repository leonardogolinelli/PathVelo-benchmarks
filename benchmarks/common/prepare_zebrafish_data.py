"""Download zebrafish neural crest CRISPR benchmark files via regvelo.datasets.

Populates ``$PATHVELO_BENCH_ROOT/cache/regvelo_perturb/`` with the three files
read by ``benchmarks/perturbation/{run_pathvelo_zebrafish,run_regvelo_official,
zebrafish_eval_utils,eval_crispr_19ko}.py``:
  - zebrafish_nc.h5ad       (Smart-seq3 wild-type neural crest)
  - zebrafish_perturb.h5ad  (12,393-cell CRISPR Perturb-seq)
  - zebrafish_grn.csv       (prior TF-target GRN for hard-GRN RegVelo)

Run inside the ``velobench-rgv`` environment (see ``envs/velobench-rgv.txt``):

    python benchmarks/common/prepare_zebrafish_data.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.common.paths import CACHE_DIR  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=CACHE_DIR / "regvelo_perturb",
        help="Destination directory (default: $PATHVELO_BENCH_ROOT/cache/regvelo_perturb).",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if present.")
    args = parser.parse_args()

    try:
        import regvelo.datasets as rds
    except ImportError as exc:
        raise SystemExit(
            "regvelo is not installed in this Python environment. "
            "Run this script inside the 'velobench-rgv' environment (envs/velobench-rgv.txt)."
        ) from exc

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    nc_path = out_dir / "zebrafish_nc.h5ad"
    if nc_path.is_file() and nc_path.stat().st_size > 0 and not args.force:
        print(f"[skip] {nc_path}")
    else:
        print(f"[fetch] regvelo.datasets.zebrafish_nc -> {nc_path}", flush=True)
        ad_nc = rds.zebrafish_nc(file_path=str(nc_path))
        print(f"        saved {ad_nc.shape[0]} cells x {ad_nc.shape[1]} genes", flush=True)

    pt_path = out_dir / "zebrafish_perturb.h5ad"
    if pt_path.is_file() and pt_path.stat().st_size > 0 and not args.force:
        print(f"[skip] {pt_path}")
    else:
        print(f"[fetch] regvelo.datasets.zebrafish_perturb -> {pt_path}", flush=True)
        ad_pt = rds.zebrafish_perturb(file_path=str(pt_path))
        print(f"        saved {ad_pt.shape[0]} cells x {ad_pt.shape[1]} genes", flush=True)

    grn_path = out_dir / "zebrafish_grn.csv"
    if grn_path.is_file() and grn_path.stat().st_size > 0 and not args.force:
        print(f"[skip] {grn_path}")
    else:
        print(f"[fetch] regvelo.datasets.zebrafish_grn -> {grn_path}", flush=True)
        grn = rds.zebrafish_grn(file_path=str(grn_path))
        print(f"        saved GRN shape {grn.shape}", flush=True)


if __name__ == "__main__":
    main()
