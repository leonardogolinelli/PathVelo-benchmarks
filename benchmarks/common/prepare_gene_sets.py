"""Download Enrichr gene-set libraries and assemble the benchmark GMT panels locally.

This repository intentionally avoids redistributing third-party restricted gene-set
databases (such as KEGG). Run this script once to populate ``$PATHVELO_BENCH_ROOT/gene_sets/``
with the exact Enrichr libraries and curated ``general_panel.gmt`` / ``pancreas_panel.gmt``
used in the PathVelo preprint:

    python benchmarks/common/prepare_gene_sets.py
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pathvelo as pv  # noqa: E402
from benchmarks.common.paths import GENE_SETS_DIR  # noqa: E402

ENRICHR_LIBRARIES = [
    "MSigDB_Hallmark_2020",
    "Reactome_Pathways_2024",
    "GO_Biological_Process_2025",
    "PanglaoDB_Augmented_2021",
    "CellMarker_2024",
    "KEGG_2019_Mouse",
    "WikiPathways_2024_Mouse",
    "Tabula_Muris",
]

PANGLAO_PANCREAS = re.compile(
    r"pancrea|alpha cells|beta cells|delta cells|gamma|epsilon|ductal|acinar|enteroendocrine|islet",
    re.I,
)
KEGG_PANCREAS = re.compile(
    r"insulin secretion|glucagon|notch|cell cycle|pancrea|maturity onset diabetes",
    re.I,
)


def _write_gmt(path: Path, sets: dict[str, list[str]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for name, genes in sets.items():
            fh.write("\t".join([name, ""] + list(genes)) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download Enrichr libraries even if already present locally.",
    )
    args = parser.parse_args()

    GENE_SETS_DIR.mkdir(parents=True, exist_ok=True)
    for lib in ENRICHR_LIBRARIES:
        dest = GENE_SETS_DIR / f"{lib}.gmt"
        if args.force or not dest.exists() or dest.stat().st_size == 0:
            print(f"Downloading {lib} -> {dest}")
            pv.pp.download_enrichr_library(lib, dest)
        else:
            print(f"Already present: {dest}")

    hallmark = pv.pp.read_gmt(GENE_SETS_DIR / "MSigDB_Hallmark_2020.gmt")
    panglao = pv.pp.read_gmt(GENE_SETS_DIR / "PanglaoDB_Augmented_2021.gmt")
    kegg = pv.pp.read_gmt(GENE_SETS_DIR / "KEGG_2019_Mouse.gmt")

    general_panel = {f"Hallmark: {k}": v for k, v in hallmark.items()}
    general_panel |= {f"PanglaoDB: {k}": v for k, v in panglao.items()}
    _write_gmt(GENE_SETS_DIR / "general_panel.gmt", general_panel)
    print(f"Wrote {len(general_panel)} sets -> {GENE_SETS_DIR / 'general_panel.gmt'}")

    pancreas_panel = {f"Hallmark: {k}": v for k, v in hallmark.items()}
    pancreas_panel |= {
        f"PanglaoDB: {k}": v for k, v in panglao.items() if PANGLAO_PANCREAS.search(k)
    }
    pancreas_panel |= {
        f"KEGG: {k}": v for k, v in kegg.items() if KEGG_PANCREAS.search(k)
    }
    _write_gmt(GENE_SETS_DIR / "pancreas_panel.gmt", pancreas_panel)
    print(f"Wrote {len(pancreas_panel)} sets -> {GENE_SETS_DIR / 'pancreas_panel.gmt'}")


if __name__ == "__main__":
    main()
