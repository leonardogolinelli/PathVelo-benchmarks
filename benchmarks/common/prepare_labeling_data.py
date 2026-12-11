"""Download raw GEO count tables and build metabolic-labeling .h5ad files.

Reproduces the two metabolic-labeling AnnData files used by
``benchmarks/labeling/{run_dynamo,benchmark_labeling_matched,
benchmark_labeling_and_sparse_gmt}.py``:

1. ``cache/labeling/scnt_neurons_4su.h5ad`` (25,000 cells x 37,661 genes):
   Qiu et al., Nature Methods 2020 (GEO accession **GSE141851**; samples
   GSM4512669--GSM4512673, 4sU-labeled KCl-stimulated mouse cortical neurons
   at 0, 15, 30, 60, and 120 min).

2. ``cache/labeling/sceu_organoid.h5ad`` (3,831 cells x 9,157 genes):
   Battich et al., Science 2020 (GEO accession **GSE128365**; EU-labeled mouse
   intestinal organoids with labeled/unlabeled x spliced/unspliced UMI tables
   and FACS Lgr5-GFP / Monocle metadata).

Usage:
    python benchmarks/common/prepare_labeling_data.py
    python benchmarks/common/prepare_labeling_data.py --only organoid
    python benchmarks/common/prepare_labeling_data.py --raw-dir /path/raw --out-dir /tmp/out
"""

from __future__ import annotations

import argparse
import gzip
import re
import sys
import urllib.request
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402

from benchmarks.common.paths import CACHE_DIR  # noqa: E402

SCNT_SAMPLES: list[tuple[int, str, str]] = [
    (0, "GSM4512669", "GSM4512669_Neu-Kcl-0min"),
    (15, "GSM4512670", "GSM4512670_Neu-Kcl-15min"),
    (30, "GSM4512671", "GSM4512671_Neu-Kcl-30min"),
    (60, "GSM4512672", "GSM4512672_Neu-Kcl-60min"),
    (120, "GSM4512673", "GSM4512673_Neu-Kcl-120min"),
]

ORGANOID_BASE_URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE128nnn/GSE128365/suppl"
ORGANOID_FILES: dict[str, str] = {
    "meta": "GSE128365_SupplementaryData_organoids_cell_metadata.csv.gz",
    "sl": "GSE128365_SupplementaryData_organoids_labeled_splicedUMI.csv.gz",
    "ul": "GSE128365_SupplementaryData_organoids_labeled_unsplicedUMI.csv.gz",
    "su": "GSE128365_SupplementaryData_organoids_unlabeled_splicedUMI.csv.gz",
    "uu": "GSE128365_SupplementaryData_organoids_unlabeled_unsplicedUMI.csv.gz",
}

ORGANOID_FLOAT_COLS = ("log10_gfp", "rotated_umap1", "rotated_umap2", "monocle_pseudotime")
ORGANOID_CAT_COLS = (
    "well_id",
    "batch_id",
    "treatment_id",
    "som_cluster_id",
    "monocle_branch_id",
)


def _natural_key(text: str) -> list[tuple[int, int | str]]:
    return [(0, int(tok)) if tok.isdigit() else (1, tok) for tok in re.split(r"(\d+)", text)]


def _download_if_missing(url: str, dest: Path, *, force: bool = False) -> Path:
    if dest.is_file() and dest.stat().st_size > 0 and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  [download] {url} -> {dest}", flush=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "PathVelo-benchmarks/1.0"})
    with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as out:
        while chunk := resp.read(1 << 20):
            out.write(chunk)
    tmp.replace(dest)
    return dest


def _read_scnt_tsv_sparse(path: Path) -> tuple[list[str], list[str], sp.csr_matrix]:
    """Stream a gzipped gene x cell TSV into a (n_cells, n_genes) float32 CSR matrix."""
    cell_rows: list[np.ndarray] = []
    gene_cols: list[np.ndarray] = []
    values: list[np.ndarray] = []
    genes: list[str] = []

    with gzip.open(path, "rt", encoding="utf-8") as fh:
        cells = fh.readline().rstrip("\r\n").split("\t")
        n_cells = len(cells)
        for g_idx, line in enumerate(fh):
            tab = line.find("\t")
            genes.append(line[:tab])
            arr = np.fromstring(line[tab + 1 :], dtype=np.float32, sep="\t")
            if arr.size != n_cells:
                raise ValueError(
                    f"{path.name} row {g_idx} ({genes[-1]}): "
                    f"expected {n_cells} values, got {arr.size}"
                )
            nz = np.flatnonzero(arr)
            if nz.size:
                cell_rows.append(nz.astype(np.int32))
                gene_cols.append(np.full(nz.size, g_idx, dtype=np.int32))
                values.append(arr[nz])

    if cell_rows:
        mat = sp.coo_matrix(
            (np.concatenate(values), (np.concatenate(cell_rows), np.concatenate(gene_cols))),
            shape=(n_cells, len(genes)),
            dtype=np.float32,
        ).tocsr()
    else:
        mat = sp.csr_matrix((n_cells, len(genes)), dtype=np.float32)
    return cells, genes, mat


def build_scnt_neurons(raw_dir: Path, out_path: Path, *, force: bool = False) -> Path:
    """Download GSE141851 GSM4512669--GSM4512673 and build scnt_neurons_4su.h5ad."""
    if out_path.is_file() and out_path.stat().st_size > 0 and not force:
        print(f"[skip] scnt_neurons: already present at {out_path}")
        return out_path

    raw_dir.mkdir(parents=True, exist_ok=True)
    all_cells: list[str] = []
    all_times: list[int] = []
    c_blocks: list[sp.csr_matrix] = []
    t_blocks: list[sp.csr_matrix] = []
    ref_genes: list[str] | None = None

    for minutes, gsm, prefix in SCNT_SAMPLES:
        base_url = f"https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4512nnn/{gsm}/suppl"
        c_file = _download_if_missing(
            f"{base_url}/{prefix}_C.txt.gz", raw_dir / f"{prefix}_C.txt.gz"
        )
        t_file = _download_if_missing(
            f"{base_url}/{prefix}_T.txt.gz", raw_dir / f"{prefix}_T.txt.gz"
        )
        print(f"  [parse] {prefix} ({minutes} min)...", flush=True)
        c_cells, c_genes, c_mat = _read_scnt_tsv_sparse(c_file)
        t_cells, t_genes, t_mat = _read_scnt_tsv_sparse(t_file)
        if c_cells != t_cells:
            raise ValueError(f"Cell barcode mismatch between {c_file.name} and {t_file.name}")
        if c_genes != t_genes:
            raise ValueError(f"Gene list mismatch between {c_file.name} and {t_file.name}")
        if ref_genes is None:
            ref_genes = c_genes
        elif c_genes != ref_genes:
            raise ValueError(f"Gene order mismatch in {c_file.name}")
        all_cells.extend(c_cells)
        all_times.extend([minutes] * len(c_cells))
        c_blocks.append(c_mat)
        t_blocks.append(t_mat)

    assert ref_genes is not None
    new_mat = sp.vstack(c_blocks, format="csr").astype(np.float32)
    old_mat = sp.vstack(t_blocks, format="csr").astype(np.float32)
    tot_mat = (new_mat + old_mat).tocsr().astype(np.float32)

    obs = pd.DataFrame(
        {
            "time": np.asarray(all_times, dtype=np.int64),
            "cell_type": pd.Categorical(
                [str(t) for t in all_times], categories=["0", "15", "30", "60", "120"]
            ),
        },
        index=pd.Index(all_cells),
    )
    var = pd.DataFrame(index=pd.Index(ref_genes))
    adata = ad.AnnData(
        X=tot_mat.copy(),
        obs=obs,
        var=var,
        layers={"new": new_mat, "old": old_mat, "total": tot_mat},
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(out_path, compression="gzip")
    print(f"[done] wrote {out_path} ({adata.shape[0]} cells x {adata.shape[1]} genes)", flush=True)
    return out_path


def build_sceu_organoid(raw_dir: Path, out_path: Path, *, force: bool = False) -> Path:
    """Download GSE128365 organoid UMI + metadata tables and build sceu_organoid.h5ad."""
    if out_path.is_file() and out_path.stat().st_size > 0 and not force:
        print(f"[skip] sceu_organoid: already present at {out_path}")
        return out_path

    raw_dir.mkdir(parents=True, exist_ok=True)
    local_files = {
        key: _download_if_missing(f"{ORGANOID_BASE_URL}/{fname}", raw_dir / fname)
        for key, fname in ORGANOID_FILES.items()
    }

    print("  [parse] GSE128365 organoid metadata and 4 UMI matrices...", flush=True)
    meta = pd.read_csv(local_files["meta"], index_col=0, dtype=str).T
    meta.index = meta.index.astype(str)
    for col in ORGANOID_FLOAT_COLS:
        if col in meta.columns:
            meta[col] = pd.to_numeric(meta[col], errors="coerce").astype(np.float64)
    for col in ORGANOID_CAT_COLS:
        if col in meta.columns:
            vals = meta[col].astype(str)
            cats = sorted(vals.unique().tolist(), key=_natural_key)
            meta[col] = pd.Categorical(vals, categories=cats)

    cell_ids = list(meta.index)
    mats: dict[str, sp.csr_matrix] = {}
    ref_ids: list[str] | None = None
    ref_names: list[str] | None = None

    for key in ("sl", "ul", "su", "uu"):
        df = pd.read_csv(local_files[key])
        ids = df["ID"].astype(str).tolist()
        names = df["NAME"].astype(str).tolist()
        if ref_ids is None:
            ref_ids, ref_names = ids, names
        elif ids != ref_ids or names != ref_names:
            raise ValueError(f"Gene table mismatch in {local_files[key].name}")
        vals = df[cell_ids].to_numpy(dtype=np.float32, copy=False).T
        mats[key] = sp.csr_matrix(vals, dtype=np.float32)

    assert ref_ids is not None and ref_names is not None
    sl, ul, su, uu = mats["sl"], mats["ul"], mats["su"], mats["uu"]
    new_mat = (sl + ul).tocsr().astype(np.float32)
    spliced_mat = (sl + su).tocsr().astype(np.float32)
    unspliced_mat = (ul + uu).tocsr().astype(np.float32)
    total_mat = (new_mat + su + uu).tocsr().astype(np.float32)

    var = pd.DataFrame({"ensembl_id": ref_ids}, index=pd.Index(ref_names))
    adata = ad.AnnData(
        X=total_mat.copy(),
        obs=meta,
        var=var,
        layers={
            "new": new_mat,
            "sl": sl,
            "spliced": spliced_mat,
            "su": su,
            "total": total_mat,
            "ul": ul,
            "unspliced": unspliced_mat,
            "uu": uu,
        },
        obsm={
            "X_umap": np.column_stack(
                [
                    meta["rotated_umap1"].to_numpy(dtype=np.float32),
                    meta["rotated_umap2"].to_numpy(dtype=np.float32),
                ]
            )
        },
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(out_path, compression="gzip")
    print(f"[done] wrote {out_path} ({adata.shape[0]} cells x {adata.shape[1]} genes)", flush=True)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--only",
        nargs="+",
        choices=("scnt_neurons", "organoid"),
        default=None,
        help="Optional subset of labeling datasets to build.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=CACHE_DIR / "labeling",
        help="Directory holding raw downloaded scnt_neurons/ and organoid/ subfolders.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=CACHE_DIR / "labeling",
        help="Destination directory for scnt_neurons_4su.h5ad and sceu_organoid.h5ad.",
    )
    parser.add_argument("--force", action="store_true", help="Rebuild .h5ad even if present.")
    args = parser.parse_args()

    selected = args.only or ["scnt_neurons", "organoid"]
    if "scnt_neurons" in selected:
        build_scnt_neurons(
            args.raw_dir / "scnt_neurons",
            args.out_dir / "scnt_neurons_4su.h5ad",
            force=args.force,
        )
    if "organoid" in selected:
        build_sceu_organoid(
            args.raw_dir / "organoid",
            args.out_dir / "sceu_organoid.h5ad",
            force=args.force,
        )


if __name__ == "__main__":
    main()
