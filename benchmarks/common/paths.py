"""Central path resolution for PathVelo benchmark reproduction scripts.

By default, all data, cache, gene-set, result, and figure directories resolve
relative to the root of this repository. To point all scripts at an external
working directory (for example, an existing cache volume), set the environment
variable ``PATHVELO_BENCH_ROOT``:

    export PATHVELO_BENCH_ROOT=/path/to/benchmark-workdir

If running inside a baseline environment where ``pathvelo`` is not pip-installed
(e.g. ``velobench``), optionally set ``PATHVELO_SRC=/path/to/PathVelo/src``.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_ROOT = Path(os.environ.get("PATHVELO_BENCH_ROOT", str(REPO_ROOT))).resolve()

DATA_DIR = BENCH_ROOT / "data"
CACHE_DIR = BENCH_ROOT / "cache"
HUANG_DIR = CACHE_DIR / "huang"
GENE_SETS_DIR = BENCH_ROOT / "gene_sets"
RESULTS_DIR = BENCH_ROOT / "results"
FIGURES_DIR = BENCH_ROOT / "figures"
SCRATCH_DIR = FIGURES_DIR / "scratch"

_pv_src = os.environ.get("PATHVELO_SRC")
if _pv_src and _pv_src not in sys.path:
    sys.path.insert(0, _pv_src)
elif importlib.util.find_spec("pathvelo") is None:
    _sibling_src = REPO_ROOT.parent / "PathVelo" / "src"
    if _sibling_src.is_dir() and str(_sibling_src) not in sys.path:
        sys.path.insert(0, str(_sibling_src))
