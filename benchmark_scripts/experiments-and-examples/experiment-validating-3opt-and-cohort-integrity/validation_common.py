"""Shared paths, instance builders and JSON output of the 3-opt / cohort-integrity validation scripts.

Every script of this folder writes only under [results/](./results) (its own folder). The chapter 4 checkpoints are a
read-only input: nothing here opens them for writing, and every `tsp-report` run points `-o` at `results/`.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import statistics
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
  from collections.abc import Callable, Sequence

EXP_DIR: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = EXP_DIR.parents[2]
SRC_DIR: Path = REPO_ROOT / "src"
RESULTS_DIR: Path = EXP_DIR / "results"

#: Parity corpus of the cohort tasks: `results/` of the repository root does not exist on the validation machine.
CHAPTER4_CHECKPOINTS: Path = (
  REPO_ROOT / "benchmark_scripts" / "experiments-and-examples" / "chapter4" / "results" / "checkpoints"
)

#: Source of the gate 5 / gate 8 audit: the kernels of `LocalSearchGPURouteThreeOpt`.
ROUTE_KERNEL_DIR: Path = SRC_DIR / "algorithms" / "strategies" / "local_search" / "kernels"


def add_src_to_path() -> None:
  """Make `src/` (the import root) importable when a script is run as `python <path>` without `PYTHONPATH`."""
  if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def write_json(name: str, payload: dict[str, Any]) -> Path:
  """Write `payload` to `results/<name>` (the only place this folder writes) and return the path."""
  path = RESULTS_DIR / name
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
  return path


#: Last commit before the Phase 18 fixes under validation (cohort integrity, twin checkpoint names). Pinned, not
#: `HEAD`: once those fixes are committed, `HEAD` carries them and a rerun would compare the tree with itself.
BASELINE_COMMIT: str = "2c756e32f77add6fa47174e301ddbd0f3ed92c81"


def export_baseline_src(destination: Path) -> Path:
  """Extract `src/` of `BASELINE_COMMIT` into `destination` (read-only `git archive`) and return `destination/src`.

  The baseline is the "before" of the cohort tasks; the current tree is the "after". The repository itself is never
  touched.
  """
  git = shutil.which("git")
  if git is None:
    raise RuntimeError("git is required to export the baseline commit")
  archive = subprocess.run(  # noqa: S603  (fixed arguments, no shell, absolute executable from shutil.which)
    [git, "-C", str(REPO_ROOT), "archive", "--format=tar", BASELINE_COMMIT, "src"], check=True, capture_output=True
  )
  with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
    tar.extractall(destination, filter="data")
  return destination / "src"


def run_python(args: Sequence[str], src_dir: Path, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
  """Run `python <args>` with `src_dir` as the only `PYTHONPATH` entry; the result is returned, never raised on."""
  env = {**os.environ, "PYTHONPATH": str(src_dir)}
  return subprocess.run(  # noqa: S603  (fixed arguments, no shell, absolute interpreter path)
    [sys.executable, *args], check=False, capture_output=True, text=True, env=env, cwd=cwd
  )


def run_report(
  checkpoints: Path,
  output_dir: Path,
  src_dir: Path,
  *extra: str,
  reports: Sequence[str] = ("markdown", "latex", "macros", "cd"),
) -> subprocess.CompletedProcess[str]:
  """Run `python -m cli.report -i <checkpoints> -o <output_dir>` from `src_dir`; `-o` is always inside `results/`."""
  return run_python(
    ["-m", "cli.report", "-i", str(checkpoints), "-o", str(output_dir), "--reports", *reports, *extra], src_dir
  )


def euclidean_coordinates(n: int, seed: int) -> np.ndarray:
  """`n` seeded uniform points in `[0, 1000)^2`: the fixed small `EUC_2D` instance of the timing tasks."""
  return np.random.default_rng(seed).uniform(0.0, 1000.0, size=(n, 2))


def random_permutations(rows: int, n: int, seed: int) -> np.ndarray:
  """`rows` seeded random permutations of `0..n-1`, `int32`: a random population of closed tours."""
  rng = np.random.default_rng(seed)
  return np.stack([rng.permutation(n) for _ in range(rows)]).astype(np.int32)


def median_ms(call: Callable[[], Any], reps: int, sync: Callable[[], None] | None = None) -> float:
  """Median wall time in ms of `call()` over `reps` runs; `sync` (device barrier) closes every run when given."""
  times: list[float] = []
  for _ in range(reps):
    if sync is not None:
      sync()
    start = time.perf_counter()
    call()
    if sync is not None:
      sync()
    times.append((time.perf_counter() - start) * 1e3)
  return statistics.median(times)
