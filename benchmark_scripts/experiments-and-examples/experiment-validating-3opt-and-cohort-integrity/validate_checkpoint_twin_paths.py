#!/usr/bin/env python3
"""Task 18.8: a `TSP` instance and its `CVRP` twin no longer share a checkpoint or a `_stats.json` file.

The twin is `eil51` stored as `TSP` and as `CVRP` (same name, same coordinates). The `TSP` side is the `eil51`
checkpoints of the chapter 4 corpus, read-only; the `CVRP` side is the same payload with `problem_type="CVRP"`.

1. Baseline (commit `2c756e3`, exported with `git archive`): `CheckpointManager.get_checkpoint_path(problem, alg)`
   and `get_problem_stats_path(problem)` take no type, so the twin overwrites the `TSP` file - the collision.
2. Working tree: the same two calls with `problem_type` return distinct names (`eil51_CPU.json` /
   `eil51_CVRP_CPU.json`, `eil51_stats.json` / `eil51_CVRP_stats.json`), and `tsp-report` over the four checkpoints
   writes one statistics file per type.

Everything is written under `results/twin_paths/`.

Usage:
    PYTHONPATH=src .venv/bin/python benchmark_scripts/experiments-and-examples/\
experiment-validating-3opt-and-cohort-integrity/validate_checkpoint_twin_paths.py
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

EXP_DIR: Path = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
  sys.path.insert(0, str(EXP_DIR))

import validation_common as common  # noqa: E402  (sys.path bootstrap above)

common.add_src_to_path()

from benchmarking.runner.checkpoint_io import CheckpointManager  # noqa: E402  (src/ on sys.path after the bootstrap)

PROBLEM: str = "eil51"
ALGORITHMS: tuple[str, ...] = ("CPU", "FullGPUModular")
TYPES: tuple[str, ...] = ("TSP", "CVRP")
WORK_DIR: Path = common.RESULTS_DIR / "twin_paths"

#: Run inside the exported baseline tree: writes the twin through the baseline path functions and reports what survived.
_BASELINE_SNIPPET: str = """
import json, sys
from pathlib import Path
from benchmarking.runner.checkpoint_io import CheckpointManager

root, corpus = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())
manager = CheckpointManager(root / "checkpoints", root / "problem_statistics")
paths = {}
for ptype, payload in corpus.items():
    path = manager.get_checkpoint_path("eil51", "CPU")
    path.write_text(json.dumps(payload))
    paths[ptype] = [str(path.name), str(manager.get_problem_stats_path("eil51").name)]
survivor = json.loads(manager.get_checkpoint_path("eil51", "CPU").read_text())["problem_type"]
print(json.dumps({"paths": paths, "files_after_both_writes": sorted(p.name for p in manager.checkpoint_dir.iterdir()),
                  "problem_type_that_survived": survivor}))
"""


def twin_payload(source: dict[str, Any], problem_type: str) -> dict[str, Any]:
  """`source` re-labelled as `problem_type` (a copy: the corpus file is never modified)."""
  payload: dict[str, Any] = json.loads(json.dumps(source))
  payload["problem_type"] = problem_type
  metadata = payload.get("problem_metadata")
  if isinstance(metadata, dict):
    metadata["problem_type"] = problem_type
  return payload


def load_sources() -> dict[str, dict[str, Any]]:
  """`algorithm -> checkpoint payload` of `eil51` in the chapter 4 corpus (read-only)."""
  sources: dict[str, dict[str, Any]] = {}
  for algorithm in ALGORITHMS:
    loaded = json.loads((common.CHAPTER4_CHECKPOINTS / f"{PROBLEM}_{algorithm}.json").read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
      raise TypeError(f"{PROBLEM}_{algorithm}.json is not a JSON object")
    sources[algorithm] = loaded
  return sources


def run_baseline(sources: dict[str, dict[str, Any]]) -> dict[str, Any]:
  """The twin written through the baseline commit's path functions: which names they return and what survives."""
  root = WORK_DIR / "baseline_head"
  shutil.rmtree(root, ignore_errors=True)
  root.mkdir(parents=True)
  corpus_file = root / "corpus.json"
  corpus_file.write_text(json.dumps({ptype: twin_payload(sources["CPU"], ptype) for ptype in TYPES}), encoding="utf-8")
  with tempfile.TemporaryDirectory() as scratch:
    head_src = common.export_baseline_src(Path(scratch))
    completed = common.run_python(["-c", _BASELINE_SNIPPET, str(root / "out"), str(corpus_file)], head_src)
  if completed.returncode != 0:
    raise RuntimeError(f"baseline snippet failed:\n{completed.stderr}")
  corpus_file.unlink()
  summary = json.loads(completed.stdout.strip().splitlines()[-1])
  if not isinstance(summary, dict):
    raise TypeError("baseline snippet did not print a JSON object")
  return {str(key): value for key, value in summary.items()}


def run_current(sources: dict[str, dict[str, Any]]) -> dict[str, Any]:
  """The twin written through the working-tree path functions, then reported by `tsp-report`."""
  root = WORK_DIR / "current"
  shutil.rmtree(root, ignore_errors=True)
  manager = CheckpointManager(root / "checkpoints", root / "problem_statistics")
  paths: dict[str, dict[str, str]] = {}
  for ptype in TYPES:
    for algorithm in ALGORITHMS:
      path = manager.get_checkpoint_path(PROBLEM, algorithm, ptype)
      path.write_text(json.dumps(twin_payload(sources[algorithm], ptype)), encoding="utf-8")
    paths[ptype] = {
      "checkpoint_CPU": manager.get_checkpoint_path(PROBLEM, "CPU", ptype).name,
      "stats": manager.get_problem_stats_path(PROBLEM, ptype).name,
    }
  report = common.run_report(root / "checkpoints", root, common.SRC_DIR, reports=("none",))
  stats_files = sorted(p.name for p in (root / "problem_statistics").glob("*.json"))
  return {
    "paths": paths,
    "checkpoint_files": sorted(p.name for p in manager.checkpoint_dir.iterdir()),
    "report_returncode": report.returncode,
    "report_last_log_line": report.stderr.strip().splitlines()[-1] if report.stderr.strip() else "",
    "stats_files_written_by_tsp_report": stats_files,
  }


def main() -> int:
  """Run the baseline and the working tree, print both, write `results/twin_paths/summary.json`."""
  sources = load_sources()
  baseline = run_baseline(sources)
  current = run_current(sources)

  base_paths = baseline["paths"]
  print("baseline (2c756e3) paths per type:")
  for ptype, (checkpoint, stats) in base_paths.items():
    print(f"  {ptype}: checkpoint={checkpoint} stats={stats}")
  collided = len({tuple(v) for v in base_paths.values()}) == 1
  print(
    f"  collision: {collided}; files after writing both twins: {baseline['files_after_both_writes']}; "
    f"problem_type that survived: {baseline['problem_type_that_survived']}"
  )
  print("working tree paths per type:")
  for ptype, names in current["paths"].items():
    print(f"  {ptype}: checkpoint={names['checkpoint_CPU']} stats={names['stats']}")
  distinct = len({tuple(v.values()) for v in current["paths"].values()}) == len(TYPES)
  print(f"  distinct: {distinct}; checkpoint files: {current['checkpoint_files']}")
  print(
    f"  tsp-report rc={current['report_returncode']} stats files: {current['stats_files_written_by_tsp_report']}"
    f" | {current['report_last_log_line'][:110]}"
  )
  path = common.write_json(
    "twin_paths/summary.json",
    {
      "baseline_head": baseline,
      "working_tree": current,
      "baseline_collides": collided,
      "working_tree_distinct": distinct,
    },
  )
  print(f"wrote {path}")
  return 0 if collided and distinct and current["report_returncode"] == 0 else 1


if __name__ == "__main__":
  raise SystemExit(main())
