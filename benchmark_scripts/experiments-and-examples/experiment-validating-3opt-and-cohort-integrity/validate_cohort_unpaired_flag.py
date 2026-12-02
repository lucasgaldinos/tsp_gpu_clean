#!/usr/bin/env python3
"""Task 18.7: divergent seeds fail the cohort check unless `--allow-unpaired-cohort`, and the report bytes do not move.

Part A, the flag. Two chapter 4 checkpoints of `eil51` (`CPU`, `FullGPUModular`) are copied into `results/` and the
`raw_seeds` of the second are shifted by 1000, so the paired tests would compare runs drawn from different random
numbers. `tsp-report` is run on that folder
  - with the baseline commit `2c756e3` (no cohort check): it reports as if nothing were wrong (the baseline),
  - with the working tree and no flag: `CohortIntegrityError`, exit code 2, nothing written,
  - with the working tree and `--allow-unpaired-cohort`: exit code 0 and a warning that names the divergence.

Part B, byte parity. `tsp-report` runs on the whole chapter 4 checkpoint folder (read-only input; `results/` of the
repository root does not exist on this machine, so this folder is the parity corpus), twice with the working tree and
once with the baseline commit `2c756e3`, all into `results/cohort_parity/`. A paired cohort must produce the same
bytes under the new check: every file of the working-tree run is compared with the baseline run and with the second
working-tree run. The only tolerated difference is the `Generated: <timestamp>` line of the Markdown/LaTeX tables,
normalised before comparing and counted separately.

Usage:
    PYTHONPATH=src .venv/bin/python benchmark_scripts/experiments-and-examples/\
experiment-validating-3opt-and-cohort-integrity/validate_cohort_unpaired_flag.py
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
  import subprocess

EXP_DIR: Path = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
  sys.path.insert(0, str(EXP_DIR))

import validation_common as common  # noqa: E402  (sys.path bootstrap above)

PROBLEM: str = "eil51"
ALGORITHMS: tuple[str, ...] = ("CPU", "FullGPUModular")
SEED_SHIFT: int = 1000
WORK_DIR: Path = common.RESULTS_DIR / "cohort_unpaired"
PARITY_DIR: Path = common.RESULTS_DIR / "cohort_parity"
_TIMESTAMP_LINE = re.compile(rb"^(.*Generated:\s*)\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}.*$", re.MULTILINE)


def build_divergent_corpus(root: Path) -> list[str]:
  """Copy two `eil51` checkpoints into `root/checkpoints`, shift the seeds of the second; return the seed prefixes."""
  shutil.rmtree(root, ignore_errors=True)
  target = root / "checkpoints"
  target.mkdir(parents=True)
  prefixes: list[str] = []
  for index, algorithm in enumerate(ALGORITHMS):
    payload = json.loads((common.CHAPTER4_CHECKPOINTS / f"{PROBLEM}_{algorithm}.json").read_text(encoding="utf-8"))
    if index == 1:
      payload["raw_seeds"] = [seed + SEED_SHIFT for seed in payload["raw_seeds"]]
    prefixes.append(f"{algorithm}: raw_seeds[:3]={payload['raw_seeds'][:3]}")
    (target / f"{PROBLEM}_{algorithm}.json").write_text(json.dumps(payload), encoding="utf-8")
  return prefixes


def summarise(label: str, completed: subprocess.CompletedProcess[str], output_dir: Path) -> dict[str, Any]:
  """Exit code, first error / warning line and the files `tsp-report` wrote."""
  lines = [line for line in completed.stderr.splitlines() if line.startswith(("ERROR", "WARNING"))]
  files = (
    sorted(str(p.relative_to(output_dir)) for p in output_dir.rglob("*") if p.is_file()) if output_dir.is_dir() else []
  )
  return {
    "run": label,
    "returncode": completed.returncode,
    "first_error_or_warning": lines[0][:230] if lines else "",
    "files_written": files,
  }


def part_a_flag() -> dict[str, Any]:
  """Baseline commit, current tree without the flag, working tree with the flag, on the divergent-seed corpus."""
  prefixes = build_divergent_corpus(WORK_DIR)
  checkpoints = WORK_DIR / "checkpoints"
  runs: dict[str, dict[str, Any]] = {}

  with tempfile.TemporaryDirectory() as scratch:
    head_src = common.export_baseline_src(Path(scratch))
    out = WORK_DIR / "head_no_flag"
    runs["head_no_flag"] = summarise("head_no_flag", common.run_report(checkpoints, out, head_src), out)

  out = WORK_DIR / "current_no_flag"
  runs["current_no_flag"] = summarise("current_no_flag", common.run_report(checkpoints, out, common.SRC_DIR), out)
  out = WORK_DIR / "current_allow_unpaired"
  runs["current_allow_unpaired"] = summarise(
    "current_allow_unpaired", common.run_report(checkpoints, out, common.SRC_DIR, "--allow-unpaired-cohort"), out
  )
  return {"corpus": prefixes, "runs": runs}


def normalised(path: Path) -> bytes:
  """File bytes with the `Generated: <timestamp>` stamp replaced by a fixed token."""
  return _TIMESTAMP_LINE.sub(rb"\1<timestamp>", path.read_bytes())


def compare_trees(left: Path, right: Path) -> dict[str, Any]:
  """File-by-file comparison of two output trees: raw-identical, identical after the timestamp, or different."""
  left_files = {p.relative_to(left) for p in left.rglob("*") if p.is_file()}
  right_files = {p.relative_to(right) for p in right.rglob("*") if p.is_file()}
  raw_identical: list[str] = []
  timestamp_only: list[str] = []
  different: list[str] = []
  for rel in sorted(left_files & right_files):
    if (left / rel).read_bytes() == (right / rel).read_bytes():
      raw_identical.append(str(rel))
    elif normalised(left / rel) == normalised(right / rel):
      timestamp_only.append(str(rel))
    else:
      different.append(str(rel))
  return {
    "files_compared": len(left_files & right_files),
    "only_in_left": sorted(map(str, left_files - right_files)),
    "only_in_right": sorted(map(str, right_files - left_files)),
    "byte_identical": len(raw_identical),
    "identical_after_timestamp_normalisation": len(timestamp_only),
    "timestamp_only_files": timestamp_only,
    "different": different,
  }


def part_b_parity() -> dict[str, Any]:
  """`tsp-report` on the chapter 4 checkpoints: current tree twice, baseline commit once, compared byte for byte."""
  shutil.rmtree(PARITY_DIR, ignore_errors=True)
  codes: dict[str, int] = {}
  corpus = common.CHAPTER4_CHECKPOINTS
  codes["current_a"] = common.run_report(corpus, PARITY_DIR / "current_a", common.SRC_DIR).returncode
  codes["current_b"] = common.run_report(corpus, PARITY_DIR / "current_b", common.SRC_DIR).returncode
  with tempfile.TemporaryDirectory() as scratch:
    head_src = common.export_baseline_src(Path(scratch))
    codes["head"] = common.run_report(corpus, PARITY_DIR / "head", head_src).returncode
  return {
    "corpus": str(common.CHAPTER4_CHECKPOINTS.relative_to(common.REPO_ROOT)),
    "checkpoint_files": len(list(common.CHAPTER4_CHECKPOINTS.glob("*.json"))),
    "returncodes": codes,
    "working_tree_vs_head": compare_trees(PARITY_DIR / "current_a", PARITY_DIR / "head"),
    "working_tree_vs_working_tree": compare_trees(PARITY_DIR / "current_a", PARITY_DIR / "current_b"),
  }


def main() -> int:
  """Run both parts, print the evidence, write `results/cohort_integrity_summary.json`."""
  part_a = part_a_flag()
  print("part A, divergent seeds:", *part_a["corpus"], sep="\n  ")
  for run in part_a["runs"].values():
    message = run["first_error_or_warning"][:170]
    print(f"  {run['run']}: rc={run['returncode']} files={len(run['files_written'])} | {message}")
  part_b = part_b_parity()
  print(f"part B, parity on {part_b['corpus']} ({part_b['checkpoint_files']} checkpoints), rc {part_b['returncodes']}")
  for key in ("working_tree_vs_head", "working_tree_vs_working_tree"):
    cmp = part_b[key]
    print(
      f"  {key}: {cmp['files_compared']} files, {cmp['byte_identical']} byte-identical, "
      f"{cmp['identical_after_timestamp_normalisation']} identical after the Generated stamp "
      f"({', '.join(cmp['timestamp_only_files'])}), {len(cmp['different'])} different, "
      f"only-left {len(cmp['only_in_left'])}, only-right {len(cmp['only_in_right'])}"
    )
  path = common.write_json("cohort_integrity_summary.json", {"part_a": part_a, "part_b": part_b})
  print(f"wrote {path}")

  runs = part_a["runs"]
  flag_ok = (
    runs["head_no_flag"]["returncode"] == 0
    and runs["current_no_flag"]["returncode"] == 2
    and not runs["current_no_flag"]["files_written"]
    and runs["current_allow_unpaired"]["returncode"] == 0
  )
  parity_ok = all(
    not part_b[key]["different"] and not part_b[key]["only_in_left"] and not part_b[key]["only_in_right"]
    for key in ("working_tree_vs_head", "working_tree_vs_working_tree")
  ) and all(code == 0 for code in part_b["returncodes"].values())
  return 0 if flag_ok and parity_ok else 1


if __name__ == "__main__":
  raise SystemExit(main())
