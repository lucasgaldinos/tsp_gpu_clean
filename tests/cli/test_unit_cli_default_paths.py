"""`tsp-report -i` and `tsp-benchmark --output-dir` default to `results` (`B1`).

The default is relative to the working directory; a missing default directory still fails loudly through
the existing `FileNotFoundError` path (exit status 1), never by creating an empty report.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cli.benchmark import build_parser as build_benchmark_parser
from cli.report import build_parser as build_report_parser
from cli.report import main as report_main

if TYPE_CHECKING:
  import pytest


def _write_results(results_dir: Path) -> None:
  ckpt = results_dir / "checkpoints"
  ckpt.mkdir(parents=True)
  for algorithm in ("CPU", "GPU"):
    payload: dict[str, Any] = {
      "problem_name": "tiny",
      "problem_size": 5,
      "problem_type": "TSP",
      "optimal_cost": 100.0,
      "algorithm": algorithm,
      "backend": "CPU",
      "repetitions": 2,
      "successful_runs": 2,
      "mean_time": 1.0,
      "std_time": 0.1,
      "mean_cost": 105.0,
      "std_cost": 1.0,
      "best_cost": 104.0,
      "worst_cost": 106.0,
      "mean_gap": 5.0,
      "std_gap": 1.0,
      "best_gap": 4.0,
      "raw_times": [1.0, 1.1],
      "raw_costs": [104.0, 106.0],
      "raw_gaps": [4.0, 6.0],
      "raw_seeds": [42, 43],
    }
    (ckpt / f"tiny_{algorithm}.json").write_text(json.dumps(payload), encoding="utf-8")


def test_parsers_default_to_the_results_directory() -> None:
  """WHAT: parse with no input/output argument. EXPECTED: `Path('results')` for both CLIs."""
  assert build_report_parser().parse_args([]).checkpoints == Path("results")
  args = build_benchmark_parser().parse_args(["--config-dir", "configs"])
  assert args.output_dir == Path("results")


def test_report_default_reads_results_and_writes_beside_checkpoints(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """WHAT: `tsp-report` with no `-i`/`-o` inside a directory holding `results/checkpoints/`.

  EXPECTED: exit 0 and `results/tables`, `results/problem_statistics` written (output defaults to the input dir).
  """
  _write_results(tmp_path / "results")
  monkeypatch.chdir(tmp_path)
  assert report_main(["--reports", "markdown"]) == 0
  assert (tmp_path / "results" / "tables" / "benchmark.md").is_file()
  assert (tmp_path / "results" / "problem_statistics" / "tiny_stats.json").is_file()


def test_report_missing_default_directory_fails_loudly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  """WHAT: `tsp-report` with no `-i` where `results/` does not exist. EXPECTED: exit 1 and nothing created."""
  monkeypatch.chdir(tmp_path)
  assert report_main([]) == 1
  assert not (tmp_path / "results").exists()
