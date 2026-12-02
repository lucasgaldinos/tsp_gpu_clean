"""CLI entrypoint for regenerating benchmark reports directly from JSON checkpoints.

Reads ``checkpoints/*.json`` without re-running any solver or touching DuckDB,
and emits selectable per-problem statistics JSONs, Markdown/LaTeX summary tables,
``benchmark_macros.tex``, Demšar Critical Difference TikZ diagrams, and vector
scaling figures (PDF/SVG), styled via an optional ``--report-style`` JSON file.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from benchmarking.analysis.cohort import BenchmarkCohort, CohortIntegrityError, derive_problem_configs
from benchmarking.analysis.cohort_analysis import analyze_cohort
from benchmarking.analysis.problem_statistics import analyze_problem
from benchmarking.analysis.statistics import StatisticalAnalyzer
from benchmarking.reporting.console import log_cohort_analysis, log_problem_analysis
from benchmarking.reporting.generator import generate_result_tables
from benchmarking.reporting.style import (
  ALL_REPORT_ARTIFACTS,
  ReportStyle,
  load_report_style,
  parse_report_artifacts,
)
from benchmarking.runner.checkpoint_io import (
  CheckpointManager,
  load_checkpoints_with_sources,
  save_problem_statistics,
)
from benchmarking.runner.config_loader import ProblemConfig, load_problems_config

if TYPE_CHECKING:
  from collections.abc import Sequence

  from benchmarking.reporting.style import ReportArtifact


def _load_problem_configs(
  all_results: dict[str, dict[str, dict[str, Any]]],
  config_dir: Path | None,
  problems_config: Path | None = None,
  problem_type: str | None = None,
) -> list[ProblemConfig]:
  """Build ``ProblemConfig`` entries from optional ``problems.json`` plus checkpoint metadata.

  With ``problem_type`` set, a catalogue entry that declares another ``problem_type`` is ignored for this
  cohort, so the optimum of a ``TSP`` twin never becomes the reference of its ``CVRP`` sibling.
  """
  explicit: list[ProblemConfig] | None = None
  if problems_config is not None:
    explicit = load_problems_config(problems_config)
  elif config_dir is not None:
    if not config_dir.is_dir():
      raise FileNotFoundError(f"Configuration directory not found: '{config_dir}'")
    if (config_dir / "problems.json").is_file():
      explicit = load_problems_config(config_dir)
  if explicit is not None and problem_type is not None:
    explicit = [cfg for cfg in explicit if cfg.problem_type is None or cfg.problem_type == problem_type]
  return derive_problem_configs(all_results, explicit)


def _sources_for_type(
  sources: dict[tuple[str, str, str], str],
  problem_type: str,
) -> dict[tuple[str, str], str]:
  """Project the ``(problem, type, algorithm)`` source map onto the ``(problem, algorithm)`` cells of one type."""
  return {(problem, algorithm): name for (problem, ptype, algorithm), name in sources.items() if ptype == problem_type}


def build_parser() -> argparse.ArgumentParser:
  """Build the argument parser for standalone report regeneration."""
  parser = argparse.ArgumentParser(
    prog="tsp-report",
    description=(
      "Regenerate statistical summaries, Markdown/LaTeX tables, quantitative macros, "
      "Demšar CD TikZ diagrams, and scaling figures directly from JSON checkpoints (no DuckDB required)."
    ),
  )
  parser.add_argument(
    "-i",
    "--checkpoints",
    type=Path,
    default=Path("results"),
    help=(
      "Path to checkpoints directory containing *.json files, or parent results directory containing "
      "checkpoints/ (default: 'results', relative to the working directory)"
    ),
  )
  parser.add_argument(
    "-o",
    "--output-dir",
    type=Path,
    default=None,
    help=(
      "Output root directory for tables/, figures/, and problem_statistics/ "
      "(default: parent of checkpoints/ when named 'checkpoints', else the input directory; "
      "so the default input 'results' writes results/tables, results/figures, ...)"
    ),
  )
  parser.add_argument(
    "--config-dir",
    type=Path,
    default=None,
    help="Optional configuration directory containing problems.json for problem sizes and reference optima",
  )
  parser.add_argument(
    "--problems-config",
    type=Path,
    default=None,
    help="Optional direct path to a problems.json file for problem sizes and reference optima",
  )
  parser.add_argument(
    "--benchmark-name",
    type=str,
    default="benchmark",
    help="Base filename stem for generated tables and CD diagrams (default: benchmark)",
  )
  parser.add_argument(
    "--baseline-algorithm",
    "--baseline",
    type=str,
    default=None,
    dest="baseline_algorithm",
    help="Baseline algorithm name for speedup calculations (default: first algorithm found)",
  )
  parser.add_argument(
    "--reports",
    nargs="+",
    type=str,
    default=None,
    metavar="ARTIFACT",
    help=("Report artifacts to emit: 'all' (default), 'none', or any subset of markdown, latex, macros, cd, plots"),
  )
  parser.add_argument(
    "--report-style",
    type=Path,
    default=None,
    help="Optional JSON file configuring display names, labels, decimal separators, and size thresholds",
  )
  parser.add_argument(
    "--include-size-category-table",
    action="store_true",
    help="Include Table 3 (best algorithm by problem size stratum) in Markdown and LaTeX outputs",
  )
  parser.add_argument(
    "--skip-problem-stats",
    action="store_true",
    help="Skip writing per-problem JSON summaries under problem_statistics/",
  )
  parser.add_argument(
    "--allow-unpaired-cohort",
    action="store_true",
    help=(
      "Exempt ONLY divergent seeds and run counts across the algorithms of a problem: the analysis then "
      "truncates to the common prefix of runs and the report states the exception and the divergent "
      "checkpoints. Divergent dimension and optimum under one problem name remain errors. Checkpoints of "
      "different problem types are never compared: each type is reported as its own cohort."
    ),
  )
  parser.add_argument(
    "--log-level",
    type=str.upper,
    choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    default="INFO",
    help="Set logging verbosity level (default: INFO)",
  )
  return parser


def main(argv: Sequence[str] | None = None) -> int:
  """Execute the standalone checkpoint-to-report CLI command."""
  parser = build_parser()
  args = parser.parse_args(argv)

  resolved_log_level = getattr(logging, args.log_level.upper(), logging.INFO)
  logging.basicConfig(
    level=resolved_log_level,
    format="%(levelname)s: %(message)s",
  )
  logging.getLogger().setLevel(resolved_log_level)

  try:
    selected_reports = parse_report_artifacts(args.reports, default=ALL_REPORT_ARTIFACTS)
  except ValueError as exc:
    logging.error("%s", exc)
    return 2

  report_style: ReportStyle | None = None
  if args.report_style is not None:
    try:
      report_style = load_report_style(args.report_style)
    except (FileNotFoundError, ValueError) as exc:
      logging.error("%s", exc)
      return 2

  try:
    results_by_type, sources = load_checkpoints_with_sources(args.checkpoints)
  except FileNotFoundError as exc:
    logging.error("%s", exc)
    return 1
  except ValueError as exc:
    logging.error("%s", exc)
    return 2

  if not results_by_type:
    logging.error("No valid checkpoint JSON files found in '%s'.", args.checkpoints)
    return 1

  ckpt_input = Path(args.checkpoints)
  if args.output_dir is not None:
    output_root = Path(args.output_dir)
  elif ckpt_input.name == "checkpoints":
    output_root = ckpt_input.parent
  else:
    output_root = ckpt_input

  # One cohort per problem type: the rank and paired tests compare algorithms on one task, so checkpoints
  # of different types (a `TSP` twin of a `CVRP` instance, `ATSP`, `HCP`, ...) are never pooled (`DP18-4`).
  # Every cohort is validated before any output exists: the paired tests need common seeds and one
  # instance; the flag exempts only divergent seeds and run counts.
  problem_types = sorted(results_by_type)
  multi_type = len(problem_types) > 1
  cohorts: list[tuple[str, dict[str, dict[str, dict[str, Any]]], list[ProblemConfig], BenchmarkCohort]] = []
  for problem_type in problem_types:
    all_results = results_by_type[problem_type]
    try:
      problem_configs = _load_problem_configs(all_results, args.config_dir, args.problems_config, problem_type)
    except (FileNotFoundError, ValueError) as exc:
      logging.error("%s", exc)
      return 2
    try:
      cohort = BenchmarkCohort.from_results(
        all_results,
        problem_configs,
        algorithm_order=report_style.algorithm_order if report_style is not None else None,
        sources=_sources_for_type(sources, problem_type),
        allow_unpaired=args.allow_unpaired_cohort,
      )
    except CohortIntegrityError as exc:
      logging.error("%s", exc)
      return 2
    for note in cohort.unpaired_notes:
      logging.warning("--allow-unpaired-cohort in effect: %s", note)
    cohorts.append((problem_type, all_results, problem_configs, cohort))

  if multi_type:
    logging.info("Problem types found: %s; each is reported as its own cohort.", ", ".join(problem_types))

  total_problems = 0
  for problem_type, all_results, problem_configs, cohort in cohorts:
    total_problems += len(all_results)
    _report_cohort(
      args=args,
      selected_reports=selected_reports,
      report_style=report_style,
      output_root=output_root,
      ckpt_input=ckpt_input,
      problem_type=problem_type,
      multi_type=multi_type,
      all_results=all_results,
      problem_configs=problem_configs,
      cohort=cohort,
    )

  artifacts_desc = ",".join(selected_reports) if selected_reports else "none"
  logging.info("Reports regenerated in %s (%d problem(s), artifacts=%s).", output_root, total_problems, artifacts_desc)
  return 0


def _report_cohort(
  *,
  args: argparse.Namespace,
  selected_reports: Sequence[ReportArtifact],
  report_style: ReportStyle | None,
  output_root: Path,
  ckpt_input: Path,
  problem_type: str,
  multi_type: bool,
  all_results: dict[str, dict[str, dict[str, Any]]],
  problem_configs: list[ProblemConfig],
  cohort: BenchmarkCohort,
) -> None:
  """Write the statistics JSONs and report artifacts of one problem-type cohort.

  File names gain ``_<problem_type>`` only when ``multi_type`` (several types share the output
  directory); a single-type directory keeps its historical names.
  """
  cfg_by_name = {cfg.name: cfg for cfg in problem_configs}
  analyzer = StatisticalAnalyzer()
  name_suffix = f"_{problem_type}" if multi_type else ""

  if not args.skip_problem_stats:
    resolved_ckpt_dir = (ckpt_input / "checkpoints") if (ckpt_input / "checkpoints").is_dir() else ckpt_input
    checkpoint_manager = CheckpointManager(
      checkpoint_dir=resolved_ckpt_dir,
      problem_stats_dir=output_root / "problem_statistics",
    )
    for problem_name, alg_results in sorted(all_results.items()):
      cfg = cfg_by_name[problem_name]
      first_entry = next(iter(alg_results.values()))
      meta = first_entry.get("problem_metadata") if isinstance(first_entry.get("problem_metadata"), dict) else None
      # Without an optimum the gap is an RPD from the cohort's best cost, recorded as `gap_reference`.
      reference = cohort.gap_reference(problem_name)
      reference_cost = reference.cost if reference.kind == "cohort_best" else None
      problem_analysis = analyze_problem(
        problem_name=problem_name,
        optimal_cost=cfg.optimal,
        results=alg_results,
        analyzer=analyzer,
        baseline_algorithm=args.baseline_algorithm,
        strict_lengths=not args.allow_unpaired_cohort,
        reference_cost=reference_cost,
      )
      log_problem_analysis(problem_analysis)
      save_problem_statistics(
        problem_name=problem_name,
        problem_size=cfg.size,
        optimal_cost=cfg.optimal,
        problem_results=alg_results,
        statistical_test_results=problem_analysis.to_dict(),
        checkpoint_manager=checkpoint_manager,
        problem_metadata=meta,
        reference_cost=reference_cost,
        problem_type=problem_type if multi_type else None,
      )

  cohort_analysis = None
  if len(all_results) > 1 or selected_reports:
    cohort_analysis = analyze_cohort(
      cohort,
      baseline_algorithm=args.baseline_algorithm,
      alpha=analyzer.alpha,
    )
    if len(all_results) > 1:
      log_cohort_analysis(cohort_analysis)

  if selected_reports:
    tables_dir = output_root / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    generate_result_tables(
      all_results=all_results,
      problem_configs=problem_configs,
      output_dir=tables_dir,
      benchmark_name=args.benchmark_name,
      baseline_algorithm=args.baseline_algorithm,
      include_size_category_table=args.include_size_category_table,
      style=report_style,
      artifacts=selected_reports,
      analysis=cohort_analysis,
      name_suffix=name_suffix,
    )


if __name__ == "__main__":
  sys.exit(main())
