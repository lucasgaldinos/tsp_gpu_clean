"""Typed, immutable benchmark cohort view for statistical analysis and reporting.

Parses and validates nested benchmark result dictionaries (``problem -> algorithm -> metrics``)
once at the module boundary, exposing flat, single-source query methods for complete-case
matrices, finite metric extraction, paired Fleming & Wallace geometric speedups, quality
metric fallback (``mean_gap`` vs. ``mean_cost``), and per-algorithm cohort summaries.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from benchmarking.analysis.constrained_statistics import (
  compute_seed_averaged_deb_ranks,
  extract_entry_normalized_violations,
)
from benchmarking.analysis.gap_reference import (
  AggregateGapReference,
  GapReference,
  GapReferenceKind,
  aggregate_reference,
  reference_gap_percent,
  resolve_gap_reference,
)
from benchmarking.analysis.hcp import is_hcp_entry, is_hcp_problem
from benchmarking.analysis.stats_utils import (
  finite_metric,
  geometric_mean_ratios,
  resolve_baseline_algorithm,
)
from benchmarking.typing_utils import is_any_list, is_any_seq
from data_models.problem import VRP_PROBLEM_TYPES

if TYPE_CHECKING:
  from collections.abc import Sequence

  from numpy.typing import NDArray

  from benchmarking.runner.config_loader import ProblemConfig


def _positive_int(value: Any) -> int | None:
  """Return positive integer value when ``value`` is a finite non-bool numeric > 0."""
  num = finite_metric(value)
  if num is None or num <= 0.0:
    return None
  return int(num)


def _positive_float(value: Any) -> float | None:
  """Return positive float value when ``value`` is a finite non-bool numeric > 0."""
  num = finite_metric(value)
  if num is None or num <= 0.0:
    return None
  return num


def resolve_algorithm_names(
  all_results: Mapping[str, Mapping[str, Mapping[str, Any]]],
  algorithm_order: Sequence[str] | None = None,
) -> list[str]:
  """Collect unique algorithm names in requested display order followed by discovery order."""
  ordered: dict[str, None] = {}
  if algorithm_order:
    for algo in algorithm_order:
      if any(algo in prob_res for prob_res in all_results.values()):
        ordered.setdefault(algo, None)
  for prob_res in all_results.values():
    for algo in prob_res:
      ordered.setdefault(algo, None)
  return list(ordered.keys())


def extract_entry_size(entry: Mapping[str, Any]) -> int | None:
  """Extract problem dimension from a checkpoint/result entry when present."""
  size: int | None = _positive_int(entry.get("problem_size"))
  if size is not None:
    return size
  meta = entry.get("problem_metadata")
  if isinstance(meta, Mapping):
    return _positive_int(meta.get("dimension") or meta.get("size"))
  return None


def derive_problem_configs(
  all_results: Mapping[str, Mapping[str, Mapping[str, Any]]],
  explicit_configs: Sequence[ProblemConfig] | None = None,
) -> list[ProblemConfig]:
  """Build ``ProblemConfig`` entries from explicit metadata plus checkpoint fallback fields.

  Explicit entries take precedence; any missing problem derives its ``size`` and optional
  ``optimal`` cost from the first valid checkpoint payload for that instance. Returned list
  is deterministically ordered by ``(size, name)``.
  """
  from benchmarking.runner.config_loader import ProblemConfig

  config_map: dict[str, ProblemConfig] = {cfg.name: cfg for cfg in (explicit_configs or ())}
  resolved: list[ProblemConfig] = []

  for problem_name in sorted(all_results.keys()):
    if problem_name in config_map:
      resolved.append(config_map[problem_name])
      continue

    size: int = 0
    optimal: float | None = None
    for entry in all_results[problem_name].values():
      if size == 0:
        found_size: int | None = extract_entry_size(entry)
        if found_size is not None:
          size = found_size
      if optimal is None:
        optimal = _positive_float(entry.get("optimal_cost"))
      if size > 0 and optimal is not None:
        break

    resolved.append(ProblemConfig(name=problem_name, optimal=optimal, size=size))

  resolved.sort(key=lambda cfg: (cfg.size, cfg.name))
  return resolved


class CohortIntegrityError(ValueError):
  """A cohort that the paired/ranked tests cannot treat as comparable (`DP18-4`, `BUG-120` to `BUG-122`)."""


def _cell_label(sources: Mapping[tuple[str, str], str] | None, problem: str, algorithm: str) -> str:
  """Checkpoint file name of one ``(problem, algorithm)`` cell, or ``problem:algorithm`` when unknown."""
  if sources is not None and (problem, algorithm) in sources:
    return sources[(problem, algorithm)]
  return f"{problem}:{algorithm}"


def _describe_groups(groups: Mapping[Any, Sequence[str]]) -> str:
  """Render ``value -> files`` groups as ``file_a, file_b=value; file_c=value``."""
  return "; ".join(f"{', '.join(files)}={value}" for value, files in groups.items())


def _seed_summary(seeds: tuple[int, ...]) -> str:
  """Compact rendering of a seed prefix: all of it when short, else the first and last seeds."""
  if len(seeds) <= 4:
    return str(list(seeds))
  return f"[{seeds[0]}, {seeds[1]}, ..., {seeds[-1]}] ({len(seeds)} seeds)"


def _entry_run_count(entry: Mapping[str, Any]) -> int | None:
  """Number of stored runs of one cell (``raw_costs`` length, else ``successful_runs``)."""
  raw_costs = entry.get("raw_costs")
  if is_any_seq(raw_costs):
    return len(raw_costs)
  return _positive_int(entry.get("successful_runs"))


def _entry_seeds(entry: Mapping[str, Any]) -> tuple[int, ...] | None:
  """``raw_seeds`` of one cell as a tuple, or ``None`` when the checkpoint stores none."""
  raw_seeds = entry.get("raw_seeds")
  if not is_any_seq(raw_seeds):
    return None
  return tuple(int(s) for s in raw_seeds)


def _validate_problem(
  problem: str,
  prob_res: Mapping[str, Mapping[str, Any]],
  sources: Mapping[tuple[str, str], str] | None,
) -> tuple[list[str], list[str]]:
  """Return ``(identity_errors, pairing_issues)`` for the algorithms of one problem name."""
  algs = list(prob_res)
  label = {alg: _cell_label(sources, problem, alg) for alg in algs}
  identity: list[str] = []
  pairing: list[str] = []

  is_hcp = is_hcp_problem(prob_res)
  fields: list[tuple[str, Mapping[str, Any]]] = [
    ("problem_type", {a: str(prob_res[a].get("problem_type") or "TSP") for a in algs}),
    ("dimension", {a: extract_entry_size(prob_res[a]) for a in algs}),
  ]
  if not is_hcp:  # the optimum of an HCP instance is never used: its gap is undefined (`DP18-10`)
    fields.append(("optimum", {a: _positive_float(prob_res[a].get("optimal_cost")) for a in algs}))
  for field_name, values in fields:
    groups: dict[Any, list[str]] = {}
    for alg in algs:
      value = values[alg]
      if field_name == "dimension" and value is None:
        continue
      groups.setdefault(value, []).append(label[alg])
    if len(groups) > 1:
      identity.append(f"problem {problem!r}: {field_name} differs across checkpoints: {_describe_groups(groups)}")

  counts = {alg: _entry_run_count(prob_res[alg]) for alg in algs}
  count_groups: dict[Any, list[str]] = {}
  for alg in algs:
    if counts[alg] is not None:
      count_groups.setdefault(counts[alg], []).append(label[alg])
  if len(count_groups) > 1:
    pairing.append(f"problem {problem!r}: run count differs across checkpoints: {_describe_groups(count_groups)}")

  known_counts = [c for c in counts.values() if c is not None]
  prefix = min(known_counts) if known_counts else 0
  seed_groups: dict[Any, list[str]] = {}
  missing: list[str] = []
  for alg in algs:
    seeds = _entry_seeds(prob_res[alg])
    if seeds is None:
      missing.append(label[alg])
      continue
    seed_groups.setdefault(seeds[:prefix], []).append(label[alg])
  if len(seed_groups) > 1 or (seed_groups and missing):
    detail = _describe_groups({_seed_summary(k): v for k, v in seed_groups.items()})
    if missing:
      detail += f"; no raw_seeds stored: {', '.join(missing)}"
    pairing.append(f"problem {problem!r}: raw_seeds differ over the common prefix of {prefix} run(s): {detail}")
  return identity, pairing


def validate_cohort(
  all_results: Mapping[str, Mapping[str, Mapping[str, Any]]],
  *,
  sources: Mapping[tuple[str, str], str] | None = None,
  allow_unpaired: bool = False,
) -> tuple[str, ...]:
  """Check that every algorithm of a problem solved the same instance on paired runs.

  The paired tests (Wilcoxon/Holm per problem, Friedman/Nemenyi across problems; Demsar, 2006) pair
  run ``i`` of each algorithm, which needs common random numbers (``run_seed = seed_base + run_idx``),
  one instance, and one task. Always an error: ``problem_type``, dimension or optimum differing under
  one problem name, and more than one ``problem_type`` in the cohort. Errors unless ``allow_unpaired``:
  run counts or ``raw_seeds`` (over the common prefix) differing.

  The ``tsp-report`` path never trips the multi-type rule: it partitions the checkpoints by
  ``problem_type`` and validates one cohort per type. The rule stays as a guard for direct callers that
  hand one mixed ``problem -> algorithm`` mapping to ``BenchmarkCohort.from_results``.

  Args:
      all_results: ``problem -> algorithm -> checkpoint payload``.
      sources: Optional ``(problem, algorithm) -> checkpoint file name`` used to name divergent files.
      allow_unpaired: Exempt divergent seeds and run counts, returning them as notes instead.

  Returns:
      The exempted pairing issues (empty unless ``allow_unpaired`` and some cell diverges).

  Raises:
      CohortIntegrityError: Listing every violation with the checkpoint files involved.
  """
  errors: list[str] = []
  notes: list[str] = []
  types_by_problem: dict[str, str] = {}
  for problem in sorted(all_results):
    prob_res = all_results[problem]
    identity, pairing = _validate_problem(problem, prob_res, sources)
    errors.extend(identity)
    if allow_unpaired:
      notes.extend(pairing)
    else:
      errors.extend(pairing)
    first = next(iter(prob_res.values()), None)
    if first is not None:
      types_by_problem[problem] = str(first.get("problem_type") or "TSP")

  distinct_types = sorted(set(types_by_problem.values()))
  if len(distinct_types) > 1:
    by_type = {t: [p for p, pt in sorted(types_by_problem.items()) if pt == t] for t in distinct_types}
    errors.append(
      f"cohort mixes problem types {distinct_types}: "
      + "; ".join(f"{t}: {', '.join(ps)}" for t, ps in by_type.items())
      + " (Friedman/Nemenyi rank methods over instances of one task)"
    )

  if errors:
    raise CohortIntegrityError("Cohort is not comparable:\n  - " + "\n  - ".join(errors))
  return tuple(notes)


@dataclass(frozen=True)
class SpeedupSummary:
  """Paired geometric mean speedup summary (Fleming & Wallace, 1986)."""

  geomean: float | None
  sample_size: int


@dataclass(frozen=True)
class AlgorithmAggregate:
  """Aggregated cross-problem descriptive statistics for one algorithm."""

  algorithm: str
  n_problems: int
  mean_gap: float | None
  std_gap: float | None
  mean_cost: float | None
  std_cost: float | None
  mean_time: float | None
  std_time: float | None
  mean_feasibility_rate: float | None = None
  mean_vehicles: float | None = None
  gap_reference: AggregateGapReference | None = None
  """Reference of ``mean_gap``/``std_gap``: optimum, cohort best (RPD), or both across problems."""


def _mean_and_sample_std(values: Sequence[float]) -> tuple[float | None, float | None]:
  """Compute ``(mean, sample_std)`` with Bessel's correction (``ddof=1``; ``0.0`` for ``N=1``)."""
  if not values:
    return None, None
  arr = np.asarray(values, dtype=float)
  mean_val = float(np.mean(arr))
  std_val = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
  return mean_val, std_val


@dataclass(frozen=True)
class BenchmarkCohort:
  """Immutable analytical view over a multi-problem, multi-algorithm benchmark cohort."""

  results: Mapping[str, Mapping[str, Mapping[str, Any]]]
  problems: tuple[str, ...]
  algorithms: tuple[str, ...]
  problem_configs: tuple[ProblemConfig, ...]
  _config_by_name: Mapping[str, ProblemConfig]
  unpaired_notes: tuple[str, ...] = ()
  """Seed/run-count divergences exempted by ``allow_unpaired`` (empty for a paired cohort)."""

  @classmethod
  def from_results(
    cls,
    all_results: Mapping[str, Mapping[str, Mapping[str, Any]]],
    problem_configs: Sequence[ProblemConfig] | None = None,
    *,
    algorithm_order: Sequence[str] | None = None,
    sort_problems: bool = True,
    sources: Mapping[tuple[str, str], str] | None = None,
    allow_unpaired: bool = False,
  ) -> BenchmarkCohort:
    """Construct a ``BenchmarkCohort`` after validating that its algorithms are comparable.

    See ``validate_cohort``: divergent ``problem_type``, dimension, optimum, or more than one
    ``problem_type`` in the cohort always raise ``CohortIntegrityError``; divergent run counts or
    ``raw_seeds`` raise it too unless ``allow_unpaired`` (recorded in ``unpaired_notes``).
    ``sources`` maps ``(problem, algorithm)`` to the checkpoint file name used in error messages.
    """
    unpaired_notes = validate_cohort(all_results, sources=sources, allow_unpaired=allow_unpaired)
    problems = tuple(sorted(all_results.keys()) if sort_problems else list(all_results.keys()))
    algorithms = tuple(resolve_algorithm_names(all_results, algorithm_order))
    resolved_configs = tuple(derive_problem_configs(all_results, problem_configs))
    config_by_name = {cfg.name: cfg for cfg in resolved_configs}
    return cls(
      results=all_results,
      problems=problems,
      algorithms=algorithms,
      problem_configs=resolved_configs,
      _config_by_name=config_by_name,
      unpaired_notes=unpaired_notes,
    )

  def baseline(self, requested: str | None = None, algorithms: Sequence[str] | None = None) -> str:
    """Resolve the baseline algorithm name preserving canonical display/insertion order."""
    target_algs = self.algorithms if algorithms is None else algorithms
    return resolve_baseline_algorithm(target_algs, requested)

  def problem_size(self, problem: str) -> int | None:
    """Return problem city count (> 0) if known from config or checkpoint metadata."""
    cfg = self._config_by_name.get(problem)
    if cfg is not None and cfg.size > 0:
      return int(cfg.size)
    for entry in self.results.get(problem, {}).values():
      found = extract_entry_size(entry)
      if found is not None:
        return found
    return None

  def problem_optimal(self, problem: str) -> float | None:
    """Return reference optimal tour cost when known (> 0), else ``None`` (always ``None`` for `HCP`)."""
    if is_hcp_problem(self.results.get(problem, {})):
      return None
    cfg = self._config_by_name.get(problem)
    if cfg is not None and cfg.optimal is not None and cfg.optimal > 0:
      return float(cfg.optimal)
    for entry in self.results.get(problem, {}).values():
      found = _positive_float(entry.get("optimal_cost"))
      if found is not None:
        return found
    return None

  def gap_reference(self, problem: str) -> GapReference:
    """Reference the reported gap of ``problem`` is measured against (optimum, cohort best, or none)."""
    return resolve_gap_reference(self.results.get(problem, {}), self.problem_optimal(problem))

  def reported_gap(self, problem: str, algorithm: str) -> float | None:
    """Gap shown in tables, macros and the console for ``(problem, algorithm)``.

    The stored ``mean_gap`` (optimality gap) when the problem has an optimum, the RPD from the cohort's
    best cost when it has none, ``None`` for `HCP` or an infeasible-only cell. The statistical tests keep
    reading ``metric(..., "mean_gap")`` and are therefore unaffected by the cohort-best fallback.
    """
    reference = self.gap_reference(problem)
    if reference.kind == "optimal":
      return self.metric(problem, algorithm, "mean_gap")
    if reference.kind == "cohort_best":
      return reference_gap_percent(self.metric(problem, algorithm, "mean_cost"), reference.cost)
    return None

  def entry(self, problem: str, algorithm: str) -> Mapping[str, Any] | None:
    """Return the raw result mapping for ``(problem, algorithm)`` if present."""
    prob_res = self.results.get(problem)
    if prob_res is None:
      return None
    return prob_res.get(algorithm)

  def metric(self, problem: str, algorithm: str, metric_key: str) -> float | None:
    """Extract one finite numeric metric from ``(problem, algorithm)``, or ``None``."""
    rec = self.entry(problem, algorithm)
    if rec is None:
      return None
    if metric_key == "mean_gap" and is_hcp_entry(rec):
      return None  # HCP costs count non-graph edges: no gap whatever the stored value (`DP18-10`)
    return finite_metric(rec.get(metric_key))

  def algorithms_for_problem(
    self,
    problem: str,
    algorithms: Sequence[str] | None = None,
  ) -> list[str]:
    """Return ordered algorithms present for ``problem``."""
    prob_res = self.results.get(problem, {})
    target_algs = self.algorithms if algorithms is None else algorithms
    return [alg for alg in target_algs if alg in prob_res]

  def algorithm_metric_values(
    self,
    algorithm: str,
    metric_key: str,
    problems: Sequence[str] | None = None,
  ) -> list[float]:
    """Collect finite metric values for ``algorithm`` across ``problems``."""
    target_probs = self.problems if problems is None else problems
    return [val for p in target_probs if (val := self.metric(p, algorithm, metric_key)) is not None]

  def complete_problems(
    self,
    algorithms: Sequence[str] | None = None,
    problems: Sequence[str] | None = None,
    metric_key: str | None = None,
  ) -> list[str]:
    """Return problems having entries (and optional finite ``metric_key``) for every target algorithm."""
    target_algs = self.algorithms if algorithms is None else algorithms
    target_probs = self.problems if problems is None else problems
    if not target_algs:
      return []

    if metric_key is None:
      return [p for p in target_probs if p in self.results and all(a in self.results[p] for a in target_algs)]
    return [
      p
      for p in target_probs
      if p in self.results and all(self.metric(p, a, metric_key) is not None for a in target_algs)
    ]

  @property
  def is_vrp_cohort(self) -> bool:
    """Return True when any cell is a VRP variant or exhibits feasibility_rate < 100%."""
    for prob_res in self.results.values():
      for rec in prob_res.values():
        if rec.get("problem_type") in VRP_PROBLEM_TYPES:
          return True
        feas_rate = finite_metric(rec.get("feasibility_rate"))
        if feas_rate is not None and feas_rate < 100.0 - 1e-9:
          return True
    return False

  def _entry_is_infeasible(self, rec: Mapping[str, Any]) -> bool:
    """Return True when a ``(problem, algorithm)`` cell contains any infeasible repetition."""
    raw_feas = rec.get("raw_is_feasible")
    if is_any_list(raw_feas) and raw_feas:
      return not all(bool(v) for v in raw_feas)
    feas_rate = finite_metric(rec.get("feasibility_rate"))
    if feas_rate is not None:
      return feas_rate < 100.0 - 1e-9
    feas_runs = rec.get("feasible_runs")
    succ_runs = rec.get("successful_runs")
    if isinstance(feas_runs, int) and isinstance(succ_runs, int) and succ_runs > 0:
      return feas_runs < succ_runs
    if isinstance(feas_runs, int) and feas_runs == 0 and finite_metric(rec.get("mean_cost")) is None:
      return True
    return False

  def _entry_mean_violation(self, rec: Mapping[str, Any]) -> float:
    """Return mean dimensionless violation ``hat_nu`` for an infeasible cell."""
    viols = extract_entry_normalized_violations(rec)
    if viols:
      arr = np.asarray(viols, dtype=np.float64)
      finite = arr[np.isfinite(arr)]
      if finite.size > 0:
        return float(np.mean(finite))
    feas_rate = finite_metric(rec.get("feasibility_rate"))
    if feas_rate is not None:
      return max(0.0, 100.0 - feas_rate)
    return 1.0

  def has_infeasibility(
    self,
    algorithms: Sequence[str] | None = None,
    problems: Sequence[str] | None = None,
  ) -> bool:
    """Return True when any cell in the requested slice contains infeasible runs."""
    target_algs = self.algorithms if algorithms is None else algorithms
    target_probs = self.problems if problems is None else problems
    for p in target_probs:
      prob_res = self.results.get(p)
      if prob_res is None:
        continue
      for a in target_algs:
        rec = prob_res.get(a)
        if rec is not None and self._entry_is_infeasible(rec):
          return True
    return False

  def quality_score_matrix(
    self,
    metric_key: str,
    algorithms: Sequence[str] | None = None,
    problems: Sequence[str] | None = None,
  ) -> tuple[list[str], NDArray[np.float64]]:
    """Build complete-case ``(valid_problems, matrix[N, k])`` with seed-averaged Deb ranks when infeasible.

    When every cell in the slice is 100% feasible, delegates directly to ``metric_matrix``
    for bit-identical unconstrained TSP behavior. When any cell has ``feasibility_rate < 100%``,
    computes the seed-averaged Deb (2000) rank ``R_bar_{p,j}`` across all ``R_p`` paired seeds
    (falling back to summary-level ranking when per-seed arrays are absent).
    """
    target_algs = list(self.algorithms if algorithms is None else algorithms)
    if metric_key not in ("mean_cost", "mean_gap") or not self.has_infeasibility(
      algorithms=target_algs, problems=problems
    ):
      return self.metric_matrix(metric_key, algorithms=target_algs, problems=problems)

    candidate_probs = self.complete_problems(algorithms=target_algs, problems=problems, metric_key=None)
    if not candidate_probs or not target_algs:
      return [], np.empty((0, len(target_algs)), dtype=np.float64)

    valid_probs: list[str] = []
    scored_rows: list[NDArray[np.float64]] = []
    for p in candidate_probs:
      entries = [self.results[p][a] for a in target_algs]
      row_ranks = compute_seed_averaged_deb_ranks(entries, metric_key)
      if row_ranks is None:
        continue
      valid_probs.append(p)
      scored_rows.append(row_ranks)

    if not valid_probs:
      return [], np.empty((0, len(target_algs)), dtype=np.float64)
    return valid_probs, np.vstack(scored_rows)

  def paired_quality_vectors(
    self,
    alg_a: str,
    alg_b: str,
    metric_key: str,
    problems: Sequence[str] | None = None,
  ) -> tuple[list[str], NDArray[np.float64], NDArray[np.float64]]:
    """Extract aligned Deb (2000) quality vectors ``(paired_problems, vec_a, vec_b)``."""
    if metric_key not in ("mean_cost", "mean_gap") or not self.has_infeasibility(
      algorithms=(alg_a, alg_b), problems=problems
    ):
      return self.paired_metric_vectors(alg_a, alg_b, metric_key, problems=problems)

    valid_probs, mat = self.quality_score_matrix(metric_key, algorithms=(alg_a, alg_b), problems=problems)
    if not valid_probs:
      empty = np.empty(0, dtype=np.float64)
      return [], empty, empty
    return valid_probs, mat[:, 0], mat[:, 1]

  def metric_matrix(
    self,
    metric_key: str,
    algorithms: Sequence[str] | None = None,
    problems: Sequence[str] | None = None,
  ) -> tuple[list[str], NDArray[np.float64]]:
    """Build complete-case ``(valid_problems, matrix[N, k])`` for ``metric_key``."""
    target_algs = list(self.algorithms if algorithms is None else algorithms)
    valid_probs = self.complete_problems(algorithms=target_algs, problems=problems, metric_key=metric_key)
    if not valid_probs or not target_algs:
      return valid_probs, np.empty((0, len(target_algs)), dtype=np.float64)

    rows = [[float(self.results[p][a][metric_key]) for a in target_algs] for p in valid_probs]
    return valid_probs, np.asarray(rows, dtype=np.float64)

  def quality_metric_key(
    self,
    algorithms: Sequence[str] | None = None,
    problems: Sequence[str] | None = None,
    *,
    require_complete: bool = True,
  ) -> Literal["mean_gap", "mean_cost"]:
    """Choose ``"mean_gap"`` when finite gaps cover the cohort, else fall back to ``"mean_cost"``."""
    target_algs = list(self.algorithms if algorithms is None else algorithms)
    target_probs = list(self.problems if problems is None else problems)
    if not target_algs or not target_probs:
      return "mean_cost"

    if require_complete:
      complete = self.complete_problems(algorithms=target_algs, problems=target_probs)
      has_all_gaps = bool(
        complete and all(self.metric(p, a, "mean_gap") is not None for p in complete for a in target_algs)
      )
      return "mean_gap" if has_all_gaps else "mean_cost"

    present_cells = [(p, a) for p in target_probs if p in self.results for a in target_algs if a in self.results[p]]
    has_all_gaps = bool(present_cells and all(self.metric(p, a, "mean_gap") is not None for p, a in present_cells))
    return "mean_gap" if has_all_gaps else "mean_cost"

  def paired_metric_vectors(
    self,
    alg_a: str,
    alg_b: str,
    metric_key: str,
    problems: Sequence[str] | None = None,
  ) -> tuple[list[str], NDArray[np.float64], NDArray[np.float64]]:
    """Extract aligned finite metric vectors ``(paired_problems, vec_a, vec_b)``."""
    target_probs = self.problems if problems is None else problems
    paired_probs: list[str] = []
    vals_a: list[float] = []
    vals_b: list[float] = []
    for p in target_probs:
      va = self.metric(p, alg_a, metric_key)
      vb = self.metric(p, alg_b, metric_key)
      if va is not None and vb is not None:
        paired_probs.append(p)
        vals_a.append(va)
        vals_b.append(vb)
    return paired_probs, np.asarray(vals_a, dtype=np.float64), np.asarray(vals_b, dtype=np.float64)

  def paired_geometric_speedup(
    self,
    candidate: str,
    baseline: str,
    problems: Sequence[str] | None = None,
  ) -> SpeedupSummary:
    """Compute paired geometric mean speedup ``baseline_time / candidate_time`` across shared instances."""
    _, base_times, cand_times = self.paired_metric_vectors(baseline, candidate, "mean_time", problems=problems)
    positive_mask = (base_times > 0.0) & (cand_times > 0.0)
    if not bool(np.any(positive_mask)):
      return SpeedupSummary(geomean=None, sample_size=0)
    ratios = base_times[positive_mask] / cand_times[positive_mask]
    return SpeedupSummary(
      geomean=geometric_mean_ratios(ratios.tolist()),
      sample_size=int(np.sum(positive_mask)),
    )

  def summarize_algorithm(
    self,
    algorithm: str,
    problems: Sequence[str] | None = None,
  ) -> AlgorithmAggregate | None:
    """Compute cross-problem mean and sample SD (``ddof=1``) for gap, cost, and time."""
    target_probs = self.problems if problems is None else problems
    gaps: list[float] = []
    gap_kinds: list[GapReferenceKind] = []
    for p in target_probs:
      gap = self.reported_gap(p, algorithm)
      if gap is not None:
        gaps.append(gap)
        gap_kinds.append(self.gap_reference(p).kind)
    costs = self.algorithm_metric_values(algorithm, "mean_cost", problems=problems)
    times = self.algorithm_metric_values(algorithm, "mean_time", problems=problems)
    feas_rates = self.algorithm_metric_values(algorithm, "feasibility_rate", problems=problems)
    vehicles = self.algorithm_metric_values(algorithm, "mean_vehicles", problems=problems)
    n_problems = max(len(gaps), len(costs), len(times))
    if n_problems == 0:
      return None

    mean_gap, std_gap = _mean_and_sample_std(gaps)
    mean_cost, std_cost = _mean_and_sample_std(costs)
    mean_time, std_time = _mean_and_sample_std(times)
    mean_feas, _ = _mean_and_sample_std(feas_rates)
    mean_veh, _ = _mean_and_sample_std(vehicles)
    return AlgorithmAggregate(
      algorithm=algorithm,
      n_problems=n_problems,
      mean_gap=mean_gap,
      std_gap=std_gap,
      mean_cost=mean_cost,
      std_cost=std_cost,
      mean_time=mean_time,
      std_time=std_time,
      mean_feasibility_rate=mean_feas,
      mean_vehicles=mean_veh,
      gap_reference=aggregate_reference(gap_kinds),
    )

  def repetition_counts(self) -> list[int]:
    """Extract positive repetition counts across every ``(problem, algorithm)`` cell."""
    counts: list[int] = []
    for prob_res in self.results.values():
      for rec in prob_res.values():
        reps: int | None = _positive_int(rec.get("repetitions")) or _positive_int(rec.get("successful_runs"))
        if reps is None:
          raw_times = rec.get("raw_times")
          if is_any_seq(raw_times) and len(raw_times) > 0:
            reps = len(raw_times)
        if reps is not None:
          counts.append(reps)
    return counts


__all__: list[str] = [
  "AlgorithmAggregate",
  "BenchmarkCohort",
  "CohortIntegrityError",
  "SpeedupSummary",
  "derive_problem_configs",
  "extract_entry_size",
  "resolve_algorithm_names",
  "validate_cohort",
]
