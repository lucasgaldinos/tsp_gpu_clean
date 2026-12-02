"""Reference a reported gap is measured against: the known optimum or the cohort's best cost.

A percentage gap needs a denominator. When the instance has a known optimum or best-known solution
(BKS), the gap is the optimality gap. When it has none (every derived OVRP/DCVRP, custom ``.tsp``
files), the report falls back to the best cost any algorithm of the cohort reached on that problem,
the relative percentage deviation (RPD) from the best found:

.. math::

   \\mathrm{RPD}_{a,p} = 100 \\cdot \\frac{\\bar c_{a,p} - c^{*}_{p}}{c^{*}_{p}},
   \\qquad c^{*}_{p} = \\min_{a'} \\min_{r \\in \\text{feasible}} c_{a',p,r}

``c*`` follows the feasible-first order of Deb (2000) already used by the quality ranking: only runs
flagged feasible count, and a problem on which no run is feasible has no reference. The reference kind
is always explicit so an RPD is never read as an optimality gap. `HCP` keeps its cycle rate and an
undefined gap (`DP18-10`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from benchmarking.analysis.hcp import is_hcp_problem
from benchmarking.analysis.stats_utils import finite_metric
from benchmarking.typing_utils import is_any_list

if TYPE_CHECKING:
  from collections.abc import Mapping

GapReferenceKind = Literal["optimal", "cohort_best", "none"]
"""``optimal``: known optimum/BKS; ``cohort_best``: best cost of the cohort (RPD); ``none``: undefined gap."""

AggregateGapReference = Literal["optimal", "cohort_best", "mixed"]
"""Kind of a gap averaged over several problems: ``mixed`` when both kinds contribute."""


@dataclass(frozen=True)
class GapReference:
  """Reference kind and cost of one problem's reported gap."""

  kind: GapReferenceKind
  cost: float | None = None
  """Reference cost for ``cohort_best``; ``None`` for ``optimal`` (stored on the problem) and ``none``."""


def _feasible_costs(entry: Mapping[str, Any]) -> list[float]:
  """Finite costs of the feasible runs of one cell (all finite runs for an unconstrained cell)."""
  raw_feas = entry.get("raw_is_feasible")
  raw_costs = entry.get("raw_costs")
  if is_any_list(raw_feas) and raw_feas:
    unpenalized = entry.get("raw_unpenalized_costs")
    source = unpenalized if is_any_list(unpenalized) and len(unpenalized) == len(raw_feas) else raw_costs
    if not is_any_list(source):
      return []
    values = [finite_metric(c) for c, ok in zip(source, raw_feas, strict=False) if bool(ok)]
    return [v for v in values if v is not None]
  if is_any_list(raw_costs):
    arr = np.asarray(raw_costs, dtype=np.float64)
    return [float(v) for v in arr[np.isfinite(arr)]]
  feasible_runs = entry.get("feasible_runs")
  if isinstance(feasible_runs, int) and feasible_runs == 0:
    return []
  best = finite_metric(entry.get("best_cost"))
  return [best] if best is not None else []


def cohort_best_cost(problem_results: Mapping[str, Mapping[str, Any]]) -> float | None:
  """Smallest feasible cost reached by any algorithm of one problem, or ``None`` when there is none."""
  best: float | None = None
  for entry in problem_results.values():
    costs = _feasible_costs(entry)
    if costs and (best is None or min(costs) < best):
      best = min(costs)
  return best


def resolve_gap_reference(
  problem_results: Mapping[str, Mapping[str, Any]],
  optimal: float | None,
) -> GapReference:
  """Choose the gap reference of one problem from its optimum and its algorithms' checkpoints.

  Args:
      problem_results: ``algorithm -> checkpoint payload`` of one problem (one problem type).
      optimal: Known optimum/BKS (``> 0``), or ``None`` when the instance has none.

  Returns:
      ``none`` for `HCP`; ``optimal`` when an optimum is known or any checkpoint stores a gap;
      otherwise ``cohort_best`` with the best feasible cost (``cost=None`` if no run is feasible).
  """
  if is_hcp_problem(problem_results):
    return GapReference("none")
  if optimal is not None and optimal > 0:
    return GapReference("optimal")
  if any(finite_metric(entry.get("mean_gap")) is not None for entry in problem_results.values()):
    return GapReference("optimal")
  return GapReference("cohort_best", cohort_best_cost(problem_results))


def reference_gap_percent(cost: float | None, reference: float | None) -> float | None:
  """Percentage deviation ``100 (cost - reference) / reference``, or ``None`` when either is unusable."""
  if cost is None or reference is None or reference <= 0.0:
    return None
  return float((cost - reference) / reference * 100.0)


def aggregate_reference(kinds: list[GapReferenceKind]) -> AggregateGapReference | None:
  """Kind of a gap averaged over problems with the given kinds (``none`` kinds do not contribute)."""
  has_optimal = "optimal" in kinds
  has_cohort = "cohort_best" in kinds
  if has_optimal and has_cohort:
    return "mixed"
  if has_cohort:
    return "cohort_best"
  if has_optimal:
    return "optimal"
  return None


def gap_label(base: str, kinds: set[str]) -> str:
  """Relabel a ``Gap`` column header for the reference kinds shown in it.

  Only optimum gaps keeps ``base`` unchanged; cohort-best only reads ``RPD``; both read ``Gap / RPD``.
  """
  has_rpd = "cohort_best" in kinds or "mixed" in kinds
  if not has_rpd:
    return base
  has_optimal = "optimal" in kinds or "mixed" in kinds
  return base.replace("Gap", "Gap / RPD" if has_optimal else "RPD", 1)


RPD_NOTE = (
  "RPD is the relative percentage deviation from the best cost found by any algorithm of the cohort on "
  "that problem (no known optimum); it is not an optimality gap."
)
"""Footnote explaining an RPD cell, shared by the Markdown and LaTeX tables."""

__all__: list[str] = [
  "RPD_NOTE",
  "AggregateGapReference",
  "GapReference",
  "GapReferenceKind",
  "aggregate_reference",
  "cohort_best_cost",
  "gap_label",
  "reference_gap_percent",
  "resolve_gap_reference",
]
