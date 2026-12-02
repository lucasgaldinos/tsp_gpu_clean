"""Hamiltonian-cycle (`HCP`) reporting helpers (`DP18-10`, Task 18.14).

An `HCP` instance is solved as a symmetric TSP over a 0/1 cost matrix, so a tour costs the number of
non-graph edges it uses and a final cost of 0 is a Hamiltonian cycle (Karp, 1972). The report
therefore shows the *cycle rate* instead of a gap. Everything is derived from the stored
``raw_costs`` and ``problem_type``; checkpoints and DuckDB gain no field.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from benchmarking.typing_utils import is_any_list
from data_models.problem import HCP_PROBLEM_TYPE

if TYPE_CHECKING:
  from collections.abc import Mapping


def is_hcp_entry(entry: Mapping[str, Any]) -> bool:
  """Return ``True`` when the checkpoint/result entry belongs to an `HCP` instance."""
  return entry.get("problem_type") == HCP_PROBLEM_TYPE


def is_hcp_problem(problem_results: Mapping[str, Mapping[str, Any]]) -> bool:
  """Return ``True`` when any algorithm entry of one problem declares `problem_type == "HCP"`."""
  return any(is_hcp_entry(entry) for entry in problem_results.values())


def entry_cycle_rate(entry: Mapping[str, Any]) -> float | None:
  """Fraction of finite runs whose final cost is 0 (a Hamiltonian cycle), or ``None`` when not applicable.

  ``None`` for non-`HCP` entries and for `HCP` entries without a finite cost sample.
  """
  if not is_hcp_entry(entry):
    return None
  raw = entry.get("raw_costs")
  if not is_any_list(raw):
    return None
  costs = np.asarray(raw, dtype=np.float64)
  finite = costs[np.isfinite(costs)]
  if finite.size == 0:
    return None
  return float(np.mean(finite == 0.0))


__all__: list[str] = ["entry_cycle_rate", "is_hcp_entry", "is_hcp_problem"]
