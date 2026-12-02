"""Cohort integrity at report time (`DP18-4`, `BUG-120`, `BUG-121`, `BUG-122`, Task 18.7).

Wilcoxon/Holm and Friedman/Nemenyi pair run `i` of every algorithm, which is only sound when the
runs share seeds (common random numbers, `run_seed = seed_base + run_idx`) and the algorithms solve
the same instance. `BenchmarkCohort.from_results` therefore compares, per problem name, the
`problem_type`, dimension and optimum (always an error), and the run count and `raw_seeds`
(an error unless the caller opts in with `allow_unpaired=True`, which records the exception).
"""

from __future__ import annotations

from typing import Any

import pytest

from benchmarking.analysis.cohort import BenchmarkCohort, CohortIntegrityError


def _entry(
  problem: str,
  algorithm: str,
  *,
  seeds: list[int],
  problem_type: str = "TSP",
  size: int = 51,
  optimal: float | None = 426.0,
) -> dict[str, Any]:
  """Checkpoint payload shaped like the runner's, with `len(seeds)` runs."""
  n = len(seeds)
  costs = [430.0 + k for k in range(n)]
  return {
    "problem_name": problem,
    "problem_size": size,
    "problem_type": problem_type,
    "optimal_cost": optimal,
    "algorithm": algorithm,
    "repetitions": n,
    "successful_runs": n,
    "mean_time": 1.0,
    "mean_cost": sum(costs) / n,
    "mean_gap": None,
    "raw_times": [1.0] * n,
    "raw_costs": costs,
    "raw_seeds": seeds,
  }


def _cohort(
  entries: dict[str, dict[str, Any]],
  *,
  problem: str = "eil51",
  allow_unpaired: bool = False,
) -> BenchmarkCohort:
  sources = {(problem, alg): f"{problem}_{alg}.json" for alg in entries}
  return BenchmarkCohort.from_results({problem: entries}, sources=sources, allow_unpaired=allow_unpaired)


def test_paired_cohort_passes_without_notes() -> None:
  """WHAT: same type, size, optimum, run count and seeds. EXPECTED: built, no exception recorded."""
  seeds = [42, 43, 44]
  cohort = _cohort({"A": _entry("eil51", "A", seeds=seeds), "B": _entry("eil51", "B", seeds=seeds)})
  assert cohort.unpaired_notes == ()


def test_divergent_seeds_raise_and_name_the_checkpoints() -> None:
  """WHAT: same run count, different seeds (`BUG-121`). EXPECTED: error naming both checkpoint files."""
  entries = {"A": _entry("eil51", "A", seeds=[42, 43, 44]), "B": _entry("eil51", "B", seeds=[1000, 1001, 1002])}
  with pytest.raises(CohortIntegrityError, match=r"raw_seeds") as excinfo:
    _cohort(entries)
  assert "eil51_A.json" in str(excinfo.value)
  assert "eil51_B.json" in str(excinfo.value)


def test_divergent_run_counts_raise_and_name_the_checkpoints() -> None:
  """WHAT: 3 runs vs 2 runs (`BUG-120`). EXPECTED: error naming both checkpoint files and their counts."""
  entries = {"A": _entry("eil51", "A", seeds=[42, 43, 44]), "B": _entry("eil51", "B", seeds=[42, 43])}
  with pytest.raises(CohortIntegrityError, match=r"run count") as excinfo:
    _cohort(entries)
  message = str(excinfo.value)
  assert "eil51_A.json" in message
  assert "eil51_B.json" in message


def test_allow_unpaired_exempts_seeds_and_counts_and_records_them() -> None:
  """WHAT: the exception flag on divergent seeds and counts. EXPECTED: built; notes name the divergent files."""
  entries = {"A": _entry("eil51", "A", seeds=[42, 43, 44]), "B": _entry("eil51", "B", seeds=[1000, 1001])}
  cohort = _cohort(entries, allow_unpaired=True)
  text = "\n".join(cohort.unpaired_notes)
  assert "eil51_A.json" in text
  assert "eil51_B.json" in text
  assert "run count" in text
  assert "raw_seeds" in text


@pytest.mark.parametrize("allow_unpaired", [False, True])
@pytest.mark.parametrize(
  ("field", "other"),
  [
    ("problem_type", {"problem_type": "CVRP"}),
    ("dimension", {"size": 52}),
    ("optimum", {"optimal": 430.0}),
  ],
)
def test_identity_divergence_is_always_an_error(field: str, other: dict[str, Any], allow_unpaired: bool) -> None:
  """WHAT: `problem_type`, dimension or optimum differ under one name (`BUG-122`).

  EXPECTED: error naming both files, even with the exception flag: it exempts only seeds and run counts.
  """
  seeds = [42, 43, 44]
  entries = {"A": _entry("eil51", "A", seeds=seeds), "B": _entry("eil51", "B", seeds=seeds, **other)}
  with pytest.raises(CohortIntegrityError, match=field) as excinfo:
    _cohort(entries, allow_unpaired=allow_unpaired)
  assert "eil51_A.json" in str(excinfo.value)
  assert "eil51_B.json" in str(excinfo.value)


def test_cohort_with_more_than_one_problem_type_is_rejected() -> None:
  """WHAT: two instances of different `problem_type` in one cohort.

  WHY: Friedman/Nemenyi rank methods over datasets of one task (Demsar, 2006).
  """
  seeds = [42, 43]
  results = {
    "eil51": {"A": _entry("eil51", "A", seeds=seeds), "B": _entry("eil51", "B", seeds=seeds)},
    "att48": {
      "A": _entry("att48", "A", seeds=seeds, problem_type="CVRP", size=48, optimal=None),
      "B": _entry("att48", "B", seeds=seeds, problem_type="CVRP", size=48, optimal=None),
    },
  }
  with pytest.raises(CohortIntegrityError, match="problem types"):
    BenchmarkCohort.from_results(results, allow_unpaired=True)
