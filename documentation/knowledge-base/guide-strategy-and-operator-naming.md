---
title: "Strategy, Operator, and CUDA Kernel Naming Taxonomy"
description: >
  Canonical naming and problem-classification guide for Python strategy classes,
  sub-strategies, modules, CUDA .cu kernels, and .cuh headers: representation infixes
  (Perm, Tour, Route), structural/constraint qualifiers for multi-variant operators,
  prohibition of concatenated problem acronyms, and capability-metadata enforcement.
created: 2026-11-27
status: final
author:
  - "Lucas Galdino"
  - "Antigravity"
type: guide
scope: global
modifications:
  - date_modified: 2026-11-27
    modifications:
      - description: >
          Created canonical representation-infix and constraint-property naming guide
          explaining how strategy classes, modules, and CUDA kernels map across single,
          multi-variant, and universal routing problems, cross-linked with
          python-typing-and-architecture.instructions.md.
  - date_modified: 2026-12-01
    modifications:
      - description: >
          Defined Closed and Open by topology, distinct from has_depot_endpoints; named the 3-opt
          Tour classes ...ThreeOptClosed; replaced open TSP with `TSP`/`ATSP` with `return_to_depot=False`
          (no separate open-TSP type; `DP18-7` revised, the OTSP type was abandoned); marked HCP as not accepted yet;
          Task 18.12 made the 3-opt Tour classes accept open paths and restored the unqualified names
          `LocalSearchCPUTourThreeOpt` / `LocalSearchGPUTourThreeOpt` (the `...Closed` names were interim).
  - date_modified: 2026-12-03
    modifications:
      - description: >
          HCP moved from "not accepted yet" to accepted through the symmetric `Tour` classes
          (Task 18.14, `DP18-10`: 0/1 reduction to TSP). Added the `Asymmetric` 3-opt pair
          (Task 18.13, `DP18-9`; open paths and depot-bounded topologies still rejected, Task
          18.29), the intra-route `Route` 3-opt classes and their `hybrid_threshold` parameter
          (Tasks 18.18 and 18.19, `DP18-15`), and the HCP cycle-rate reporting (`DP18-19`).
related_files:
  - "[README.md](./README.md)"
  - "[python-typing-and-architecture.instructions.md](../../.agents/rules/python-typing-and-architecture.instructions.md)"
  - "[analysis-strategy-hierarchy-and-context-contracts.md](./analysis-strategy-hierarchy-and-context-contracts.md)"
  - "[analysis-cvrp-gpu-split-and-deb-statistics.md](./analysis-cvrp-gpu-split-and-deb-statistics.md)"
  - "[algorithm_strategies.py](../../src/protocols/algorithm_strategies.py)"
  - "[vrp_strategies.py](../../src/protocols/vrp_strategies.py)"
  - "[vrp_constraints.py](../../src/data_models/vrp_constraints.py)"
  - "[__init__.py](../../src/algorithms/strategies/__init__.py)"
tags:
  - guide/architecture
  - guide/documentation
  - guide/cuda
  - guide/testing
  - algorithm/genetic-algorithm
  - algorithm/local-search
  - algorithm/two-opt
  - algorithm/tsp
  - algorithm/cvrp
  - analysis/architecture
  - review/quality
  - notes/cuda
---

# Strategy, Operator, and CUDA Kernel Naming Taxonomy

This guide defines the canonical classification and naming architecture for evolutionary strategies, composable sub-strategies, Python modules, CUDA `.cu` kernels, and `.cuh` device headers across the routing library. For the concise enforcement checklist applied automatically during Python and CUDA reviews, see [python-typing-and-architecture.instructions.md §6. Strategy, Operator, and CUDA Kernel Naming](../../.agents/rules/python-typing-and-architecture.instructions.md#6-strategy-operator-and-cuda-kernel-naming).

---

## 1. Why Problem-Acronym Naming Breaks on Multi-Variant Solvers

Routing benchmarks classify instances under Operations Research problem labels (`TSP`, `ATSP`, `HCP` (not accepted yet), `SOP`, `CVRP`, `OVRP`, `DCVRP`, `VRPTW`). However, evolutionary and local-search operators do **not** bind 1-to-1 to those problem labels:

1. **Combinatorial Subset Explosion ($2^M$ Problem Subsets):**
   With $M = 8$ problem types, there are $2^8 - 1 = 255$ non-empty subsets of compatible problems. Standard $\mathcal{O}(1)$ `2-opt` edge-reversal (Croes, 1958) is valid on symmetric `TSP` (and on `HCP`, accepted since Task 18.14 through the 0/1 reduction to TSP, `DP18-10`; see [plan-three-opt-and-cohort-integrity.plan.md §Lote 3b](../../documents_tcc/plan/plan-three-opt-and-cohort-integrity.plan.md#lote-3b--suporte-a-hcp-task-1814)), but invalid as an $\mathcal{O}(1)$ move on `ATSP` because reversing segment $(\pi_i, \dots, \pi_j)$ flips directed arc weights $d(u, v) \ne d(v, u)$. Similarly, a closed-depot savings or local-search kernel may apply to `CVRP` and `DCVRP` while excluding `OVRP`. Concatenating problem acronyms (`LocalSearchGPUTwoOptTSPHCP` or `...CVRPDCVRP`) produces brittle names that break whenever a new compatible variant (such as `MDVRP`) is added.
2. **Cross-Family Chromosome Reuse (Giant-Tour VRP):**
   Under the Giant-Tour + Split paradigm (Prins, 2004; Vidal et al., 2012), a `CVRP`, `OVRP`, or `DCVRP` chromosome is stored as a depot-free customer permutation of shape `(N, n - 1)`. Standard permutation operators—Order Crossover (`OX`) and Inversion Mutation—solve both `TSP` and Giant-Tour `VRP` without modification. Tagging `OX` with a `TSP` suffix (`CrossoverGPUOrderTSP`) would falsely imply incompatibility with VRP pipelines.

> [!IMPORTANT]
> **Foundational Principle:** Algorithms transform **chromosome representations** under **algebraic edge/constraint invariants**, not marketing problem acronyms. Identifiers must therefore encode *representation* and *structural/constraint scope*, while exact multi-problem compatibility sets live in runtime validation and class capability metadata.

---

## 2. Three-Axis Classification of Routing Operators

Every operator registered in [`__init__.py::STRATEGY_REGISTRY`](../../src/algorithms/strategies/__init__.py) or [`__init__.py::SUB_STRATEGY_REGISTRY`](../../src/algorithms/strategies/__init__.py) sits at the intersection of three orthogonal axes:

```mermaid
flowchart TD
    Slot["1. Role / Protocol Slot<br/>(Initialization, Selection, Crossover, Mutation, LocalSearch, Evaluation, BinPacking)"]
    Backend["2. Execution Backend<br/>(CPU vs GPU)"]
    Repr["3. Chromosome Representation Infix"]
    Omit["(Omitted — Polymorphic)<br/>Accepts any representation<br/>e.g. EvaluationGPUCost"]
    Perm["Perm — Node Permutation (N, k)<br/>Distinct node sequence without delimiters<br/>e.g. CrossoverGPUPermOrder"]
    Tour["Tour — Single Hamiltonian Cycle/Path (N, n)<br/>Single-vehicle tour edge geometry<br/>e.g. LocalSearchGPUTourTwoOpt"]
    Route["Route — Multi-Vehicle Partition (N, n + K_max)<br/>0-delimited fleet routes<br/>e.g. LocalSearchGPURouteTwoOptStar"]
    Qual["4. Optional Structural / Constraint Qualifier<br/>(Closed, Open, Asymmetric, TimeWarp, or 1-Variant Suffix)"]

    Slot --> Backend --> Repr
    Repr --> Omit
    Repr --> Perm
    Repr --> Tour
    Repr --> Route
    Perm --> Qual
    Tour --> Qual
    Route --> Qual
```

### Axis 1: Role-Based Strategy Package & Slot Prefix

Directories under `src/algorithms/strategies/` are strictly **algorithmic operator roles**—never problem nouns (`cvrp/`) and never vague buckets (`repair/`):

- Core slots ([`algorithm_strategies.py`](../../src/protocols/algorithm_strategies.py)): `initialization/`, `selection/`, `crossover/`, `mutation/`, `local_search/`, `evaluation/`.
- Composable VRP sub-strategy slots ([`vrp_strategies.py`](../../src/protocols/vrp_strategies.py)): `decoding/`, `penalties/`, `bin_packing/`.

### Axis 2: Explicit Backend Token (`CPU` | `GPU`)

Compute-bound and device-resident strategies expose explicit `CPU` and `GPU` class pairs (`EvaluationCPUCost` / `EvaluationGPUCost`, `BinPackingCPUFFD` / `BinPackingGPUFFD`, `LocalSearchCPURouteTwoOptStar` / `LocalSearchGPURouteTwoOptStar`) so JSON configurations state device placement unambiguously without hidden host fallbacks.

### Axis 3: Representation Infix (`ø` | `Perm` | `Tour` | `Route`)

| Infix | Tensor / Graph Structure | Compatible Problem Families | Canonical Example |
| :--- | :--- | :--- | :--- |
| **`ø` (Omitted)** | Polymorphic across representations (`(N, n)`, `(N, n - 1)`, and `(N, n + K_{\max})`) or representation-independent fitness arrays `(N,)` | All accepted types (`TSP`, `ATSP`, `CVRP`, `OVRP`, `DCVRP`) | `EvaluationGPUCost`, `SelectionGPUTournament` |
| **`Perm`** | Customer/node permutation `(N, k)` with no `0` depot delimiters | `TSP`, `ATSP`, **and** VRP Giant-Tours (`CVRP`, `OVRP`, `DCVRP`, `VRPTW`); `HCP` is not a `Perm` problem (it runs through the `Tour` classes) | `CrossoverGPUPermOrder`, `CrossoverGPUPermPartiallyMapped`, `MutationGPUPermInversion`, `MutationGPUPermSwap` |
| **`Tour`** | Single-vehicle Hamiltonian tour `(N, n)` (closed cycle or open path) whose moves depend on tour edge adjacency | Single-tour routing (`TSP`, or `ATSP` when qualified; open paths are `TSP`/`ATSP` with `return_to_depot=False`; `HCP` through the 0/1 reduction, `DP18-10`) | `LocalSearchGPUTourTwoOpt`, `InitializationGPUTourNearestNeighbor` |
| **`Route`** | Explicit `0`-delimited multi-vehicle partition `[0, r_1..., 0, r_2..., 0]` of shape `(N, n + K_{\max})` | Multi-route VRP (`CVRP`, `OVRP`, `DCVRP`, Bounded-Fleet $K_{\max}$, `VRPTW`) | `CrossoverGPURouteRBX`, `MutationGPURouteRelocate`, `MutationGPURouteSwap`, `LocalSearchGPURouteTwoOptStar`, `LocalSearchCPURouteThreeOpt`, `LocalSearchGPURouteThreeOpt` |

> [!NOTE]
> `LocalSearchGPURouteThreeOpt` takes `hybrid_threshold`. `None` (the default) refines every route with one warp; an integer hands the routes above it to the whole block. The value has no default constant because the crossover depends on the GPU (`DP18-15`; [knowledge-route-three-opt-gpu-variants.md §4](../../benchmark_scripts/experiments-and-examples/experiment-comparing-route-3opt-kernels/docs/knowledge-route-three-opt-gpu-variants.md#4-measured-results)).

> [!NOTE]
> `HCP` is accepted since Task 18.14 (`DP18-10`): `Problem(problem_type="HCP")` loads the graph as an explicit 0/1 TSP matrix (an edge of the graph costs 0, a missing edge costs 1), and the symmetric `Tour` classes run on it unchanged. An optimum of 0 means a Hamiltonian cycle was found (Karp, 1972). The gap is undefined for `HCP`; the report shows the cycle rate instead (`DP18-19`). See [plan-three-opt-and-cohort-integrity.plan.md §Lote 3b](../../documents_tcc/plan/plan-three-opt-and-cohort-integrity.plan.md#lote-3b--suporte-a-hcp-task-1814).

---

## 3. Handling 2+ Problem Variants vs. Single-Variant Restrictions

### The Canonical Grammar

$$
\underbrace{\texttt{<Slot>}}_{\text{Role}}\;\underbrace{\texttt{<CPU|GPU>}}_{\text{Backend}}\;\underbrace{\texttt{[Perm|Tour|Route]}}_{\text{Representation}}\;\underbrace{\texttt{<Algorithm>}}_{\text{OR Name}}\;\underbrace{\texttt{[<Qualifier>]}}_{\text{Optional Scope}}
$$

When an operator applies only to a **subset** of problems within its representation (`Perm`, `Tour`, or `Route`), choose `<Qualifier>` using the three-step ladder below:

1. **Default — No `<Qualifier>` (Full Representation Scope):**
   Omit `<Qualifier>` whenever the implementation handles all standard constraints of its representation—for example, `LocalSearchGPURouteTwoOptStar` handles capacity $Q$, route distance $L_{\max}$, fleet cap $K_{\max}$, and `return_to_depot` (`CVRP`, `OVRP`, `DCVRP`, $K_{\max}$ — the entire **VRP Tier 1** algebra of Vidal et al., 2014).
2. **2+ Variants Sharing a Mathematical Property — Structural / Constraint Qualifier:**
   When an operator works on **two or more** variants (e.g., `CVRP` + `DCVRP`, or `VRPTW` + `SDVRP`) because they share an algebraic invariant, name **that shared property**—**never** concatenate problem acronyms (`CVRPDCVRP`, `TSPHCP`):
   - `Closed` / `Open` — defined by **topology**: `Closed` means the route returns to its start (`TSP` and `ATSP` by default, `CVRP`, `DCVRP`); `Open` means it does not (`TSP` or `ATSP` with `return_to_depot=False`, and `OVRP`). There is no separate open-TSP type: a single-vehicle open path stays `TSP`/`ATSP` with `return_to_depot=False` (`DP18-7`, revised 2026-12-01), because the flag combines with symmetric and asymmetric instances, and the runner leaves the gap undefined when `return_to_depot` comes in the config (`DP17-10`). This is distinct from the representation property `has_depot_endpoints` (on `ProblemContext`, true when a route is depot-bounded `[0, ..., 0]`): a TSP cycle is `Closed` with `has_depot_endpoints=False`, and a CVRP route `[0, ..., 0]` is `Closed` with `has_depot_endpoints=True`. Since Task 18.12 the 3-opt `Tour` classes accept open paths and use the unqualified names `LocalSearchCPUTourThreeOpt` / `LocalSearchGPUTourThreeOpt` (they were `...Closed` between Tasks 18.10 and 18.12).
   - `Asymmetric` — evaluates directed arc reversals $d(u, v) \ne d(v, u)$ (`ATSP` + asymmetric VRP), distinguishing `LocalSearchGPUTourTwoOptAsymmetric` from symmetric `LocalSearchGPUTourTwoOpt`. The 3-opt pair is `LocalSearchCPUTourThreeOptAsymmetric` / `LocalSearchGPUTourThreeOptAsymmetric` (Task 18.13, `DP18-9`); the symmetric classes raise `ValueError` on ATSP, and the Asymmetric classes still reject open paths and depot-bounded topologies until Task 18.29.
   - `TimeWarp` — propagates Vidal et al. (2013, 2014) forward/backward time-window monoids (`VRPTW`, `OVRPTW`, `DCVRPTW`), e.g. `LocalSearchGPURouteTwoOptStarTimeWarp`.
3. **Strictly 1 Problem Variant — Single-Variant Suffix:**
   Append a problem-type acronym (`TSP`, `ATSP`, `SOP`, `CVRP`, `OVRP`, `VRPTW`) **only** when the heuristic's domain equation is intrinsically locked to a single OR problem definition (e.g., `LocalSearchGPUTourTwoOptPrecedenceSOP` or `InitializationGPURouteSavingsOVRP`).

### Reference Matrix Across Problem Scopes

| Compatibility Scope | Correct Identifier | Anti-Pattern (Banned) | Why |
| :--- | :--- | :--- | :--- |
| Universal (`TSP`, `ATSP`, `CVRP`, `OVRP`, `DCVRP`) | `EvaluationGPUCost` | `EvaluationGPUCVRPCost` | One polymorphic evaluator dispatches Hamiltonian, Giant-Tour, and `0`-delimited batches. |
| All permutations (`TSP`, `ATSP`, VRP Giant-Tour; `HCP` is not accepted yet) | `CrossoverGPUPermOrder` | `CrossoverGPUOrderTSP` | `OX` operates on permutations, including VRP Giant-Tours. |
| Symmetric single-tour (`TSP`, not `ATSP`; `HCP` through the 0/1 reduction, `DP18-10`) | `LocalSearchGPUTourTwoOpt` | `LocalSearchGPUTwoOptTSPHCP` | Canonical `2-opt` (Croes, 1958) assumes symmetric edges; never concatenate `TSPHCP`. |
| Asymmetric single-tour (`ATSP` + `TSP`) | `LocalSearchGPUTourTwoOptAsymmetric` | `LocalSearchGPUTwoOptTSPAndATSP` | Names the directed-arc property rather than listing problem types. |
| All VRP Tier-1 (`CVRP`, `OVRP`, `DCVRP`, $K_{\max}$) | `LocalSearchGPURouteTwoOptStar` | `LocalSearchGPUInterRoute` / `...CVRPOVRPDCVRP` | Names `Route` + `2-opt*` (Potvin & Rousseau, 1995) without vague `InterRoute` or acronym lists. |
| Closed VRP only (`CVRP` + `DCVRP`, fails on `OVRP`) | `LocalSearchGPURouteTwoOptStarClosed` | `LocalSearchGPURouteTwoOptStarCVRPDCVRP` | Names the closed-tour topological invariant shared by `CVRP` and `DCVRP`. |
| VRP Tier-2 (`CVRP`, `OVRP`, `DCVRP`, `VRPTW`) | `LocalSearchGPURouteTwoOptStarTimeWarp` | `LocalSearchGPURouteTwoOptStarCVRPVRPTW` | Names the time-warp monoid (Vidal et al., 2014). |
| Strictly 1 variant (`SOP` precedence only) | `LocalSearchGPUTourOrOptSOP` | `LocalSearchGPUCustom` | Single-variant suffix is permitted when locked to one exact formulation. |

---

## 4. Machine Enforcement via Capability Metadata & Context Validation

Identifier names communicate **architectural intent to humans**; they are not a parser for runtime type checking. Whenever an operator supports a specific subset of problem types or constraint combinations (such as `{"CVRP", "DCVRP"}` or symmetric-only distance matrices):

1. **Declare capabilities explicitly on the class** (or validate against [`problem_context.py::ProblemContext`](../../src/protocols/problem_context.py) and [`vrp_constraints.py::VRPConstraints`](../../src/data_models/vrp_constraints.py) in `warmup()` / entry points), e.g.:
   ```python
   from typing import ClassVar

   class LocalSearchGPURouteTwoOptStarClosed(StrategyBase):
       """Closed-route 2-opt* variant requiring depot return arcs."""

       supported_representations: ClassVar[frozenset[str]] = frozenset({"route"})
       requires_return_to_depot: ClassVar[bool] = True
   ```
2. **Raise `ConfigurationError` / `ValueError` loudly** when paired with an incompatible [`problem_context.py::ProblemContext`](../../src/protocols/problem_context.py) (for instance, `not context.constraints.return_to_depot` on `OVRP`), rather than encoding `"CVRPDCVRP"` in the class name or silently producing invalid routes.

---

## 5. Module, CUDA `.cu` Kernel, and `.cuh` Header Naming & Placement

File names mirror the exact OR algorithm and single responsibility of their contents, using `snake_case` without inconsistent `cvrp_` prefixes on multi-variant VRP code:

1. **Python & `.cu` Entry Points:**
   - Pair operator files with matching kernel filenames: `rbx_crossover.py` $\leftrightarrow$ `kernels/rbx_crossover.cu` (Potvin & Bengio, 1996); `route_relocate_mutation.py` $\leftrightarrow$ `kernels/route_relocate_mutation.cu`; `two_opt_star_steepest.cu` and `two_opt_star_multi_move.cu`.
   - Never use non-descriptive mechanical names (`route_ops.cu`, `inter_route_batch.cu`, `inter_route_search.cuh`).
2. **`.cuh` Header Placement (two rules, `DP18-1`):** a header lives in `src/utils/kernels/` or `src/distances/kernels/` only when two or more role folders include it; otherwise it stays in the owning role's `kernels/`.
   - **`src/utils/kernels/`** — Domain-agnostic CUDA device primitives (`block_reductions.cuh` warp/block reductions, `splitmix64.cuh` PRNG helpers).
   - **`src/distances/kernels/`** — TSPLIB95 metric geometry shared by several roles (`pairwise_device.cuh`, included by six role folders).
   - **`src/algorithms/strategies/<role>/kernels/`** — Role-local `.cuh` headers split strictly by single responsibility (e.g., `two_opt_common.cuh`, `vrp_route_prefix_buffers.cuh`, `relocate_swap_two_opt_star_deltas.cuh`, `vrp_candidate_neighborhood_scan.cuh`, and `intra_route_two_opt.cuh`—never hiding intra-route `2-opt` inside an `inter_route_*` file).

---

## References

- **Croes, G. A. (1958).** A method for solving traveling-salesman problems. *Operations Research*, 6(6), 791–812. [doi:10.1287/opre.6.6.791](https://doi.org/10.1287/opre.6.6.791)
- **Potvin, J.-Y., & Bengio, S. (1996).** The vehicle routing problem with time windows part II: Genetic search. *INFORMS Journal on Computing*, 8(2), 165–172. [doi:10.1287/ijoc.8.2.165](https://doi.org/10.1287/ijoc.8.2.165)
- **Potvin, J.-Y., & Rousseau, J.-M. (1995).** An exchange heuristic for routing problems with time windows. *Journal of the Operational Research Society*, 46(12), 1433–1446. [doi:10.1057/jors.1995.204](https://doi.org/10.1057/jors.1995.204)
- **Prins, C. (2004).** A simple and effective evolutionary algorithm for the vehicle routing problem. *Computers & Operations Research*, 31(12), 1985–2002. [doi:10.1016/S0305-0548(03)00158-8](https://doi.org/10.1016/S0305-0548(03)00158-8)
- **Vidal, T., Crainic, T. G., Gendreau, M., Lahrichi, N., & Rei, W. (2012).** A hybrid genetic algorithm for multidepot and periodic vehicle routing problems. *Operations Research*, 60(3), 611–624. [doi:10.1287/opre.1120.1048](https://doi.org/10.1287/opre.1120.1048)
- **Vidal, T., Crainic, T. G., Gendreau, M., & Prins, C. (2013).** A hybrid genetic algorithm with adaptive diversity management for a large class of vehicle routing problems with time-windows. *Computers & Operations Research*, 40(1), 475–489. [doi:10.1016/j.cor.2012.07.018](https://doi.org/10.1016/j.cor.2012.07.018)
- **Vidal, T., Crainic, T. G., Gendreau, M., & Prins, C. (2014).** A unified solution framework for multi-attribute vehicle routing problems. *European Journal of Operational Research*, 234(3), 658–673. [doi:10.1016/j.ejor.2013.09.045](https://doi.org/10.1016/j.ejor.2013.09.045)
