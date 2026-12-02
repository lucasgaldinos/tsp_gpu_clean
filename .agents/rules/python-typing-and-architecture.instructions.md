---
# Antigravity rule keys
trigger: glob
globs: "**/*.py, **/*.cu, **/*.cuh, !**/.agents/**, !**/.github/**, !**/archive/**"
description: "Use when writing, typing, refactoring, or reviewing Python 3.12+ and CUDA/CuPy code: import root, PEP 695/698 typing, representation-qualified strategy/operator/CUDA naming & header placement, NumPy/CuPy boundary protocols, GPU caching, TSPLIB95/CVRP invariants, and DuckDB safety." # shared with VS Code
# Claude Code rule keys: only `paths` is read, as a YAML list; negated globs are undocumented, so the archive, .agents and .github exclusions are dropped
paths:
  - "**/*.py"
  - "**/*.cu"
  - "**/*.cuh"
# VS Code instruction keys
name: "Python 3.12, Typing & GPU/Routing Architecture"
applyTo: "**/*.py, **/*.cu, **/*.cuh, !**/.agents/**, !**/.github/**, !**/archive/**"
---

# python 3.12+, Typing & GPU/Routing Architecture Standards

## 1. Architecture Precedes Typing

- Establish functional behavior, database schemas, and input/output contracts **before** pursuing strict static type gymnastics. Never invest passes typing broken or unverified pipelines.
- Never silently strip forward-compatibility stubs or planned enum/section branches without user confirmation via `ask-clarification-questions`.
- Comments and docstrings must explain **domain/business rules and algorithmic provenance** (WHY — e.g., TSPLIB95 rounding rules, Pascal CC 6.1 SM occupancy, Rocki & Suda 2012), never restate python/CUDA syntax.

## 2. Import Root & Configuration Authority

- `src/` is the import root (`pythonpath = ["src"]`, `mypy_path = ["src"]`), **not** an importable package.
  + **Banned:** `from src.*` and cross-package relative escaping (`from ..data_models import ...`).
  + **Allowed:** Absolute package imports (`from protocols.backend import require_gpu`) and intra-package relative imports (`from .backend import ...`).
- [pyproject.toml](../../pyproject.toml) is the single configuration source of truth for `mypy`, `ruff`, and `pytest`. Never reintroduce `mypy.ini`, `ruff.toml`, or `setup.cfg`.
- Run linters and type checkers via `rtk .venv/bin/python -m ruff check <files>` and `rtk .venv/bin/python -m mypy <files>` (never bare system `pytest`/`mypy`).

## 3. Modern python 3.12+ Static Typing

Every public and private function carries explicit parameter and return annotations (`-> None` included):

- **PEP 585 & PEP 604:** Use built-in generics (`list[T]`, `dict[K, V]`, `tuple[T, ...]`, `set[T]`) and `X | Y | None` unions. Imports of `List`, `Dict`, `Tuple`, `Set`, `Optional`, and `Union` from `typing` are banned.
- **PEP 695 (`requires-python >= 3.12`):** Use `type Alias = ...` and `class Box[T]:` / `def fn[T](x: T) -> T:` instead of legacy `TypeVar` and `TypeAlias`. Ensure `pyproject.toml` declares `requires-python = ">=3.12"` whenever PEP 695 syntax is used.
- **PEP 698:** Decorate every implementation of a `Protocol` or `ABC` method with `@override` (`from typing import override`).
- **`object` Narrowing via `TypeGuard`:** At untrusted JSON/dict boundaries, `isinstance(x, dict)` on `object` or `Any` narrows to `dict[Unknown, Unknown]` under Pyright strict mode, and `cast("dict[str, Any]", x)` triggers `reportRedundantCast`. Write a dedicated `TypeGuard` helper (`def _is_str_dict(val: object) -> TypeGuard[dict[str, Any]]: return isinstance(val, dict)`) instead.
- **Non-Data Descriptors on Class Bodies:** Pyright synthesizes typed attribute writes only for data descriptors (defining `__set__`). When a class body uses non-data descriptors (`__get__` only) populated into `instance.__dict__` at parse time, type the class attribute with `cast("TargetType", SomeField(...))` (and use `cast("Callable[[str], T]", lambda x: x)` for polymorphic identity defaults).
- **No Unjustified Suppressions:** `# type: ignore[code]` and `# noqa: CODE` require a specific error code and concrete inline reason; never use bare suppressions as a shortcut.

## 4. Dual-Backend (NumPy / CuPy) & GPU Capability Contracts

- **Production GPU Capability:** Hardware availability lives in `src/protocols/backend.py` (`gpu_available()`, `require_gpu()`, raising `GPUUnavailableError`), **never** in `tests/` or dynamic `sys.modules` shims.
- **Boundary Typing (`CupyArray`):** Do **not** install `cupy-stubs` (its incomplete PEP 561 `__init__.pyi` breaks `zeros`, `sum`, `min`, `max`, `int32`, `newaxis`). Keep `cupy.*` under `[[tool.mypy.overrides]]`, parameterize `BackendModule[ArrayT]`, keep `ProblemContext` non-generic (making `ProblemContext[ArrayT]` generic causes wide call-site error cascades), and type explicit GPU array boundaries with `type CupyArray = Any` (never import private `cupy._core.core.ndarray`).
- **Centralized `ProblemContext` GPU Caching (`DP10-17`, `BUG-14`):** Explicitly-named `ProblemContext.get_gpu_*()` accessors call `cp = require_gpu()` and `cp.asarray(...)` directly — never guard them with `if self.xp == np: raise ValueError(...)`, which breaks hybrid CPU+GPU pipelines. Strategies must consume shared GPU distance/coordinate/candidate operands from `ProblemContext` rather than caching `_cached_distances_gpu` locally per strategy instance.
- **Stream Synchronization Discipline (`BUG-15`):** Avoid redundant per-call `cp.cuda.Stream.null.synchronize()` inside hot loops when `input_on_gpu=True`; synchronize only at host readback (`.get()` / `cp.asnumpy()`) or timing boundaries.

## 5. Routing Domain, DuckDB, & Decoupled Benchmark Invariants

- **TSPLIB95 Specification Authority:**
  + TSPLIB node and depot IDs in problem/tour files are **1-based**; `.sol` files use customer ordinals — verify tour/route indexing against coordinate cost recomputation.
  + `GEO` coordinate conversion truncates degrees toward zero via `int(coord_val)` (Reinelt 1991), **never** nearest-integer `_nint(coord_val)` (`burma14` `d(1,3) == 510`, not `560`).
  + Reject malformed sections loudly (`ParseError`); never swallow section errors into empty arrays or launder `ValidationError` into `ParseError`.
- **CVRP Sub-Route Indexing Bounds (`BUG-19`):** A CVRP vehicle sub-route (e.g., `[0, 5, 18, 0]`) has `route.max() >= len(route)`. Never allocate inverse-position lookup tables as `np.empty(len(route))` or silently disable `candidate_k` when `route.max() >= route.size`; allocate `np.full(max(len(route), int(route.max()) + 1), -1, dtype=np.int32)` and skip candidates with position `< 0`.
- **No Hardcoded Corpus Shapes or Run Counts (`C1`–`C3`, `BUG-17`, `BUG-18`):** Library, CLI, and config defaults must never hardcode `datasets_raw/**`, sibling folder layouts (`parent / "tour"`), `expected_reps = 30`, or hardcoded `construction_heuristic` strings; serialize full strategy hyperparameters into checkpoints.
- **DuckDB Safety & Decoupled Analysis:**
  + DuckDB lacks SQL `SAVEPOINT`; isolate batch ingestion via python pre-flight validation + per-item transactions + `ON CONFLICT` upserts.
  + Guard nullable `cursor.fetchone()` calls with a typed helper (`_one(row, error_msg)`), mirror SQL column names as constants in `schema.py`, and type insert payloads with `TypedDict`.
  + Benchmark analysis/reporting is a **pure consumer** of checkpoint/DB files and must never depend on runner execution size thresholds.

## 6. Strategy, Operator, and CUDA Kernel Naming

Full taxonomy, Mermaid decision tree, and multi-variant examples: [guide-strategy-and-operator-naming.md](../../documentation/knowledge-base/guide-strategy-and-operator-naming.md).

- **Role-Based Strategy Directories:** Subpackages under `src/algorithms/strategies/` MUST name **algorithmic roles** (`initialization/`, `selection/`, `crossover/`, `mutation/`, `local_search/`, `evaluation/`, `decoding/`, `penalties/`, `bin_packing/`) — never problem nouns (`cvrp/`) or vague catch-alls (`repair/`).
- **Representation-Infix Class Grammar (`<Slot><CPU|GPU>[Perm|Tour|Route]<Algorithm>[<Qualifier>]`):**
  + Expose explicit `CPU`/`GPU` pairs in `STRATEGY_REGISTRY` (`EvaluationCPUCost` / `EvaluationGPUCost`, `BinPackingCPUFFD` / `BinPackingGPUFFD`, `LocalSearchCPURouteTwoOptStar` / `LocalSearchGPURouteTwoOptStar`).
  + Omit the representation infix **only** when genuinely polymorphic across representations (`Evaluation[CPU|GPU]Cost`, `Selection[CPU|GPU]Tournament`); otherwise include `Perm` (`(N, k)` permutations across TSP/ATSP/VRP Giant-Tours: `CrossoverGPUPermOrder`, `MutationGPUPermInversion`), `Tour` (single Hamiltonian tour geometry: `LocalSearchGPUTourTwoOpt`), or `Route` (`0`-delimited multi-vehicle partitions: `CrossoverGPURouteRBX`, `MutationGPURouteRelocate`, `LocalSearchGPURouteTwoOptStar`).
- **Multi-Variant (`2+` Types) vs. Single-Variant `<Qualifier>` & Capability Metadata:**
  + **Banned:** Never concatenate multiple problem acronyms into any class, function, or file name (`...CVRPDCVRP`, `...TSPHCP`).
  + **2+ Variants:** When restricted to a subset of variants within `Perm`/`Tour`/`Route`, append the **shared structural or constraint-algebra property** (`Closed`, `Open`, `Asymmetric`, `TimeWarp`), e.g. `LocalSearchGPURouteTwoOptStarClosed` (`CVRP` + `DCVRP`) or `LocalSearchGPUTourTwoOptAsymmetric` (`ATSP` + `TSP`); omit `<Qualifier>` when the implementation covers the full representation scope.
  + **Closed / Open Are Topological:** `Closed` means the route returns to its start (`TSP` and `ATSP` by default, `CVRP`, `DCVRP`); `Open` means it does not (`TSP` or `ATSP` with `return_to_depot=False`, and `OVRP`). Do not confuse them with the representation property `ProblemContext.has_depot_endpoints` (true only for depot-bounded `[0, ..., 0]` layouts): a TSP cycle is `Closed` with `has_depot_endpoints=False`. Since Task 18.12 the 3-opt `Tour` classes accept open paths and use the unqualified names `LocalSearchCPUTourThreeOpt` / `LocalSearchGPUTourThreeOpt` (they were `...Closed` between Tasks 18.10 and 18.12).
  + **Strictly 1 Variant:** Append a single problem acronym (`SOP`, `OVRP`, `CVRP`, `VRPTW`) **only** when the domain formula is mathematically locked to one exact formulation (`LocalSearchGPUTourOrOptSOP`).
  + **Exact Compatibility Enforcement:** Enforce exact multi-problem or constraint subsets via class capability metadata (`ClassVar` sets/flags) and runtime `ProblemContext` / `VRPConstraints` validation raising `ConfigurationError` or `ValueError` — never via acronym concatenation in identifiers.
- **Algorithm-Descriptive File Names & Two-Rule `.cuh` Header Placement:**
  + Name `.py`, `.cu`, and `.cuh` files after the **specific OR algorithm or neighborhood** (`rbx_crossover.{py,cu}`, `route_relocate_mutation.{py,cu}`, `two_opt_star_steepest.cu`, `two_opt_star_multi_move.cu`) — never vague mechanical names (`route_ops.cu`, `inter_route_batch.cu`, `inter_route_search.cuh`) and never inconsistent `cvrp_` prefixes on multi-variant VRP code.
  + **Placement rule:** a `.cuh` lives in `src/distances/kernels/` or `src/utils/kernels/` **only when it is included by two or more role folders** (`DP18-1`); otherwise it lives in the `kernels/` folder of the single role that includes it. The compiler already receives `-I<kernel_dir>` ([gpu_helpers.py::_kernel_compile_options](../../src/utils/gpu_helpers.py)), so a header next to its kernels needs no path configuration.
  + Domain-agnostic CUDA primitives shared across roles (`block_reductions.cuh`) go in `src/utils/kernels/`; distance geometry shared across roles (`pairwise_device.cuh`, included by six role folders) goes in `src/distances/kernels/`.
  + Single-role headers stay in `<role>/kernels/` even when they hold distance or edge-delta arithmetic: `two_opt_common.cuh`, `vrp_route_prefix_buffers.cuh`, `relocate_swap_two_opt_star_deltas.cuh`, `vrp_candidate_neighborhood_scan.cuh`, `intra_route_two_opt.cuh` (all in `local_search/kernels/`). A header that gains a second consuming role is promoted to `utils/` or `distances/` in the same change.
