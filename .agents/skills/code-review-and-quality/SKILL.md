---
name: code-review-and-quality
description: Conducts multi-axis code review. Use before merging any change. Use when reviewing code written by yourself, another agent, or a human. Use when you need to assess code quality across multiple dimensions before it enters the main branch.
---

# Code Review and Quality

## Overview

Multi-dimensional code review with quality gates. Every change gets reviewed before merge — no exceptions. Review covers five axes: correctness, readability, architecture, security, and performance.

**The approval standard:** Approve a change when it definitely improves overall code health, even if it isn't perfect. Perfect code doesn't exist — the goal is continuous improvement. Don't block a change because it isn't exactly how you would have written it. If it improves the codebase and follows the project's conventions, approve it.

## When to Use

- Before merging any PR or change
- After completing a feature implementation
- When another agent or model produced code you need to evaluate
- When refactoring existing code
- After any bug fix (review both the fix and the regression test)

## The Five-Axis Review

Every review evaluates code across these dimensions:

### 1. Correctness

Does the code do what it claims to do?

- Does it match the spec or task requirements?
- Are edge cases handled (null, empty, boundary values)?
- Are error paths handled (not just the happy path)?
- Does it pass all tests? Are the tests actually testing the right things?
- Are there off-by-one errors, race conditions, or state inconsistencies?
- **Spec & mathematical parity:** Verify numeric formulas, rounding vs. truncation (`int(x)` vs. `_nint(x)`), and 1-based vs. 0-based indexing directly against upstream specifications (e.g., TSPLIB95, Fortran reference code) — never trust docstrings or status-quo characterization snapshots alone.
- **Sub-route vs. full-permutation bounds:** In routing operators (TSP/CVRP), verify lookup buffers (such as `inverse_positions`) size against max node ID (`max(len(route), int(route.max()) + 1)`), never `len(route)`, and check static CUDA array caps (`applied_start[16]`) against dynamic block capacity.
- **No silent data evaporation:** Reject parsers, validators, or fallback guards (`if route.max() >= route.size: return None`) that silently drop malformed sections or disable features instead of raising or handling properly.
- **Named topology beats positional heuristics:** Route operators must derive open-vs-closed bounds from context metadata (the declared `context.has_depot_endpoints`, never the removed positional heuristic `_has_depot_endpoints(route)` that inferred topology from repeated depot endpoints), never from an unconditional `(1, n - 1)`. Freezing indices `0` and `n - 1` of an open TSP tour shrinks the search space from $n!$ to $(n-2)!$ while every test still passes.
- **Whole-module sibling sweep:** When a defect fix targets one strategy/operator class (e.g., GPU distance caching in `GPUCostEvaluation`), check all sibling classes in the module (`BatchGPUTwoOpt`, `BatchGPUMultiMoveTwoOpt`) so partial fixes never pass review.
- **Cross-backend invariance:** Changing sampling order, `dtype` width, or replacement semantics on one backend (`rng.choice(..., replace=False)` → `rng.integers` in the GPU class only) breaks bit-identical parity (`OX-A`, `SWAP-A`, `INV-A`) and silently handicaps the CPU baseline. Require one shared helper plus a parity test asserting `array_equal` for the same seed.
- **Run the DoD command verbatim:** Re-execute the exact normalized check (`grep -rn ... --exclude-dir={__pycache__,.mypy_cache,.pytest_cache,.ruff_cache}`) before writing `→ 0`. A quoted summary is not evidence, and a grep that skipped a sibling file is a false pass.

### 2. Readability & Simplicity

Can another engineer (or agent) understand this code without the author explaining it?

- Are names descriptive and consistent with project conventions? (No `temp`, `data`, `result` without context)
- Is the control flow straightforward (avoid nested ternaries, deep callbacks)?
- Is the code organized logically (related code grouped, clear module boundaries)?
- Are there any "clever" tricks that should be simplified?
- **Could this be done in fewer lines?** (1000 lines where 100 suffice is a failure)
- **Are abstractions earning their complexity?** (Don't generalize until the third use case)
- **Do comments explain domain/business WHY rather than syntax WHAT?** Flag comments that merely narrate python/C++ mechanics instead of the domain invariant, spec clause, or hardware constraint.
- Are there dead code artifacts: no-op variables (`_unused`), single-developer backwards-compat aliases (`DataTransformer = ProblemNormalizer`), test-only production structures (`SECTION_GRAMMARS`), or `// removed` comments?
- **Is a new conditional bolted onto an unrelated flow?** That's a design smell, not a nit — push the logic into its own helper, state, or policy instead of tangling an existing path.
- **Do repeated conditionals on the same shape appear?** They signal a missing model or dispatcher. A "temporary" branch is usually permanent debt.

### 3. Architecture

Does the change fit the system's design?

- Does it follow existing patterns or introduce a new one? If new, is it justified?
- Does it maintain clean module boundaries?
- Is there code duplication that should be shared?
- Are dependencies flowing in the right direction (no circular dependencies)?
- Is the abstraction level appropriate (not over-engineered, not too coupled)?
- **Does this refactor reduce complexity or just relocate it?** Count the concepts a reader must hold to follow the change. If a "cleaner" version leaves that count unchanged, it isn't cleaner — prefer the restructuring that makes whole branches, modes, or layers disappear over one that re-centralizes the same logic. Prefer deleting an abstraction to polishing it.
- **Is feature-specific logic leaking into a shared or general-purpose module?** Keep logic in its owning layer, reuse the existing canonical helper instead of a near-duplicate, and don't normalize architectural drift.
- **Are type boundaries explicit?** Question gratuitous `any`/`unknown`/optional/casts and silent fallbacks that paper over an unclear invariant — making the boundary explicit often makes the surrounding control flow simpler.

### 4. Security

For detailed security guidance, see `security-and-hardening`. Does the change introduce vulnerabilities?

- Is user input validated and sanitized?
- Are secrets kept out of code, logs, and version control?
- Is authentication/authorization checked where needed?
- Are SQL queries parameterized (no string concatenation)?
- Are outputs encoded to prevent XSS?
- Are dependencies from trusted sources with no known vulnerabilities?
- Is data from external sources (APIs, logs, user content, config files) treated as untrusted?
- Are external data flows validated at system boundaries before use in logic or rendering?

### 5. Performance

For detailed profiling and optimization, see `performance-optimization`. Does the change introduce performance problems?

- Any N+1 query patterns?
- Any unbounded loops or unconstrained data fetching?
- Any synchronous operations that should be async?
- Any unnecessary re-renders in UI components?
- Any missing pagination on list endpoints?
- Any large objects created in hot paths?
- **Hidden synchronization in wrappers:** A `grep` for `synchronize()` inside a module proves nothing about the call path. Inspect every decorator (`@time_strategy`), context manager, base-class hook, and property on the hot method — `PhaseTimer.measure` calls `end_evt.synchronize()` on *every* call when `use_cuda_events=True`.
- **Device residency across generations:** Byte counters (`h2d_bytes`, `d2h_bytes`) must stay constant over a $G > 1$ loop. A `cp.asarray(x)` inside a per-generation helper re-uploads host data every generation and erases the claimed speedup.
- **Implicit host scalar syncs:** `int(arr.max())`, `bool(arr[0] == arr[-1])`, `.item()`, `np.asarray(gpu_arr)` each force a device→host stall. Audit helpers reachable from the GPU hot path, not only the file named in the task.
- **Getters with zero callers:** A new `ProblemContext` GPU getter (`get_gpu_candidate_list`) nobody calls is dead API — the strategy keeps uploading its own copy. Verify call sites *and* that they hit the cache.
- **Mutable per-instance caches are a correctness hazard, not an optimization:** A cache keyed by shape or topology (`_is_closed_cache = (n_cities, is_closed)`) is poisoned by any synthetic batch whose rows are identical (`cp.zeros` makes `0 == 0` read as "closed"). Keep derived state in `ProblemContext`, or key it by content hash.

## Accelerated & Benchmarked Code Gate

Run this gate for any change touching CUDA kernels, CuPy/NumPy branches, timing instrumentation, RNG, warm-up, or benchmark/report code. Each gate names the observation that fails today and the command that produces it — attach the output. Detailed patterns: `references/gpu-and-scientific-computing-review.md`.

| # | Gate | Falsifiable check (run it, paste it) |
| --- | --- | --- |
| 1 | **Decorator & instrumentation sync audit (`BUG-26`)** — no hidden event/stream sync in `@time_strategy`, `PhaseTimer.measure`, `is_gpu_array`, `to_cpu_batch`, context managers, or base-class hooks. A module-scoped `grep "Stream.null.synchronize()"` is never evidence. | Time `method.__wrapped__(...)` (decorator bypassed) against `method(...)` over ≥20 calls on a resident population. Ratio ≫ 1 (measured: $260.840\ \text{ms}$ wrapped vs $0.363\ \text{ms}$ enqueue) proves the decorator blocks; ratio ≈ 1 proves it does not. |
| 2 | **Cross-backend stochastic & algorithmic bit-identity (`BUG-24`, `BUG-28`)** — identical RNG API, draw count, `dtype` width (`rng.choice` vs `rng.integers`, `int64` vs `int32` in PCG64 consume differently), and replacement semantics on the CPU and GPU siblings; route bounds resolved from topology (`resolve_route_bounds` over `_mutation_bounds` and the declared `context.has_depot_endpoints`; never the removed positional heuristic `_has_depot_endpoints(route)`) | One seed → `array_equal(CPU, GPU)` on offspring/routes. `grep -n "rng\.\(choice\|integers\|permutation\)"` must show the *same shared helper* (`sample_distinct_pairs`) in both siblings; all index draws `dtype=np.int32`. Bounds probe: open TSP tour → `(0, n)`; CVRP `[0, …, 0]` → `(1, n - 1)`. |
| 3 | **Stateful strategy cache & warm-up isolation (`BUG-24`, `BUG-25`)** — no mutable shape/topology cache on a strategy instance; warm-up must not mutate the measured state and must cover *every* pipeline step, including periodic ones | `grep -rn "_cache" src/algorithms/strategies/` → zero instance-level `(shape, topology)` keys. Warm-up clones the instance when `algorithm_factory is None`; `_compile_kernel_cached.cache_info().currsize` must be **constant** across all measured repetitions with `max_generations ≥ interval` (a delta of 1 is the JIT spike: measured 26.27× on repetition 1). |
| 4 | **VRAM cache residency & telemetry completeness (`BUG-27`, `BUG-30`)** — context-owned caches (`get_gpu_distances`, `get_gpu_candidate_list`) are the only source of GPU operands; every host↔device transfer increments `h2d_bytes`/`d2h_bytes`, `incremental_mode` included; every `PhaseTimer` bucket reaches the report and the DB | `h2d_bytes`/`d2h_bytes` diff over $G \in \{1, 5\}$ must be `0`; `sum(phase_share_pct.values()) ≈ 100` **including** `survival` and `host_sync`; `grep -n "survival\|host_sync"` present in `report_generator.py`, `schema.sql`, and `import_checkpoints.py` — 2/3 is a defect. |
| 5 | **CUDA kernel structural & bounds audit (`BUG-29`)** — grid guard on every indexed kernel, no reduction barriers in the no-improvement path, no unused dynamic shared memory, no serial Thread-0 loops that the block could parallelize | Per `.cu` checklist in the reference: `if (idx >= n_tours) return;` present; `__syncthreads()` not reached when `s_deltas[0] >= 0`; `_shared_mem_bytes == 0` when candidate mode never touches `s_tour`; `for (k = tid; k < num_swaps; k += blockDim.x)` replaces `while (left < right)` under `tid == 0`. |
| 6 | **Falsifiable DoD replay** — re-execute the exact DoD command on the final tree, across **every** sibling file in the directory | Command and output attached verbatim; a `→ 0` that skipped a sibling `.cu` or `.py` is a false pass. |
| 7 | **`warmup()` purity & fair CPU baselines** — `warmup()` must not mutate `context.rng`, `@time_strategy`, or byte/launch counters; CPU baselines must not rely on `.tolist()` Python hot loops that distort GPU speedup claims | Snapshot `context.rng.bit_generator.state` and counters before/after `warmup()` -> identical; `rg -n "\.tolist\(\)" src/algorithms/strategies/` -> zero in hot loops (details: ref §6–§7). |
| 8 | **CUDA warp SIMD utilization & god-file ceiling** — flag `if (tid == 0)` `O(n)`/`O(n*B)` serial loops wasting `96.9%` of warp lanes and modules exceeding ~600 LOC without cohesion justification | Inspect every new `.cu` for `tid == 0` loops and global access coalescing; check `rtk wc -l` on touched modules (details: ref §7). |
| 9 | **Statistical invariance & doc/schema honesty** — partial-feasibility (`0 < feas < 1`) stats must separate ordinal dominance from cardinal CIs, normalize multi-unit violations, and every documented config key must exist in schema + loader | Perturb jump constant in tests -> p-values invariant; `rg` every documented config key in `src/` and `configs/schemas/` (details: ref §8). |

**Gate 1 probe (runnable, ~8 lines):**

```python
import time
raw = getattr(strategy.improve_batch, "__wrapped__", strategy.improve_batch)  # bypass @time_strategy
for fn in (raw, strategy.improve_batch):
    t0 = time.perf_counter(); [fn(pop_gpu, ctx) for _ in range(20)]
    print(fn.__qualname__, (time.perf_counter() - t0) / 20 * 1e3, "ms/call")
# expect: both lines within ~5% → async. decorated ≫ raw → hidden end_evt.synchronize().
```

## Structural Remedies

When you flag a structural problem, propose the move — not just the problem. A review that only says "this is complex" leaves the author guessing. Reach for a named restructuring:

- **Replace a chain of conditionals** with a typed model or an explicit dispatcher.
- **Collapse duplicate branches** into a single clearer flow.
- **Separate orchestration from business logic** so each reads on its own.
- **Move feature-specific logic** out of a shared module into the package that owns the concept.
- **Reuse the canonical helper** instead of a bespoke near-duplicate.
- **Make a type boundary explicit** so downstream branching disappears.
- **Delete a pass-through wrapper** that adds indirection without clarifying the API.
- **Extract a helper, or split a large file** into focused modules.

Prefer the remedy that removes moving pieces over one that spreads the same complexity around.

## Change Sizing

Small, focused changes are easier to review, faster to merge, and safer to deploy. Target these sizes:

```
~100 lines changed   → Good. Reviewable in one sitting.
~300 lines changed   → Acceptable if it's a single logical change.
~1000 lines changed  → Too large. Split it.
```

**Watch file size, not just diff size.** A small diff can still push a file past a healthy boundary — around 1000 *total* lines in a single file (distinct from the ~1000 *changed*-lines threshold above) is a common inspection signal, not a hard cap. When a change materially grows an already-large file, ask whether to extract helpers, subcomponents, or modules *first*, before piling more on. Decompose, then add.

**What counts as "one change":** A single self-contained modification that addresses one thing, includes related tests, and keeps the system functional after submission. One part of a feature — not the whole feature.

**Splitting strategies when a change is too large:**

| Strategy | How | When |
| ---------- | ----- | ------ |
| **Stack** | Submit a small change, start the next one based on it | Sequential dependencies |
| **By file group** | Separate changes for groups needing different reviewers | Cross-cutting concerns |
| **Horizontal** | Create shared code/stubs first, then consumers | Layered architecture |
| **Vertical** | Break into smaller full-stack slices of the feature | Feature work |

**When large changes are acceptable:** Complete file deletions and automated refactoring where the reviewer only needs to verify intent, not every line.

**Separate refactoring from feature work.** A change that refactors existing code and adds new behavior is two changes — submit them separately. Small cleanups (variable renaming) can be included at reviewer discretion.

## Change Descriptions

Every change needs a description that stands alone in version control history.

**First line:** Short, imperative, standalone. "Delete the FizzBuzz RPC" not "Deleting the FizzBuzz RPC." Must be informative enough that someone searching history can understand the change without reading the diff.

**Body:** What is changing and why. Include context, decisions, and reasoning not visible in the code itself. Link to bug numbers, benchmark results, or design docs where relevant. Acknowledge approach shortcomings when they exist.

**Anti-patterns:** "Fix bug," "Fix build," "Add patch," "Moving code from A to B," "Phase 1," "Add convenience functions."

## Review Process

### Step 1: Understand the Context

Before looking at code, understand the intent:

```
- What is this change trying to accomplish?
- What spec or task does it implement?
- What is the expected behavior change?
```

### Step 2: Review the Tests First

Tests reveal intent and coverage:

```
- Do tests exist for the change?
- Do they test behavior (not implementation details)?
- Are edge cases covered?
- Do tests have descriptive names?
- Would the tests catch a regression if the code changed?
```

### Step 3: Review the Implementation

Walk through the code with the five axes in mind:

```
For each file changed:
1. Correctness: Does this code do what the test says it should?
2. Readability: Can I understand this without help?
3. Architecture: Does this fit the system?
4. Security: Any vulnerabilities?
5. Performance: Any bottlenecks?
```

### Step 4: Categorize Findings

Label every comment with its severity so the author knows what's required vs optional:

| Prefix | Meaning | Author Action |
| -------- | --------- | --------------- |
| *(no prefix)* | Required change | Must address before merge |
| **Critical:** | Blocks merge | Security vulnerability, data loss, broken functionality |
| **Nit:** | Minor, optional | Author may ignore — formatting, style preferences |
| **Optional:** / **Consider:** | Suggestion | Worth considering but not required |
| **FYI** | Informational only | No action needed — context for future reference |

This prevents authors from treating all feedback as mandatory and wasting time on optional suggestions.

**Lead with what matters.** Order findings by leverage: correctness and security first, then structural regressions and missed simplifications, then everything else. Don't bury a real issue under cosmetic nits — a few high-conviction comments beat a long list. If you have one structural problem and ten nits, the structural problem *is* the review.

### Step 5: Verify the Verification

Check the author's verification story:

```
- What tests were run?
- Did the build pass?
- Was the change tested manually?
- Are there screenshots for UI changes?
- Is there a before/after comparison?
```

## Multi-Model Review Pattern

Use different models for different review perspectives:

```
Model A writes the code
    │
    ▼
Model B reviews for correctness and architecture
    │
    ▼
Model A addresses the feedback
    │
    ▼
Human makes the final call
```

This catches issues that a single model might miss — different models have different blind spots.

**Example prompt for a review agent:**

```
Review this code change for correctness, security, and adherence to
our project conventions. The spec says [X]. The change should [Y].
Flag any issues as Critical, Required, Optional, or Nit.
```

## Dead Code Hygiene

After any refactoring or implementation change, check for orphaned code:

1. Identify code that is now unreachable or unused
2. List it explicitly
3. **Ask before deleting:** "Should I remove these now-unused elements: [list]?"

Don't leave dead code lying around — it confuses future readers and agents. But don't silently delete things you're not sure about. When in doubt, ask.

```
DEAD CODE IDENTIFIED:
- formatLegacyDate() in src/utils/date.ts — replaced by formatDate()
- OldTaskCard component in src/components/ — replaced by TaskCard
- LEGACY_API_URL constant in src/config.ts — no remaining references
→ Safe to remove these?
```

## Review Speed

Slow reviews block entire teams. The cost of context-switching to review is less than the waiting cost imposed on others.

- **Respond within one business day** — this is the maximum, not the target
- **Ideal cadence:** Respond shortly after a review request arrives, unless deep in focused coding. A typical change should complete multiple review rounds in a single day
- **Prioritize fast individual responses** over quick final approval. Quick feedback reduces frustration even if multiple rounds are needed
- **Large changes:** Ask the author to split them rather than reviewing one massive changeset

## Handling Disagreements

When resolving review disputes, apply this hierarchy:

1. **Technical facts and data** override opinions and preferences
2. **Style guides** are the absolute authority on style matters
3. **Software design** must be evaluated on engineering principles, not personal preference
4. **Codebase consistency** is acceptable if it doesn't degrade overall health

**Don't accept "I'll clean it up later."** Experience shows deferred cleanup rarely happens. Require cleanup before submission unless it's a genuine emergency. If surrounding issues can't be addressed in this change, require filing a bug with self-assignment.

## Honesty in Review

When reviewing code — whether written by you, another agent, or a human:

- **Don't rubber-stamp.** "LGTM" without evidence of review helps no one.
- **Don't soften real issues.** "This might be a minor concern" when it's a bug that will hit production is dishonest.
- **Quantify problems when possible.** "This N+1 query will add ~50ms per item in the list" is better than "this could be slow."
- **Push back on approaches with clear problems.** Sycophancy is a failure mode in reviews. If the implementation has issues, say so directly and propose alternatives.
- **Accept override gracefully.** If the author has full context and disagrees, defer to their judgment. Comment on code, not people — reframe personal critiques to focus on the code itself.

## Dependency Discipline

Part of code review is dependency review:

**Before adding any dependency:**

1. Does the existing stack solve this? (Often it does.)
2. How large is the dependency? (Check bundle impact.)
3. Is it actively maintained? (Check last commit, open issues.)
4. Does it have known vulnerabilities? (`npm audit`)
5. What's the license? (Must be compatible with the project.)

**Rule:** Prefer standard library and existing utilities over new dependencies. Every dependency is a liability.

**Upgrading an existing dependency** is a code change like any other, and the riskiest upgrades are the ones merged in bulk with a message like "bump deps." Review them with the same discipline:

1. **Read the changelog, not just the version number.** Semver is a promise the maintainer may not have kept — a "patch" can carry a behavioral change. For a major bump, read the migration notes and find what breaks.
2. **One dependency per change.** Upgrade and merge them individually (or in small related groups). When a bulk bump breaks the build, you've lost which package did it; a single-package change makes the cause obvious and the revert clean.
3. **Let the tests decide.** The upgrade is verified by a green suite before *and* after, not by "it installed." If coverage around the dependency's behavior is thin, that gap is the real finding — add a test first.
4. **Mind the transitive graph.** Most installed packages are ones nobody chose directly. Review the lockfile diff, not just `package.json`; a single direct bump can pull in dozens of indirect changes.
5. **Keep the lockfile honest.** Commit it, review its diff, and never hand-edit it. The lockfile is the thing that actually pins what ships.

For triaging `npm audit` findings and supply-chain risk (typosquatting, compromised maintainers), follow the `security-and-hardening` skill — this section covers the upgrade *workflow*, that one covers the security verdict.

## The Review Checklist

```markdown
## Review: [PR/Change title]

### Context
- [ ] I understand what this change does and why

### Correctness
- [ ] Change matches spec/task requirements
- [ ] Edge cases handled
- [ ] Error paths handled
- [ ] Tests cover the change adequately

### Readability
- [ ] Names are clear and consistent
- [ ] Logic is straightforward
- [ ] No unnecessary complexity

### Architecture
- [ ] Follows existing patterns
- [ ] No unnecessary coupling or dependencies
- [ ] Appropriate abstraction level
- [ ] Refactors reduce complexity rather than relocate it
- [ ] No feature logic in shared modules; file stays within a healthy size

### Security
- [ ] No secrets in code
- [ ] Input validated at boundaries
- [ ] No injection vulnerabilities
- [ ] Auth checks in place
- [ ] External data sources treated as untrusted

### Performance
- [ ] No N+1 patterns
- [ ] No unbounded operations
- [ ] Pagination on list endpoints

### Accelerated / Scientific
- [ ] `__wrapped__` timing probe run: decorated ≈ raw call (no hidden `end_evt.synchronize()`)
- [ ] CPU/GPU parity test asserts bit-identical output for the same seed, same RNG helper and `int32` draws
- [ ] Route bounds derived from topology (open tour `(0, n)` vs. closed `(1, n - 1)`), not hardcoded
- [ ] No mutable `(shape, topology)` cache on a strategy instance; warm-up clones the instance
- [ ] `_compile_kernel_cached.cache_info().currsize` constant across measured repetitions, periodic steps included
- [ ] `h2d_bytes`/`d2h_bytes` invariant across a multi-generation loop and under `incremental_mode`
- [ ] `PhaseTimer` buckets sum to ~100% of wall time in the report; every bucket persisted to DuckDB
- [ ] Context GPU caches (`get_gpu_distances`, `get_gpu_candidate_list`) have call sites in every GPU sibling
- [ ] Every `.cu` has its grid guard, no dead barriers, and no unused dynamic shared memory
- [ ] DoD command re-run verbatim across every sibling kernel and module

### Verification
- [ ] Tests pass
- [ ] Build succeeds
- [ ] Manual verification done (if applicable)

### Verdict
- [ ] **Approve** — Ready to merge
- [ ] **Request changes** — Issues must be addressed
```

## See Also

- For detailed security review guidance, see `../../references/security-checklist.md`
- For performance review checks, see `../../references/performance-checklist.md`
- For GPU/scientific review patterns (decorator sync tracing, RNG parity, kernel sweeps, telemetry conservation), see [gpu-and-scientific-computing-review.md](./references/gpu-and-scientific-computing-review.md)

## Common Rationalizations

| Rationalization | Reality |
| --- | --- |
| "It works, that's good enough" | Working code that's unreadable, insecure, or architecturally wrong creates debt that compounds. |
| "I wrote it, so I know it's correct" | Authors are blind to their own assumptions. Every change benefits from another set of eyes. |
| "We'll clean it up later" | Later never comes. The review is the quality gate — use it. Require cleanup before merge, not after. |
| "AI-generated code is probably fine" | AI code needs more scrutiny, not less. It's confident and plausible, even when wrong. |
| "The tests pass, so it's good" | Tests are necessary but not sufficient. They don't catch architecture problems, security issues, or readability concerns. |
| "The refactor makes it cleaner" | Relocating complexity isn't reducing it. If the reader still holds the same number of concepts, the structure didn't improve — look for the version where branches disappear. |
| "It's only a small addition to this file" | Small diffs still push files past a healthy size and bolt branches onto unrelated flows. Judge the resulting structure, not the diff size. |
| "It's just a version bump" | A bump is a behavior change you didn't write. Read the changelog; semver doesn't guarantee no breakage. |
| "I'll upgrade everything in one PR to save time" | A bulk bump that breaks the build hides which package did it. One dependency per change keeps the cause and the revert clean. |
| "`grep synchronize` returns 0, so it's async" | The call can live in a decorator, context manager, or base-class hook. Zero matches in the module is not zero on the call path. |
| "I only optimized the GPU path" | Unilateral RNG/`dtype` changes destroy bit-identity with the CPU reference and handicap the baseline you compare against. |
| "The DoD grep passed" | A grep that skipped a sibling file or ran on a stale tree reports 0 for code that still matches. Re-run the exact command and paste it. |
| "Telemetry is just a log line" | A new timing bucket or config key is a contract across producer, aggregator, validator, schema, and report — 4/5 layers is a defect. |
| "I removed every `Stream.null.synchronize()`" | The barrier may sit in a decorator, a `RawKernel` wrapper, or `int(tour.max())`. Only a `__wrapped__` timing probe distinguishes enqueue from execution. |
| "The parity test passes, so CPU and GPU match" | Parity on one seed proves nothing if the GPU class alone switched `rng.choice` → `rng.integers` or `int64` → `int32`; the streams diverge on the next draw. Compare the sampling helper in *both* siblings. |
| "Warm-up already runs one generation" | One generation compiles nothing when the expensive step fires every tenth (`PeriodicLocalSearchStep`). Assert `cache_info().currsize` is flat across repetitions instead of trusting wall-clock. |
| "The cache is just a memo" | A cache keyed by `(n, is_closed)` accepts synthetic `zeros` batches where `0 == 0` reads as "closed" and poisons every later real run. State belongs to the context, not the strategy instance. |

## Red Flags

- PRs merged without any review
- Review that only checks if tests pass (ignoring other axes)
- "LGTM" without evidence of actual review
- Security-sensitive changes without security-focused review
- Large PRs that are "too big to review properly" (split them)
- No regression tests with bug fix PRs
- Review comments without severity labels — makes it unclear what's required vs optional
- Accepting "I'll fix it later" — it never happens
- A refactor that moves code around without reducing the number of concepts a reader must hold
- A change that grows an already-large file instead of decomposing it
- New conditionals scattered into unrelated code paths (a missing abstraction)
- A bespoke helper that duplicates an existing canonical one, or feature logic placed in a shared module
- A bulk "bump dependencies" PR with no changelog review and no per-package isolation
- A lockfile change that's hand-edited, uncommitted, or merged without reviewing its diff
- A "GPU path is async now" claim backed only by a module-scoped grep for `synchronize()`
- RNG/sampling changes applied to one backend but not the other
- A new `ProblemContext` GPU getter or cache with zero call sites
- A DoD claim of `→ 0` on a grep that did not cover every sibling kernel or module
- A new phase/bucket/config key that stops before the report table
- A `(shape, topology)` cache stored on a strategy instance, or a warm-up that reuses the measured instance
- A warm-up justified by wall-clock instead of `_compile_kernel_cached.cache_info().currsize`
- A `.cu` kernel indexing a per-tour slot with no `>= n_tours` guard, or a `while (left < right)` loop running on `tid == 0`
- Route bounds hardcoded to `(1, n - 1)` regardless of whether the tour is open

## Verification

After review is complete:

- [ ] All Critical issues are resolved
- [ ] All Required (no-prefix) changes are resolved or explicitly deferred with justification
- [ ] Tests pass
- [ ] Build succeeds
- [ ] The verification story is documented (what changed, how it was verified)
- [ ] Dependency upgrades were reviewed against their changelog, isolated per package, and verified by a green suite with the lockfile diff reviewed
- [ ] For accelerated/benchmarked code: all six Accelerated & Benchmarked Code Gates were each answered with a command and its output

**Presumptive blockers:** surface and propose the simpler design for each of these; escalate to Required only when the change actively makes structure worse: a refactor that relocates complexity instead of reducing it; a change that pushes a file past the size boundary with no decomposition; feature logic added to a shared module; a near-duplicate of an existing canonical helper; a silent fallback that hides an unclear invariant; a performance claim whose hot path still synchronizes; a "done" backed by a grep the reviewer cannot reproduce.
