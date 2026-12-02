---
title: "3-opt Local Search: Move Anatomy, Scan Redundancy, Cost, and Topology Limits"
description: >
  Analysis of the solver's 3-opt local search: the seven reconnection cases of a 3-opt move,
  the exhaustive and candidate-list scans that evaluate them on CPU and GPU, the measured
  redundancy of cases 2 and 3, the cost of the three-edge cases, why mutation tests cannot
  see cases 1 to 3, and why open paths are rejected and ATSP instances are not guarded.
created: 2026-12-01
status: draft
type: analysis
scope: global
author:
  - "Lucas Galdino"
  - "Claude Haiku 5.5"
modifications:
  - date_modified: 2026-12-01
    modifications:
      - description: >
          Replaced the pasted chat answer with a complete knowledge-base analysis: move anatomy,
          scan semantics, the n=52 redundancy census, the n=200 cost probe, the mutation-test
          result, topology and ATSP findings, and the virtual-city analysis for open paths.
          Open decisions are recorded as open; none of the proposed changes is implemented.
  - date_modified: 2026-12-01
    modifications:
      - description: >
          Added the redundancy analysis to section 4 (cases 1 to 3 as 2-opt moves, the three causes
          of repetition, the multiplicity model with its verified closed forms, and what can be
          removed), the tie-breaking breakdown and mirror mechanism to section 5, the test-design
          note to section 6, the LKH-3.0.8 HPP facts to section 8.2, the rename decision to section
          8.4, and the current status to section 9. Snippets were run from the repository root and
          their output pasted. No source or test file was changed; the 0.727 ratio is still not
          applied. The model snippet now checks that the sets of reachable arrays are identical
          without the per-triple cases 2 and 3 and without cases 1 to 3. Sections 5, 7, 8 and 9
          record the decisions on open paths (`TSP`/`ATSP` with `return_to_depot=False`, after the `OTSP` type was abandoned on 2026-12-01), the `Asymmetric` ATSP classes, the
          topology-based `Closed`/`Open` qualifiers (with interim `Closed` names for the 3-opt `Tour`
          classes) and the `skip_redundant_two_opt_cases` parameter. Sections 7 and 9 record the
          decision to support HCP through the reduction to a symmetric TSP with 0/1 costs.
          On 2026-12-01 the open-path decision was revised (`DP18-7`): no `OTSP` type; open paths
          stay `TSP`/`ATSP` with `return_to_depot=False`, and section 8.2 records the revision. Task 18.12 implemented the virtual edge (section 8, with the cycle SASS identity, the timing ratio, the A–E result and the skip-flag enumeration), restored the unqualified class names (sections 8.4 and 9), and recorded the free-start anchor order in sections 3, 5 and 6.
      - description: >
          Corrected the GPU tie-breaking rule to the smallest thread, order (i mod B, i), in
          sections 5 and 6; recorded the Task 18.9 implementation and its measured 0.718 ratio in
          sections 3.2, 5 and 9.
      - description: >
          Named the 3-opt Tour classes LocalSearchCPUTourThreeOptClosed and LocalSearchGPUTourThreeOptClosed,
          renamed the topology field to has_depot_endpoints in sections 7 and 8.1, and recorded Task 18.10
          as implemented in section 8.4. Also replaced the stale terminology box and the current-names
          sentence in section 8.4, and the status line in section 9, now that Tasks 18.9 and 18.10 are implemented.
  - date_modified: 2026-12-03
    modifications:
      - description: >
          Documentation defects fixed in place: the CPU reference `_anchor_best_exhaustive` is
          named `anchor_best_exhaustive` (it is a module-level function of `three_opt.py`), and
          the setup of the measured GPU run uses the current class name `LocalSearchGPUTourThreeOpt`
          instead of the `...Closed` name that was in use between Tasks 18.10 and 18.12; the
          link to the topology guard points to `three_opt.py::three_opt_topology`, not to a
          retired method.
related_files:
  - "[three_opt.py](../../src/algorithms/strategies/local_search/three_opt.py)"
  - "[three_opt_gpu.py](../../src/algorithms/strategies/local_search/three_opt_gpu.py)"
  - "[three_opt_common.cuh](../../src/algorithms/strategies/local_search/kernels/three_opt_common.cuh)"
  - "[three_opt_multi_move.cu](../../src/algorithms/strategies/local_search/kernels/three_opt_multi_move.cu)"
  - "[route_helpers.py](../../src/utils/route_helpers.py)"
  - "[problem.py](../../src/data_models/problem.py)"
  - "[problem_context.py](../../src/protocols/problem_context.py)"
  - "[test_unit_three_opt_cpu.py](../../tests/algorithms/strategies/local_search/test_unit_three_opt_cpu.py)"
tags:
  - analysis/gpu
  - analysis/complexity
  - analysis/performance
  - analysis/architecture
  - algorithm/tsp
  - algorithm/local-search
  - algorithm/2opt
  - algorithm/cuda
  - notes/theory
  - notes/mathematics
  - notes/cuda
  - benchmark/performance
---

# 3-opt Local Search: Move Anatomy, Scan Redundancy, Cost, and Topology Limits

## 1. Purpose and scope

A **tour** of a symmetric TSP instance is a Hamiltonian cycle $t=(t_0,\ldots,t_{n-1})$ with cost

$$
C(t)=\sum_{p=0}^{n-1} d\big(t_p,\,t_{(p+1)\bmod n}\big).
$$

A **3-opt move** removes three edges of the tour and reconnects the three resulting pieces. A move is *improving* when its delta is negative:

$$
\Delta = C(t')-C(t) < 0 .
$$

The solver repeatedly applies improving 3-opt moves until none is left, which is a local optimum with respect to the 3-opt neighbourhood (Lin, 1965). This note covers five questions about that search:

1. Which reconnections a move can produce, and what each one costs to evaluate (section 2).
2. Which of those the CPU and GPU scans actually evaluate, and how many evaluations are redundant (sections 3 and 4).
3. Where the GPU time goes (section 5).
4. Why the mutation tests in the suite do not detect the redundant cases (section 6).
5. Which problem types the code accepts, which it rejects, and what would be needed to support more (sections 7 and 8).

All statements describe the current code. Open decisions are collected in section 9. Runnable checks are given where the claim can be reproduced from the repository; the GPU timing in section 5 comes from a scratch probe that is not committed, so it has no snippet.

## 2. Move anatomy

### 2.1 Cuts and segments

A move is identified by three positions $0 \le i < j < k \le n-1$. The **cuts** remove the edges

$$
(a,b)=(t_i,t_{i+1}),\qquad (c,d)=(t_j,t_{j+1}),\qquad (e,f)=(t_k,t_{(k+1)\bmod n}).
$$

What remains is the path $\ldots a$, the segment $S_1 = t_{i+1..j}$ running from $b$ to $c$, the segment $S_2 = t_{j+1..k}$ running from $d$ to $e$, and the path $f\ldots$. A prime (for example $S_1'$) marks a reversed segment. The code implementing the case table is [three_opt.py::three_opt_delta](../../src/algorithms/strategies/local_search/three_opt.py).

### 2.2 The seven reconnections

Let $\text{old}=d(a,b)+d(c,d)+d(e,f)$. Each case has a delta of the form $\text{new} - \text{old}$, where $\text{new}$ is the sum of the three new edges:

| Case | New tour | Delta | Edges replaced |
| --- | --- | --- | --- |
| 1 | $a\,S_1'\,S_2\,f$ | $d(a,c)+d(b,d)-d(a,b)-d(c,d)$ | 2 (a 2-opt move) |
| 2 | $a\,S_1\,S_2'\,f$ | $d(c,e)+d(d,f)-d(c,d)-d(e,f)$ | 2 (a 2-opt move) |
| 3 | $a\,S_2'\,S_1'\,f$ | $d(a,e)+d(b,f)-d(a,b)-d(e,f)$ | 2 (a 2-opt move) |
| 4 | $a\,S_1'\,S_2'\,f$ | $d(a,c)+d(b,e)+d(d,f)-\text{old}$ | 3 (pure 3-opt) |
| 5 | $a\,S_2\,S_1\,f$ | $d(a,d)+d(b,e)+d(c,f)-\text{old}$ | 3 (pure 3-opt) |
| 6 | $a\,S_2\,S_1'\,f$ | $d(a,d)+d(c,e)+d(b,f)-\text{old}$ | 3 (pure 3-opt) |
| 7 | $a\,S_2'\,S_1\,f$ | $d(a,e)+d(b,d)+d(c,f)-\text{old}$ | 3 (pure 3-opt) |

Cases 1 to 3 each re-add one of the removed edges, so they are 2-opt moves in the sense of Croes (1958). Cases 4 to 7 replace all three edges and are the genuine 3-opt reconnections (Lin, 1965). Case 5 is the only reconnection that keeps both segments in their original direction; the code still reaches it through three reversals (section 2.3).

Across all seven cases only nine distinct new-edge distances occur: $(a,c),(a,d),(a,e),(b,d),(b,e),(b,f),(c,e),(c,f),(d,f)$. This matters for cost (section 5): the scan loads each one at most once per triple.

### 2.3 Applying a move

A move is applied as at most three in-place reversals of the array, which is why the code never needs a second copy of the tour. Step 1 reverses $[i+1,j]$, step 2 reverses $[j+1,k]$, and step 3 reverses $[i+1,k]$.

| Case | Reversal steps |
| --- | --- |
| 1 | {1} |
| 2 | {2} |
| 3 | {3} |
| 4 | {1, 2} |
| 5 | {1, 2, 3} |
| 6 | {2, 3} |
| 7 | {1, 3} |

Applying the chosen move costs $O(\text{segment length})$. This is done once per pass, so it is negligible next to the scan (section 5).

The formulas in section 2.2 are pinned by a runnable check. Run it from the repository root:

```bash
.venv/bin/python -m pytest "tests/algorithms/strategies/local_search/test_unit_three_opt_cpu.py::test_scalar_delta_matches_recomputed_cost_for_every_case" -q
```

Expected output (the timing varies):

```text
1 passed in 0.20s
```

The test compares each case's formula with the cost recomputed from the new tour, so a wrong formula fails it. See [test_unit_three_opt_cpu.py::test_scalar_delta_matches_recomputed_cost_for_every_case](../../tests/algorithms/strategies/local_search/test_unit_three_opt_cpu.py).

## 3. What the solver evaluates

The search is organised around an **anchor**: the first cut $i$, which one GPU thread or one CPU loop iteration owns. The anchor fixes $i$ and scans the other two cuts. Anchors are independent of one another, so they can run in parallel.

### 3.1 Exhaustive scan (`candidate_k=None`)

Implemented on the GPU by [three_opt_common.cuh::three_opt_scan_exhaustive_at](../../src/algorithms/strategies/local_search/kernels/three_opt_common.cuh) and on the CPU by [three_opt.py::anchor_best_exhaustive](../../src/algorithms/strategies/local_search/three_opt.py). The CPU version vectorises the $k$ axis with NumPy. On the GPU, [three_opt_common.cuh::three_opt_scan_neighborhood](../../src/algorithms/strategies/local_search/kernels/three_opt_common.cuh) strides the anchors across the thread block.

The exhaustive scan evaluates every triple, with these rules:

| Case | Evaluated | Reason |
| --- | --- | --- |
| 1 | once per pair $(i,j)$, only when $j > i+1$; stored with the **sentinel** $k=j$ | The delta does not depend on $k$. A sentinel is a placeholder in an unused field; $k=j$ is below every valid $k>j$, so it cannot be mistaken for a real triple. |
| 2 | per triple, only when $k > j+1$ | $S_2$ must have at least two cities. A one-city segment reverses to itself, so the move is a 2-opt move already counted elsewhere. |
| 3 | per triple, except at $(i=0,\,k=n-1)$ on a cycle | Reversing $t[1..n-1]$ walks the same cycle backwards, so the delta is 0. |
| 4 to 7 | per triple, always | These are the genuine 3-opt moves. |

The upper bound of $k$ is $k_{\max}=n-1$ for a cyclic tour and $k_{\max}=n-2$ for a depot-bounded route $[0,\ldots,0]$, because the closed route has no wrap-around edge (section 7).

**Ties.** Inside one anchor, the lowest $(j,k,\text{case})$ wins, because the comparison is a strict `<`. Across anchors, the GPU block election keeps the smallest thread index. The reasoning and the measurements behind that rule are in [analysis-gpu-reduction-patterns.md §Deterministic tie-breaking in block arg-min reductions](analysis-gpu-reduction-patterns.md#deterministic-tie-breaking-in-block-arg-min-reductions). With a free start (section 8, Task 18.12), anchors begin at -1, so the cross-anchor order is `((i + 1) mod B, i)`.

**Selection rule.** A pass chooses one move according to the selection mode:

| Mode | CPU | GPU | Behaviour |
| --- | --- | --- | --- |
| `best` / `batch` | yes | yes | Apply the single best move per pass. |
| `multi_move` | no | yes | Apply several disjoint improving moves per pass, steepest first (Rocki & Suda, 2012, 2013). |
| `naive` | no | yes | One kernel launch per tour. |

### 3.2 Candidate-list scan (`candidate_k=K`)

Implemented on the GPU by [three_opt_common.cuh::three_opt_scan_candidates_at](../../src/algorithms/strategies/local_search/kernels/three_opt_common.cuh) and on the CPU by [three_opt.py::_anchor_best_candidates](../../src/algorithms/strategies/local_search/three_opt.py). A **candidate list** for a city is its $K$ nearest neighbours. The scan only considers moves whose new edges come from these lists, which cuts the work from $O(n^3)$ to roughly $O(nK^2)$ (Bentley, 1992).

It is used only on cyclic tours; the admissibility test is [route_helpers.py::candidate_lists_admissible](../../src/utils/route_helpers.py).

- **2-opt seeds.** Case 1 is evaluated with $v_1$ taken from the $K$ nearest neighbours of $a$.
- **Pure 3-opt moves (cases 4 to 7).** Both new edges at $a$ and $b$ come from neighbour lists and must pass the **gain criterion**: a new edge is only explored if it is shorter than the edge it replaces, that is $d(a,v_1)<d(a,b)$ or $d(b,v_2)<d(a,b)$. The criterion prunes moves that cannot be improving at their first step, and it is the central pruning idea of Lin and Kernighan (1973) and of Johnson & McGeoch (1997).
- **Rotation.** These moves are mapped to sorted cuts by a rotation of the cycle, implemented in [three_opt_common.cuh::three_opt_consider_cyclic](../../src/algorithms/strategies/local_search/kernels/three_opt_common.cuh) and [three_opt.py::_canonical_cuts](../../src/algorithms/strategies/local_search/three_opt.py).

Cases 2 and 3 are not evaluated in this mode. Not every move is evaluated at all: that is the purpose of a candidate list, and it is the reason the candidate scan is a heuristic rather than an exact neighbourhood search.

The `skip_redundant_two_opt_cases` flag (section 5) has no effect in this scan, because it never evaluates per-triple cases 2 and 3. When candidate lists are not admissible, the exhaustive scan runs instead, and the flag applies.

### 3.3 Execution on the GPU

A **warp** is the group of 32 CUDA threads that the hardware issues in lockstep. When threads of one warp take different branches, the hardware executes the branches one after another and masks the idle threads; this is **warp divergence**, and it costs throughput. A branch that is the same for every thread of a launch, such as the `closed` flag that selects $k_{\max}$, cannot diverge. A branch that depends on per-triple data, such as the case-2 guard $k>j+1$, can.

## 4. Redundancy in the exhaustive neighbourhood

The census below was produced by running the snippet. It takes a random cyclic tour with $n=52$, enumerates every evaluation in the order used by `anchor_best_exhaustive`, applies each case, and counts how many tour edges really change.

```python
import sys; sys.path.insert(0, "src")
from collections import Counter
import numpy as np
from algorithms.strategies.local_search.three_opt import apply_three_opt_case

def edges(t):
    return frozenset(frozenset(map(int, e)) for e in zip(t, np.roll(t, -1)))

def exhaustive_evaluations(n):  # cyclic tour, same order as anchor_best_exhaustive
    for i in range(n - 2):
        for j in range(i + 1, n - 1):
            if j > i + 1:
                yield i, j, j, 1
            for k in range(j + 1, n):
                if k > j + 1:
                    yield i, j, k, 2
                if not (i == 0 and k == n - 1):
                    yield i, j, k, 3
                yield from ((i, j, k, c) for c in (4, 5, 6, 7))

n = 52
t = np.random.default_rng(3).permutation(n).astype(np.int32)
base = edges(t)
changed, distinct = Counter(), {2: set(), 3: set()}
for i, j, k, c in exhaustive_evaluations(n):
    e = edges(apply_three_opt_case(t, i, j, k, c))
    m = len(base - e)
    changed[m] += 1
    if m in distinct:
        distinct[m].add(e)
print(sum(changed.values()), dict(sorted(changed.items())))
print("2-opt:", changed[2], "evaluations for", len(distinct[2]), "distinct tours")
print("3-opt:", changed[3], "evaluations for", len(distinct[3]), "distinct tours")
```

Expected output:

```text
132500 {0: 52, 2: 49248, 3: 83200}
2-opt: 49248 evaluations for 1274 distinct tours
3-opt: 83200 evaluations for 80704 distinct tours
```

The per-case breakdown from the same census:

| Case | Evaluations | 2-edge change (a 2-opt move) | 3-edge change (pure 3-opt) | No change |
| --- | --- | --- | --- | --- |
| 1 | 1225 | 1225 | 0 | 0 |
| 2 | 20825 | 20825 | 0 | 0 |
| 3 | 22050 | 22050 | 0 | 0 |
| 4 | 22100 | 2450 | 19600 | 50 |
| 5 | 22100 | 52 | 22048 | 0 |
| 6 | 22100 | 1323 | 20776 | 1 |
| 7 | 22100 | 1323 | 20776 | 1 |

Of the 132,500 evaluations, 49,248 yield a 2-opt move. Only $\binom{n}{2}-n = n(n-3)/2 = 1274$ distinct 2-opt tours exist for $n=52$, so each one is evaluated on average $49248/1274 \approx 38.7$ times. The remaining 83,200 evaluations yield 80,704 distinct pure 3-opt tours.

### 4.1 Cases 1 to 3 are 2-opt moves

Each of cases 1 to 3 re-adds one of the three removed edges, so only two edges change:

- case 1 re-adds $(e,f)$;
- case 2 re-adds $(a,b)$;
- case 3 re-adds $(c,d)$.

They are 2-opt moves by definition (Croes, 1958). They belong to the 3-opt neighbourhood and must still be evaluated; the waste is evaluating each of them many times.

### 4.2 Three causes of repetition

1. **Case 2 does not depend on $i$.** Its delta does not contain cut $i$, so for fixed $(j,k)$ the same move is recomputed for every $i<j$.
2. **Case 3 does not depend on $j$.** Its delta does not contain cut $j$, so it is recomputed for every $j$ strictly between $i$ and $k$.
3. **One-city segments collapse.** A 3-opt case whose $S_1$ or $S_2$ has one city collapses to a 2-opt move, because reversing one city changes nothing.

Cases 2 and 3 alone account for $(20825+22050)/132500 \approx 32\%$ of all evaluations (section 4.4 gives the closed form).

### 4.3 Multiplicity model

Name a 2-opt move canonically as $M(p,q)=\text{reverse } t[p+1..q]$, with $0 \le p < q \le n-1$, $L=q-p \ge 2$ and $(p,q)\ne(0,n-1)$, on a cyclic tour ($k_{\max}=n-1$). Let $[\cdot]$ be the Iverson bracket (1 if the condition holds, 0 otherwise). The number of exhaustive-scan evaluations that produce the same cycle is $m(p,q)$, the sum of the terms below.

| Term | Tuple and case | Condition |
| --- | --- | --- |
| $[q\le n-2]$ | case 1 at $(p,q,q)$ | - |
| $p$ | case 2 at $(i,p,q)$ | $i<p$ |
| $L-1$ | case 3 at $(p,j,q)$ | $p<j<q$ |
| $[p\ge 1]$ | case 4 at $(p-1,p,q)$ | $S_1$ is one city |
| $[q\le n-2]$ | case 4 at $(p,q,q+1)$ | $S_2$ is one city |
| $1$ | case 6 at $(p,q-1,q)$ | - |
| $1$ | case 7 at $(p,p+1,q)$ | - |
| $[L=2]$ | case 5 at $(p,p+1,p+2)$ | adjacent swap |

Boundary terms, where $i=0$ and $k=n-1$:

| Term | Tuple and case |
| --- | --- |
| $[q=n-1 \wedge 1\le p\le n-3]$ | case 6 at $(0,p,n-1)$ |
| $[p=0 \wedge 2\le q\le n-2]$ | case 7 at $(0,q,n-1)$ |
| $[(p,q)=(1,n-1)]$ | case 5 at $(0,1,n-1)$ |
| $[(p,q)=(0,n-2)]$ | case 5 at $(0,n-2,n-1)$ |

$$
m(p,q)=[q\le n-2]+p+(L-1)+[p\ge 1]+[q\le n-2]+2+[L=2]+[q=n-1 \wedge 1\le p\le n-3]+[p=0 \wedge 2\le q\le n-2]+[(p,q)=(1,n-1)]+[(p,q)=(0,n-2)]
$$

Away from both ends, $m(p,q)\approx p+L+4$: the count grows linearly with the move's position $p$ and with its length $L$. Intuitively, a 2-opt move is reached once for every free cut that degenerates to it, and the position and the length of the reversed segment supply those cuts.

Worked example: $M(5,11)$ at $n=20$ (reversal of positions $6..11$) has $m = 1+5+5+1+1+1+1 = 15$. The snippet below checks the model against enumeration at $n=20$ and $n=52$, compares the sets of arrays the scan can reach with and without the redundant cases, and lists the 15 tuples of $M(5,11)$.

```python
import sys; sys.path.insert(0, "src")
from collections import Counter
from math import comb

import numpy as np

from algorithms.strategies.local_search.three_opt import apply_three_opt_case


def scan_order(n, drop=()):
    """(i, j, k, case) in the order of anchor_best_exhaustive on a cyclic tour, minus the cases in drop."""
    for i in range(n - 2):
        for j in range(i + 1, n - 1):
            if 1 not in drop and j > i + 1:
                yield i, j, j, 1
            for k in range(j + 1, n):
                if 2 not in drop and k > j + 1:
                    yield i, j, k, 2
                if 3 not in drop and not (i == 0 and k == n - 1):
                    yield i, j, k, 3
                yield from ((i, j, k, c) for c in (4, 5, 6, 7))


def m_model(p, q, n):
    """Evaluations that yield the 2-opt move M(p, q) = reverse t[p+1..q]."""
    L = q - p
    return ((q <= n - 2) + p + (L - 1) + (p >= 1) + (q <= n - 2) + 2 + (L == 2)
            + (q == n - 1 and 1 <= p <= n - 3) + (p == 0 and 2 <= q <= n - 2)
            + ((p, q) == (1, n - 1)) + ((p, q) == (0, n - 2)))


def reachable(t, drop=()):
    return {apply_three_opt_case(t, *tup).tobytes() for tup in scan_order(len(t), drop)}


for n in (20, 52):
    t = np.arange(n, dtype=np.int32)  # city == position, so an edge is named by its position
    old = {frozenset((x, (x + 1) % n)) for x in range(n)}
    mult, total = Counter(), 0
    for tup in scan_order(n):
        total += 1
        out = apply_three_opt_case(t, *tup)
        removed = old - {frozenset(map(int, e)) for e in zip(out, np.roll(out, -1))}
        if len(removed) == 2:
            p, q = sorted(min(e) if max(e) - min(e) == 1 else max(e) for e in removed)
            mult[p, q] += 1
    n2 = sum(mult.values())
    full = reachable(t)
    print(f"n={n}: evaluations {total} ((n+1)(n-2)^2 = {(n + 1) * (n - 2) ** 2}); "
          f"{len(mult)} distinct 2-opt moves; model mismatches {sum(c != m_model(*pq, n) for pq, c in mult.items())}")
    print(f"   2-opt evaluations {n2} (closed form {2 * comb(n, 3) + 2 * (n - 2) * (n - 3) + 3 * n - 8}); "
          f"mean multiplicity {n2 / len(mult):.2f}")
    print(f"   reachable arrays {len(full)}; same set without per-triple cases 2/3: {reachable(t, (2, 3)) == full}; "
          f"without cases 1-3: {reachable(t, (1, 2, 3)) == full}")

n, t = 20, np.arange(20, dtype=np.int32)
target = t.copy()
target[6:12] = target[6:12][::-1]  # M(5, 11): reverse positions 6..11
print("n=20, M(5,11):", [tup for tup in scan_order(n) if np.array_equal(apply_three_opt_case(t, *tup), target)])
```

Expected output:

```text
n=20: evaluations 6804 ((n+1)(n-2)^2 = 6804); 170 distinct 2-opt moves; model mismatches 0
   2-opt evaluations 2944 (closed form 2944); mean multiplicity 17.32
   reachable arrays 3742; same set without per-triple cases 2/3: True; without cases 1-3: True
n=52: evaluations 132500 ((n+1)(n-2)^2 = 132500); 1274 distinct 2-opt moves; model mismatches 0
   2-opt evaluations 49248 (closed form 49248); mean multiplicity 38.66
   reachable arrays 82126; same set without per-triple cases 2/3: True; without cases 1-3: True
n=20, M(5,11): [(0, 5, 11, 2), (1, 5, 11, 2), (2, 5, 11, 2), (3, 5, 11, 2), (4, 5, 11, 2), (4, 5, 11, 4), (5, 6, 11, 3), (5, 6, 11, 7), (5, 7, 11, 3), (5, 8, 11, 3), (5, 9, 11, 3), (5, 10, 11, 3), (5, 10, 11, 6), (5, 11, 11, 1), (5, 11, 12, 4)]
```

Larger example: $M(40,70)$ at $n=100$ has $m = 1+40+29+1+1+1+1 = 74$. Snippet C confirms the value by enumeration, in about 2 s.

```python
import sys; sys.path.insert(0, "src")
import numpy as np
from algorithms.strategies.local_search.three_opt import apply_three_opt_case

n, p, q = 100, 40, 70
t = np.arange(n, dtype=np.int32)
target = t.copy()
target[p + 1 : q + 1] = target[p + 1 : q + 1][::-1]
count = 0
for i in range(0, p + 1):  # a tuple only changes positions i+1..k, so i <= p and k >= q
    for j in range(i + 1, n - 1):
        if j > i + 1 and j >= q and np.array_equal(apply_three_opt_case(t, i, j, j, 1), target):
            count += 1
        for k in range(max(j + 1, q), n):
            cases = [c for c in (2, 3) if (c == 2 and k > j + 1) or (c == 3 and not (i == 0 and k == n - 1))] + [4, 5, 6, 7]
            count += sum(np.array_equal(apply_three_opt_case(t, i, j, k, c), target) for c in cases)
print(f"n=100, M(40,70): {count} evaluations (model: 1 + 40 + 29 + 1 + 1 + 1 + 1 = 74)")
```

Expected output:

```text
n=100, M(40,70): 74 evaluations (model: 1 + 40 + 29 + 1 + 1 + 1 + 1 = 74)
```

### 4.4 Closed forms

The closed forms below were verified by enumeration at $n=20$ and $n=52$ (the snippet in section 4.3). $\binom{n}{k}$ is the binomial coefficient.

Evaluations per exhaustive pass:

$$
E(n)=(n+1)(n-2)^2,
$$

which gives 6804 at $n=20$ and 132500 at $n=52$. Per case:

$$
E_1=\binom{n-2}{2},\qquad E_2=\binom{n}{3}-\binom{n-1}{2},\qquad E_3=\binom{n}{3}-(n-2),\qquad E_4=E_5=E_6=E_7=\binom{n}{3}.
$$

Evaluations that yield a 2-opt move:

$$
N_2(n)=2\binom{n}{3}+2(n-2)(n-3)+3n-8,
$$

which gives 2944, 49248 and 342704 at $n=20$, $52$ and $100$.

Distinct 2-opt moves: $n(n-3)/2$, which gives 170, 1274 and 4850 at $n=20$, $52$ and $100$.

Mean multiplicity $N_2/(n(n-3)/2)$ is 17.32 at $n=20$, 38.66 at $n=52$ and 70.66 at $n=100$. Asymptotically it is $2n/3+O(1)$.

Share of cases 2 and 3 in all evaluations, $(E_2+E_3)/E(n)$: 32.4% at $n=52$, 32.8% at $n=100$ and 33.1% at $n=200$, tending to $1/3$.

### 4.5 What can be removed

The per-triple evaluations of cases 2 and 3 can be removed without losing any move: the set of arrays the scan can reach is identical with and without them (3742 arrays at $n=20$, 82126 at $n=52$; snippet in section 4.3).

Case 1 must stay. It runs once per pair, an $O(n^2)$ total that is negligible next to the $O(n^3)$ triple loop. In candidate mode it is the only source of 2-opt moves, because cases 2 and 3 are not evaluated there (section 3.2).

After the removal, each 2-opt move is still evaluated about 5 times (case 1 plus the one-city cases 4, 6 and 7), an $O(n^2)$ total. Even with cases 1 to 3 all disabled the set is unchanged (same snippet), because case 6 at $(p,q-1,q)$ and case 7 at $(p,p+1,q)$ exist for every move $M(p,q)$.

Excluding one-city segments from cases 4, 6 and 7 would save only $O(n^2)$ evaluations and add branches to the inner loop. That was not measured, so it is recorded as not pursued, not as slower.

## 5. Cost: where the time goes

These numbers come from a scratch probe that compiled copies of the five kernel files with a patched `three_opt_common.cuh`. The repository's `src/` was not modified. There is no snippet for this section because the probe is not committed.

**Setup.** A random EUC_2D instance with $n=200$ (uniform coordinates in $[0,1000)^2$, TSPLIB `nint` distances), 64 random tours, and `LocalSearchGPUTourThreeOpt(mode="batch", candidate_k=None, max_iterations=3)` on a GTX 1050 (Pascal, compute capability 6.1). The reported time is the median of 5 runs after one warm-up. Measured on 2026-12-01.

| Variant | Description | Time (ms) | Ratio |
| --- | --- | --- | --- |
| `base` | Current header | 521.7 | 1.000 |
| `skip23` | Per-triple case-2 and case-3 evaluations removed | 379.2 | 0.727 |
| `open_sel` | Open-path "virtual f" selection (section 8), behind a runtime flag that is always false for these closed tours | 528.4 | 1.013 |

- `skip23` at convergence (n=100, 64 tours, 300 passes, same instance and tours as before): all 64 final costs equal the baseline, and 57 of 64 tours are bit-identical. The seven differences are:
  - 5 tours hold the same cycle, with the array written backwards from $t_0$ (a *mirrored* array);
  - 2 tours end in different cycles with equal final cost, caused by exact ties between two different moves: tour 16 at pass 54, where the full scan applied a 2-opt move and the reduced scan a pure 3-opt move, both with delta $-35$; and tour 33 at pass 64, where a 2-opt and a 3-opt move both have delta $-8$.
- `open_sel`: 64 of 64 tours are bit-identical. The overhead is 1.3%.

**Mechanism of the mirror.** The steps below produce the mirrored array in the reduced scan. Snippet M reproduces them with the production helpers.

- Write the move as case 2 at $(0,m,n-1)$: a 2-opt that reverses $t[m+1..n-1]$ and therefore cuts the closing edge $t_{n-1}\to t_0$. With $i=0$ and $k=n-1$, $a=f=t_0$, so the cycle is $t_0$ followed by $S_1$ and $S_2$.
- Case 6 writes $[t_0, S_2, S_1']$. Read backwards from $t_0$, that is $[t_0, S_1, S_2']$, which is the array of case 2.
- The full scan meets case 2 first at the same $(i,j,k)$, because case 2 precedes case 6 in the case order and the strict `<` keeps the first.
- The reduced scan has no per-triple case 2. For $m\ge 2$ it reaches the canonical array only at anchors $m-1$ and $m$, while case 6 sits at anchor 0, and the block election picks the smallest thread among equal deltas. Anchors are strided over the block (`i = tid, tid + B, ...`), so the cross-anchor order is `(i mod B, i)`; anchor 0 belongs to thread 0, which wins every tie, so case 6 at anchor 0 wins for every $n$. At $m=1$, case 4 at $(0,1,n-1)$ produces the canonical array at anchor 0 before case 6, so the array does not change. With a free start (section 8, Task 18.12), anchors begin at -1, so the cross-anchor order is `((i + 1) mod B, i)`.

Snippet M (CPU, $n=12$):

```python
import sys; sys.path.insert(0, "src")
import numpy as np
from algorithms.strategies.local_search.three_opt import apply_three_opt_case, three_opt_delta

n, m = 12, 5
t = np.arange(n, dtype=np.int32)
xy = np.random.default_rng(0).random((n, 2)) * 100
D = np.rint(np.linalg.norm(xy[:, None] - xy[None], axis=2)).astype(np.int64)
a2 = apply_three_opt_case(t, 0, m, n - 1, 2)
a6 = apply_three_opt_case(t, 0, m, n - 1, 6)
print("case 2 at (0, 5, 11):", a2.tolist())
print("case 6 at (0, 5, 11):", a6.tolist())
print("case 6 == case 2 read backwards from t[0]:", np.array_equal(a6, np.r_[a2[:1], a2[1:][::-1]]))
print("deltas:", three_opt_delta(t, D, 0, m, n - 1, 2), three_opt_delta(t, D, 0, m, n - 1, 6))
# case 1 cannot reach this array: its sentinel needs j <= n - 2
hits = [(i, j, k, c) for i in range(n - 2) for j in range(i + 1, n - 1) for k in range(j + 1, n) for c in (4, 5, 6, 7)
        if np.array_equal(apply_three_opt_case(t, i, j, k, c), a2)]
print("without per-triple cases 2 and 3, the case-2 array is reached only at:", hits)
```

Expected output:

```text
case 2 at (0, 5, 11): [0, 1, 2, 3, 4, 5, 11, 10, 9, 8, 7, 6]
case 6 at (0, 5, 11): [0, 6, 7, 8, 9, 10, 11, 5, 4, 3, 2, 1]
case 6 == case 2 read backwards from t[0]: True
deltas: 55 55
without per-triple cases 2 and 3, the case-2 array is reached only at: [(4, 5, 11, 4), (5, 6, 11, 7), (5, 10, 11, 6)]
```

Traced example: tour 8, pass 47. The two removed edges sit at positions 17 and 99 (99 is the closing edge $t_{n-1}\to t_0$). The full scan picked $(i,j,k,\text{case})=(0,17,99,2)$ and the reduced scan picked $(0,17,99,6)$: the same cycle with the same cost.

Equal final costs on 64 of 64 tours hold for this sample, not in general: after a tie, the two searches can end in local optima of different cost.

**Why a three-edge case is not expensive.** For each triple, the scan:

1. loads three removed-edge costs from `edge_buf`, which is computed once per pass;
2. needs the nine distinct new-edge distances. The GPU code issues 11 `dist` calls, because $d(d,f)$ and $d(b,f)$ are each requested by two cases;
3. makes six comparisons.

A three-edge case costs one addition more than a two-edge case. Applying the chosen move happens once per pass, as described in section 2.3, so it is negligible next to the $O(n^3)$ scan.

**Attribution of the 0.727 ratio.** At $n=200$ the per-triple cases 2 and 3 are 33.1% of the evaluations, yet the measured time fell by only 27.3%. The removed evaluations share loads with the cases that stay ($d(d,f)$ and $d(b,f)$ are also used by cases 4 and 6), which fits the smaller saving. This attribution was not profiled.

**The 0.727 ratio is not applied.** Decided: both scans will be kept, selected by `skip_redundant_two_opt_cases: bool = False`. The default keeps the full scan, which reproduces the frozen experiment results in [results/](../../benchmark_scripts/experiments-and-examples/experiment-comparing-3opt-and-2opt/results/) bit for bit; `True` selects the reduced scan, which does not, because of mirrored arrays and ties. Both scans are implemented (Task 18.9). The GPU compiles one kernel per flag value (`-DTHREE_OPT_SKIP_TWO_OPT_CASES`), so the default path is unchanged (527 ms before and after at $n = 200$), and the measured ratio is 0.718, consistent with the 0.727 probe above.

> [!NOTE]
> The ratio is a measured speedup of one kernel configuration on one GPU. Pascal has no tensor cores and a small number of SMs; the ratio on other hardware is not known.

## 6. Why mutation testing cannot see cases 1 to 3

A **mutation test** deliberately breaks the code (for example, it disables one case) and checks that at least one test fails. A mutant that no test kills is evidence of a gap in the tests.

The batch 2 mutation run was done on the CPU class with [test_unit_three_opt_cpu.py](../../tests/algorithms/strategies/local_search/test_unit_three_opt_cpu.py), which has 33 tests:

| Mutant | Tests that fail |
| --- | --- |
| Case 4 disabled | 5 |
| Case 5 disabled | 4 |
| Case 6 disabled | 5 |
| Case 7 disabled | 5 |
| Cases 1, 2 and 3 disabled together | 0 |

The outcome tests compare costs or deltas, never the produced array:

- [test_unit_three_opt_cpu.py::test_one_pass_realises_the_brute_force_steepest_move](../../tests/algorithms/strategies/local_search/test_unit_three_opt_cpu.py) asserts that the pass cost equals the cost plus the oracle's best delta;
- [test_unit_three_opt_cpu.py::test_candidate_neighbourhood_is_a_subset_of_the_exhaustive_one](../../tests/algorithms/strategies/local_search/test_unit_three_opt_cpu.py) asserts that exhaustive cost $\le$ candidate cost $\le$ input cost.

The number of distinct reachable arrays is the same with and without cases 1 to 3 (section 4.5; with cases 1 to 3 disabled together, the one-city cases 4, 6 and 7 cover every 2-opt move). So the best delta of every pass is the same, and a cost-based test cannot fail by construction. This is a property of the neighbourhood, not a defect of those tests.

To see the change, a test must compare the produced array with a reference that walks the documented scan order: lowest $(j,k,\text{case})$ within an anchor, with strict `<`. Across anchors, the CPU takes the smallest anchor and the GPU the order `(i mod B, i)` (smallest thread first, section 5), or `((i + 1) mod B, i)` with a free start, where anchors begin at -1 (Task 18.12); the two coincide when every thread owns at most one anchor, and CPU/GPU parity is by cost.

- A planted case separates the scans: a tour whose best move is a 2-opt cutting the closing edge with $p \ge 2$. The full scan returns the canonical array; the reduced scan returns the mirrored one.
- This is a test design, not an existing test.

The formulas of cases 1 to 3 are still protected. [test_unit_three_opt_cpu.py::test_scalar_delta_matches_recomputed_cost_for_every_case](../../tests/algorithms/strategies/local_search/test_unit_three_opt_cpu.py) compares each formula with the cost recomputed from scratch (section 2.3).

> [!WARNING]
> Not measured: in candidate mode, case 1 is the main source of 2-opt moves. Whether the current tests detect disabling case 1 in candidate mode was not measured, so this note makes no claim about it.

## 7. Problem types and topology

`[route_helpers.py::resolve_route_topology](../../src/utils/route_helpers.py)` returns `(has_depot_endpoints, is_cyclic, fixed_start)` from the problem context ([problem_context.py::ProblemContext](../../src/protocols/problem_context.py)):

| Field | Meaning |
| --- | --- |
| `is_closed` | A depot-bounded route $[0,\ldots,0]$. Decided: renamed to `has_depot_endpoints` (section 8.4); implemented in Task 18.10 (`has_depot_endpoints`). |
| `is_cyclic` | `return_to_depot` on a route without depot endpoints, that is, the tour returns to its start. |
| `fixed_start` | `True` for depot-bounded routes, cycles and open VRP routes, where the depot comes first. Only an open TSP path has a free head. |

**Supported and rejected types.** The valid problem types are defined in [problem.py::VALID_PROBLEM_TYPES](../../src/data_models/problem.py) as {TSP, ATSP, CVRP, OVRP, DCVRP}.

| Case | Status | Reason |
| --- | --- | --- |
| Symmetric cyclic tours (TSP) | Supported | The deltas of section 2.2 are exact. |
| Depot-bounded routes | Supported | No wrap-around edge; $k_{\max}=n-2$. |
| Open paths (`return_to_depot=False`: OVRP routes, open TSP) | Rejected with `ValueError` | The cyclic formulas would remove an edge that does not exist (section 8). |
| HCP | Not a problem type | `Problem(problem_type="HCP")` raises `ValueError`. In TSPLIB95 (Reinelt, 1991) HCP is a cycle problem on a graph. Decided: support through the reduction to a symmetric TSP with 0/1 costs (cost 0 means a Hamiltonian cycle was found); the kernels do not change. Not implemented yet. |
| HPP (LKH) | Not a problem type | LKH's HPP is a graph problem (path analogue of HCP); the weighted open path is discussed in section 8. |
| ATSP | Accepted without a guard today | The deltas assume symmetry, as described below. Decided: directed deltas in separate `Asymmetric` classes, and the symmetric classes will reject ATSP (not implemented yet). |

**Why symmetry matters.** The deltas assume $d(u,v)=d(v,u)$ (see the docstring of [three_opt.py::three_opt_delta](../../src/algorithms/strategies/local_search/three_opt.py)). Reversing a segment flips every arc inside it. On an asymmetric matrix the cost of that segment changes too, and the formula does not account for it. The snippet below shows the effect on a random 12-city instance.

```python
import sys; sys.path.insert(0, "src")
import numpy as np
from algorithms.strategies.local_search.three_opt import apply_three_opt_case, three_opt_delta
rng = np.random.default_rng(0); n = 12
D = rng.integers(1, 100, (n, n)).astype(np.int32); np.fill_diagonal(D, 0)
t = rng.permutation(n).astype(np.int32)
directed = lambda tour: int(D[tour, np.roll(tour, -1)].sum())
print("formula", three_opt_delta(t, D, 1, 4, 8, 4), "| real", directed(apply_three_opt_case(t, 1, 4, 8, 4)) - directed(t))
```

Expected output:

```text
formula -49 | real -31
```

The formula reports an improvement of 49, but the real directed cost changes by only 31. On a real ATSP instance the search can therefore accept a move that worsens the true cost, or stop before a true local optimum. Neither the 3-opt nor the 2-opt class rejects an ATSP context; no guard exists in [src/algorithms/strategies/local_search/](../../src/algorithms/strategies/local_search/). A 12-city ATSP run went from directed cost 703 to 225 without any error, which shows that the failure is silent.

> [!WARNING]
> The naming guide reserves the `Asymmetric` qualifier for directed variants. Decided: directed deltas go into separate `...TourTwoOptAsymmetric` and `...TourThreeOptAsymmetric` classes (CPU and GPU), and the symmetric classes will raise `ValueError` on an asymmetric instance. Not implemented yet (section 9).

## 8. Open paths: why they are rejected and how the restriction could be lifted

Implemented in Task 18.12. The virtual edge of §8.3 is now the code path: the 3-opt `Tour` classes accept open paths with a fixed or a free start. The GPU compiles one specialisation per topology with `-DTHREE_OPT_OPEN_PATH` (0: cycle or depot-bounded route; 1: fixed start; 2: free start). The SASS of the cycle specialisation is identical to the previous build (md5 equal on the three kernels), and the timing ratio at $n = 200$ is about 1.00 (64 tours, batch mode, 3 passes, median of 5). On the A–E line the cost goes from 7 to 4 with a free start and from 7 to 5 with a fixed start at B. The skip-flag enumeration gives equal sets of reachable arrays with and without the flag, for both starts, at $n = 12$ to $20$. Candidate mode falls back to the exhaustive scan on open paths, because `candidate_lists_admissible` returns `False`.

### 8.1 Why they are rejected

On an open path, the last cut uses $f=t_{(k+1)\bmod n}$, so with $k=n-1$ it removes the edge $(t_{n-1},t_0)$. That edge does not exist on a path. Silently optimising the cycle cost would therefore report a wrong value, so the classes reject open paths with `ValueError` in [three_opt.py::three_opt_topology](../../src/algorithms/strategies/local_search/three_opt.py) and [three_opt_gpu.py::LocalSearchGPUTourThreeOpt._launch_geometry](../../src/algorithms/strategies/local_search/three_opt_gpu.py).

The counterexample is five cities on a line at $x=0,\ldots,4$, named A to E. The cyclic 3-opt stops at the tour BCDEA. Read as a path, BCDEA costs 7. Read as a cycle it costs 8, which is the minimum any cycle on a line can cost, so no cyclic move improves it. The open optimum is 4 (EDCBA). The cyclic search is stuck at a point that is far from the open optimum.

### 8.2 Virtual-city reduction

An open path on $n$ cities is a cycle on $n+1$ cities, where the extra **virtual city** $v$ is at distance 0 from every other city. Two variants exist:

- **Free start:** $v$ is fixed at position 0 and every cut is allowed. The path that results is the cycle minus $v$.
- **Fixed start (depot first):** the edge $(v,t_0)$ is never cut.

LKH handles its HPP (Hamiltonian Path Problem) type by adding one extra node. The facts below come from the LKH-3.0.8 file `SRC/ReadProblem.c` (Helsgaun, LKH-3.0.8 source code), read through the copy vendored in the [elkai](https://github.com/fikisipi/elkai) package at `LKH-3.0.8/SRC/ReadProblem.c`:

- `CreateNodes` increments `Dimension` when `ProblemType == HPP`.
- When the cost matrix is built, every entry between the extra node (`Id > Dim`) and the other nodes is set to 0.
- No endpoint is fixed for HPP, so both ends of the path are free.
- The type list defines "HPP: Hamiltonian path problem data (not available in TSPLIB)" next to "HCP: Hamiltonian cycle problem data".
- HCP and HPP are exempt from the `EDGE_WEIGHT_TYPE` requirement and force `MaxCandidates = 0`, so candidate edges come from the graph's edge data.

LKH's HPP is therefore the path analogue of the graph problem HCP. The weighted open path with free ends (the open TSP of section 7) uses the same reduction but is a different problem. Decided first as its own type `OTSP`, then revised on 2026-12-01: the open path stays `TSP`/`ATSP` with `return_to_depot=False`, because the flag composes with symmetric and asymmetric, and the runner already leaves the gap undefined when `return_to_depot` comes in the config (`DP17-10`); Task 18.11 adds the tests.

The snippet runs the unchanged production helpers on the five-city line:

```python
import sys; sys.path.insert(0, "src")
import numpy as np
from algorithms.strategies.local_search.three_opt import apply_three_opt_case, three_opt_delta

x = np.arange(5)  # A=0, B=1, C=2, D=3, E=4 on a line
dist = np.abs(x[:, None] - x[None, :]).astype(np.int64)
V = 5
dist_v = np.zeros((6, 6), dtype=np.int64)
dist_v[:5, :5] = dist  # the virtual city is at distance 0 from everyone


def steepest(tour: np.ndarray, d: np.ndarray, first_anchor: int) -> np.ndarray:
    """Plain cyclic best-improvement 3-opt using the production delta/apply helpers."""
    n = len(tour)
    while True:
        best = (0, None)
        for i in range(first_anchor, n - 2):
            for j in range(i + 1, n - 1):
                for k in range(j + 1, n):
                    for case in range(1, 8):
                        delta = three_opt_delta(tour, d, i, j, k, case)
                        if delta < best[0]:
                            best = (delta, (i, j, k, case))
        if best[1] is None:
            return tour
        tour = apply_three_opt_case(tour, *best[1])


def path_cost(p: np.ndarray) -> int:
    return int(sum(dist[a, b] for a, b in zip(p[:-1], p[1:], strict=True)))


names = np.array(list("ABCDE"))
start = np.array([1, 2, 3, 4, 0])  # B C D E A
plain = steepest(start.copy(), dist, 0)
print(f"cyclic 3-opt on the bare path : {''.join(names[plain])}  path cost {path_cost(plain)}")
free = steepest(np.r_[V, start], dist_v, 0)[1:]  # V never moves: segments start at i + 1 >= 1
print(f"virtual city, free start      : {''.join(names[free])}  path cost {path_cost(free)}")
fixed = steepest(np.r_[V, start], dist_v, 1)[1:]  # never cut edge (V, B): B stays first
print(f"virtual city, start fixed at B: {''.join(names[fixed])}  path cost {path_cost(fixed)}")
```

Expected output:

```text
cyclic 3-opt on the bare path : BCDEA  path cost 7
virtual city, free start      : EDCBA  path cost 4
virtual city, start fixed at B: BACDE  path cost 5
```

The fixed-start result is the optimum among paths that begin at B. The free-start result reaches the global open optimum.

### 8.3 Virtual-edge formulation

The virtual-city reduction is correct but needs an extra city in the arrays. The alternative keeps the arrays as they are and leaves $v$ implicit:

- When $k=n-1$ on an open path, every distance to $f$ is 0, including $d(e,f)$.
- A free start needs one extra anchor $i=-1$ whose $a$ is virtual. This adds $\binom{n}{2}$ triples to the $\binom{n}{3}$ already present, so the number of evaluations grows by the factor

$$
\frac{\binom{n}{2}}{\binom{n}{3}}=\frac{3}{n-2}.
$$

This is a count of evaluations, not a timing.

- The scan already branches on a runtime topology flag, `has_depot_endpoints`, which sets $k_{\max}$, `edge_limit` and the case-3 guard in `three_opt_scan_exhaustive_at` and `three_opt_scan_neighborhood`. An "open" value would be a third setting.
- The overhead of the current flag on closed tours was measured at 1.013 (section 5).
- Two specialisations compiled from one template, behind two entry points, would leave the closed path's machine code unchanged by construction.

The virtual-city reduction over the unchanged cyclic code is an independent **test oracle** for the virtual-edge implementation: the two must agree on every open instance, and closed-tour results must stay bit-identical.

### 8.4 Naming

The guide [guide-strategy-and-operator-naming.md](guide-strategy-and-operator-naming.md) gives an unqualified `Tour` operator the meaning "closed cycle or open path". Since Task 18.12 the 3-opt `Tour` classes accept open paths and use the unqualified names `LocalSearchCPUTourThreeOpt` / `LocalSearchGPUTourThreeOpt`. They carried the `Closed` qualifier between Tasks 18.10 and 18.12, because they rejected open paths. Capability metadata (`ClassVar`) is a separate design point in the guide.

> [!WARNING]
> Resolved in Task 18.10: the terminology collision no longer exists. The field that meant "depot-bounded route" (array layout $[0,\ldots,0]$) is now `has_depot_endpoints`, and the guide's `Closed` qualifier is topological. A cyclic TSP tour is `Closed` for the guide with `has_depot_endpoints=False`.
>
> Decided: the code field `is_closed` was renamed `has_depot_endpoints`, and the guide's `Closed`/`Open` qualifiers are defined by topology: `Closed` means the route returns to its start (TSP, ATSP, CVRP, DCVRP) and `Open` means it does not (`TSP` or `ATSP` with `return_to_depot=False`, and OVRP). Since Task 18.10, the 3-opt `Tour` classes use `Closed` (`LocalSearchCPUTourThreeOptClosed`, `LocalSearchGPUTourThreeOptClosed`); no class uses `Open` yet. Because these classes reject open paths, they were renamed with the `Closed` qualifier, and they return to the unqualified names once Task 18.12 accepts open paths. Implemented in Task 18.10: the field is `has_depot_endpoints`, and the 3-opt classes are `LocalSearchCPUTourThreeOptClosed` and `LocalSearchGPUTourThreeOptClosed` until open paths are accepted (Task 18.12). Task 18.12 accepted them, and the classes are back to `LocalSearchCPUTourThreeOpt` and `LocalSearchGPUTourThreeOpt`.

## 9. Open decisions

> [!IMPORTANT]
> This is the current status. Items 1, 2 and 4 are implemented (Tasks 18.12, 18.9 and 18.10); the others are not. The corresponding tasks will be registered in [plan-three-opt-and-cohort-integrity.plan.md](../../documents_tcc/plan/plan-three-opt-and-cohort-integrity.plan.md).
>
> 1. **Open paths** (section 8). *Decided, implemented in Task 18.12:* the virtual-edge formulation with fixed and free start (section 8.3), with the virtual-city reduction as test oracle; closed tours stay bit-identical. The weighted open path stays open TSP (`TSP`/`ATSP` with `return_to_depot=False`); the `OTSP` type was abandoned on 2026-12-01 (`DP18-7` revised, see section 8.2). LKH's HPP is the graph problem.
> 2. **Cases 2 and 3** (section 5). *Decided:* implement both scans, selected by `skip_redundant_two_opt_cases: bool = False`; the default keeps the full scan. Implemented in Task 18.9; measured ratio 0.718 at $n = 200$.
> 3. **ATSP** (section 7). *Decided:* directed deltas in separate `...TourTwoOptAsymmetric` and `...TourThreeOptAsymmetric` classes (CPU and GPU); the symmetric classes reject asymmetric instances.
> 4. **Naming** (section 8.4). *Decided:* rename `is_closed` to `has_depot_endpoints`, and define the `Closed`/`Open` qualifiers by topology; the 3-opt `Tour` classes carry `Closed` until they accept open paths.
> 5. **HCP** (section 7). *Decided:* support through the reduction to a symmetric TSP with 0/1 costs, after the VRP intra-route 3-opt; the symmetric 2-opt and 3-opt kernels run unchanged on the 0/1 matrix.

## 10. References

- Croes, G. A. (1958). A method for solving traveling-salesman problems. *Operations Research*, 6(6), 791–812.
- Lin, S. (1965). Computer solutions of the traveling salesman problem. *Bell System Technical Journal*, 44(10), 2245–2269.
- Lin, S., & Kernighan, B. W. (1973). An effective heuristic algorithm for the traveling-salesman problem. *Operations Research*, 21(2), 498–516.
- Bentley, J. J. (1992). Fast algorithms for geometric traveling salesman problems. *ORSA Journal on Computing*, 4(4), 387–411.
- Johnson, D. S., & McGeoch, L. A. (1997). The traveling salesman problem: A case study in local optimization. In E. H. L. Aarts & J. K. Lenstra (Eds.), *Local Search in Combinatorial Optimization* (pp. 215–310). Wiley.
- Reinelt, G. (1991). TSPLIB: A traveling salesman problem library. *ORSA Journal on Computing*, 3(4), 376–384. See also the TSPLIB95 documentation for the HCP and ATSP formats.
- Rocki, K., & Suda, R. (2012). Accelerating 2-opt and 3-opt local search using GPU in the travelling salesman problem. *IEEE HPCS*, 489–495.
- Rocki, K., & Suda, R. (2013). Accelerating 2-opt and 3-opt local search using GPU in the travelling salesman problem. *SIAM Conference on Computational Science and Engineering*.
- Helsgaun, K. (2017). An extension of the Lin-Kernighan-Helsgaun TSP solver for constrained traveling salesman and vehicle routing problems. Technical report, Roskilde University. LKH-3 overview: <http://webhotel4.ruc.dk/~keld/research/LKH-3/> (lists HPP among the types inherited from LKH-2).
- Helsgaun, K. LKH-3.0.8 source code, `SRC/ReadProblem.c`. Read through the copy vendored in the [elkai](https://github.com/fikisipi/elkai) package at `LKH-3.0.8/SRC/ReadProblem.c`.
