"""
Non-intrusive strategy and phase timing instrumentation.

Provides `@time_strategy` and `PhaseTimer` for recording per-phase execution
durations in milliseconds. Both default to `time.perf_counter()`, which measures the
host-side cost including kernel dispatch; CUDA hardware events (`cp.cuda.Event`) are
only used when the caller asks for them explicitly (`DP11-22`).
"""

from __future__ import annotations

import functools
import time
from collections import defaultdict
from typing import TYPE_CHECKING, Any

from protocols.backend import cupy_backend, gpu_available

if TYPE_CHECKING:
  from collections.abc import Callable


def _timed_call[**P, R](cp: Any, func: Callable[P, R], *args: P.args, **kwargs: P.kwargs) -> tuple[R, float]:
  """Call `func(*args, **kwargs)` exactly once and return `(result, elapsed_ms)`.

  `cp` is the CuPy backend when the caller opted into device events, else `None`.
  The host clock (`time.perf_counter`) is used only when no device clock is
  requested or when *arming* the event pair fails - that is, when
  `cp.cuda.Event()` or `start_evt.record()` raises before `func` ever runs.
  Once the events are armed, `func`, `end_evt.record()` and
  `end_evt.synchronize()` are outside any `try`, so an exception propagates
  immediately instead of replaying `func` on the CPU (`BUG-51` / `DP12-27`).
  """
  events: tuple[Any, Any, Any] | None = None
  if cp is not None:
    try:
      start_evt = cp.cuda.Event()
      end_evt = cp.cuda.Event()
      start_evt.record()
      events = (cp, start_evt, end_evt)
    except Exception:
      events = None

  if events is None or cp is None:
    t0: float = time.perf_counter()
    result: R = func(*args, **kwargs)
    return result, (time.perf_counter() - t0) * 1000.0

  armed_cp, armed_start, armed_end = events
  result = func(*args, **kwargs)
  armed_end.record()
  armed_end.synchronize()
  return result, float(armed_cp.cuda.get_elapsed_time(armed_start, armed_end))


class PhaseTimer:
  """Accumulates per-phase execution times (in milliseconds) across generations."""

  def __init__(self, enabled: bool = True, use_cuda_events: bool = False) -> None:
    """
    Initialize phase timer.

    Args:
        enabled: Whether timing measurements are active.
        use_cuda_events: Whether to synchronize and measure with CUDA events.
    """
    self.enabled = enabled
    self.use_cuda_events = use_cuda_events and gpu_available()
    self._totals_ms: dict[str, float] = defaultdict(float)
    self._counts: dict[str, int] = defaultdict(int)

  def record(self, phase_name: str, elapsed_ms: float) -> None:
    """Record a single phase execution duration in milliseconds."""
    if not self.enabled:
      return
    self._totals_ms[phase_name] += elapsed_ms
    self._counts[phase_name] += 1

  def measure[**P, R](self, phase_name: str, func: Callable[P, R], *args: P.args, **kwargs: P.kwargs) -> R:
    """Execute `func(*args, **kwargs)` and record its duration under `phase_name`."""
    if not self.enabled:
      return func(*args, **kwargs)

    cp = cupy_backend() if self.use_cuda_events else None
    result, elapsed_ms = _timed_call(cp, func, *args, **kwargs)

    self.record(phase_name, elapsed_ms)
    return result

  def summary(self) -> dict[str, dict[str, float | int]]:
    """Return summary dictionary with total_ms, calls, and mean_ms per phase."""
    out: dict[str, dict[str, float | int]] = {}
    for phase, total_ms in self._totals_ms.items():
      calls: int = self._counts[phase]
      out[phase] = {
        "total_ms": total_ms,
        "calls": calls,
        "mean_ms": total_ms / calls if calls > 0 else 0.0,
      }
    return out

  def reset(self) -> None:
    """Clear all recorded phase timings."""
    self._totals_ms.clear()
    self._counts.clear()


def time_strategy[**P, R](func: Callable[P, R]) -> Callable[P, R]:
  """
  Decorator for strategy methods that measures execution time.

  Stores the last execution duration (in ms) on `self.last_elapsed_ms` and
  accumulates total time on `self.total_elapsed_ms` when `self` is a strategy
  instance.

  The default path only reads `time.perf_counter()`, so a GPU strategy returns to the
  host as soon as its kernels are *enqueued*: a `cp.cuda.Event` pair ending in
  `end_evt.synchronize()` on every call imposed five to six hidden host-device
  barriers per generation, cancelling the asynchronous pipeline that `DP10-18`,
  `SWAP-A`, `EVAL-A`, `SEL-A` and `INV-A` were built for (`BUG-26`). Device-accurate
  timing stays available but is opt-in: a strategy exposes `use_gpu_events = True`,
  and `PhaseTimer(use_cuda_events=True)` keeps the barrier-and-event path for callers
  that need a device clock.
  """

  @functools.wraps(func)
  def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
    self_obj: Any = args[0] if args else None
    cp = cupy_backend() if getattr(self_obj, "use_gpu_events", False) else None

    result, elapsed_ms = _timed_call(cp, func, *args, **kwargs)

    if self_obj is not None and hasattr(self_obj, "__dict__"):
      self_obj.last_elapsed_ms = elapsed_ms
      self_obj.total_elapsed_ms = getattr(self_obj, "total_elapsed_ms", 0.0) + elapsed_ms
      self_obj.call_count = getattr(self_obj, "call_count", 0) + 1

    return result

  return wrapper
