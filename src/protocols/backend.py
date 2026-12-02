"""Backend type protocol for NumPy/CuPy compatibility."""

import importlib.util
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from data_models.exceptions import GPUUnavailableError

#: Array type shared by the numpy and cupy backends. numpy is the typed side of
#: the pair (cupy ships no `py.typed`), so it is what callers are annotated
#: against and what they receive.
type Array = NDArray[Any]

#: A CuPy array. Deliberately `Any`: CuPy has no usable type information, so the
#: only honest spelling is "unchecked". Naming it keeps `-> np.ndarray` out of
#: the GPU accessors (a false claim) and gives one place to change when CuPy is
#: typed.
type CupyArray = Any


class RawKernel(Protocol):
  """Structural protocol for a compiled CuPy ``RawKernel`` callable."""

  def __call__(
    self,
    grid: tuple[int, ...],
    block: tuple[int, ...],
    args: tuple[Any, ...],
    *,
    shared_mem: int = 0,
  ) -> None:
    """Launch the compiled CUDA kernel with the given grid, block, and arguments."""
    ...


class BackendModule(Protocol):
  """Protocol for array backend modules (numpy or cupy).

  Defines the common array operations across NumPy and CuPy used by
  the modular solver without generic type parameter explosion::

      def build(xp: BackendModule = np) -> Array: ...

  Only members that exist on both backends are declared. Reductions that may
  return either an array or a scalar (`sum`, `min`, `max`, `argmin`, `argmax`)
  stay `Any` on purpose: their true return type depends on the arguments.
  """

  # --- constants and dtype aliases -----------------------------------------
  # Declared as read-only properties: a plain attribute declaration in a
  # protocol is writable, and a module attribute cannot satisfy that.
  @property
  def newaxis(self) -> None:
    """Axis-insertion constant."""
    ...

  @property
  def ndarray(self) -> type[Array]:
    """Array class of the backend."""
    ...

  @property
  def int32(self) -> type[np.int32]:
    """32-bit integer dtype (numpy's, re-exported by cupy)."""
    ...

  @property
  def int64(self) -> type[np.int64]:
    """64-bit integer dtype (numpy's, re-exported by cupy)."""
    ...

  @property
  def float64(self) -> type[np.float64]:
    """64-bit float dtype (numpy's, re-exported by cupy)."""
    ...

  @property
  def random(self) -> Any:
    """Random number generation module."""
    ...

  # --- constructors --------------------------------------------------------
  def array(self, *args: Any, **kwargs: Any) -> Array:
    """Create an array."""
    ...

  def asarray(self, *args: Any, **kwargs: Any) -> Array:
    """Convert to array."""
    ...

  def zeros(self, *args: Any, **kwargs: Any) -> Array:
    """Create array of zeros."""
    ...

  def ones(self, *args: Any, **kwargs: Any) -> Array:
    """Create array of ones."""
    ...

  def empty(self, *args: Any, **kwargs: Any) -> Array:
    """Create empty array."""
    ...

  def arange(self, *args: Any, **kwargs: Any) -> Array:
    """Create range array."""
    ...

  def vstack(self, *args: Any, **kwargs: Any) -> Array:
    """Stack arrays vertically."""
    ...

  def concatenate(self, *args: Any, **kwargs: Any) -> Array:
    """Join arrays along an existing axis."""
    ...

  def where(self, *args: Any, **kwargs: Any) -> Array:
    """Return elements chosen from two arrays by a condition."""
    ...

  def clip(self, *args: Any, **kwargs: Any) -> Array:
    """Limit values to an interval."""
    ...

  def argsort(self, *args: Any, **kwargs: Any) -> Array:
    """Return indices that would sort an array."""
    ...

  def argpartition(self, *args: Any, **kwargs: Any) -> Array:
    """Return indices that partially sort an array (``k``-th smallest in place)."""
    ...

  def lexsort(self, *args: Any, **kwargs: Any) -> Array:
    """Return indices that sort by multiple keys (last key is primary)."""
    ...

  # --- element-wise math ---------------------------------------------------
  def abs(self, *args: Any, **kwargs: Any) -> Array:
    """Absolute value."""
    ...

  def ceil(self, *args: Any, **kwargs: Any) -> Array:
    """Ceiling."""
    ...

  def cos(self, *args: Any, **kwargs: Any) -> Array:
    """Cosine."""
    ...

  def sin(self, *args: Any, **kwargs: Any) -> Array:
    """Sine."""
    ...

  def arccos(self, *args: Any, **kwargs: Any) -> Array:
    """Inverse cosine."""
    ...

  def exp(self, *args: Any, **kwargs: Any) -> Array:
    """Exponential."""
    ...

  def sqrt(self, *args: Any, **kwargs: Any) -> Array:
    """Square root."""
    ...

  def trunc(self, *args: Any, **kwargs: Any) -> Array:
    """Truncate toward zero."""
    ...

  def minimum(self, *args: Any, **kwargs: Any) -> Array:
    """Element-wise minimum of two arrays."""
    ...

  def maximum(self, *args: Any, **kwargs: Any) -> Array:
    """Element-wise maximum of two arrays."""
    ...

  # --- in-place / scalar-returning -----------------------------------------
  def fill_diagonal(self, *args: Any, **kwargs: Any) -> None:
    """Fill the main diagonal of a 2-D array in place."""
    ...

  @property
  def sum(self) -> Any:
    """Sum array elements (scalar or array depending on arguments)."""
    ...

  @property
  def min(self) -> Any:
    """Find minimum."""
    ...

  @property
  def max(self) -> Any:
    """Find maximum."""
    ...

  @property
  def argmin(self) -> Any:
    """Find index of minimum."""
    ...

  @property
  def argmax(self) -> Any:
    """Find index of maximum."""
    ...


class GPUCapabilityProbe:
  """Typed callable that caches the CuPy/CUDA capability probe.

  Replaces the previous ``functools.lru_cache`` function plus the three
  ``cache_clear`` monkey-patches (which needed ``# type: ignore[attr-defined]``):
  callers invoke the instance, and cache invalidation is an explicit method.
  """

  def __init__(self) -> None:
    """Initialize an empty probe cache."""
    self._cached: tuple[Any | None, GPUUnavailableError | None] | None = None

  def __call__(self) -> tuple[Any | None, GPUUnavailableError | None]:
    """Return the cached probe result, probing only on the first call."""
    if self._cached is None:
      self._cached = self._probe()
    return self._cached

  def cache_clear(self) -> None:
    """Drop the cached probe result so the next call re-probes."""
    self._cached = None

  @staticmethod
  def _probe() -> tuple[Any | None, GPUUnavailableError | None]:
    """Probe CuPy package installation and CUDA hardware availability."""
    if importlib.util.find_spec("cupy") is None:
      return None, GPUUnavailableError(
        "CuPy is not installed. Install cupy-cuda12x (or compatible package) to enable GPU acceleration."
      )
    try:
      import cupy as cp

      cp_mod: Any = cp
      count = int(cp_mod.cuda.runtime.getDeviceCount())
      if count <= 0:
        return None, GPUUnavailableError("CUDA device unavailable: no CUDA-capable device found or driver error.")
      return cp, None
    except Exception as exc:
      return None, GPUUnavailableError(
        f"CUDA device unavailable: no CUDA-capable device found or driver error ({exc})."
      )


#: Module-level probe instance; ``__call__`` returns its cached verdict.
_probe_gpu = GPUCapabilityProbe()


def require_gpu() -> Any:
  """Require a functional CUDA GPU with CuPy; return the CuPy module.

  Raises:
      GPUUnavailableError: If CuPy is not installed or no CUDA device is accessible.
  """
  cp, err = _probe_gpu()
  if err is not None:
    raise err
  return cp


def gpu_available() -> bool:
  """Check if CuPy is installed and a CUDA device is functional."""
  try:
    require_gpu()
    return True
  except GPUUnavailableError:
    return False


def cupy_backend() -> Any | None:
  """Return the CuPy module if GPU acceleration is available, otherwise None."""
  try:
    return require_gpu()
  except GPUUnavailableError:
    return None


def clear_gpu_cache() -> None:
  """Clear the cached GPU availability probe result."""
  _probe_gpu.cache_clear()


__all__ = [
  "Array",
  "BackendModule",
  "CupyArray",
  "GPUCapabilityProbe",
  "RawKernel",
  "clear_gpu_cache",
  "cupy_backend",
  "gpu_available",
  "require_gpu",
]
