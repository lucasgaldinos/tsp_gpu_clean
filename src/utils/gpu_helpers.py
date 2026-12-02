from __future__ import annotations

import functools
import hashlib
import os
from pathlib import Path

from protocols.backend import RawKernel, require_gpu

#: Directory holding generic CUDA reduction headers (`block_reductions.cuh`).
UTILS_KERNELS_DIR: Path = Path(__file__).resolve().parent / "kernels"

#: Directory holding device-side distance headers (`pairwise_device.cuh`).
DISTANCE_KERNELS_DIR: Path = Path(__file__).resolve().parents[1] / "distances" / "kernels"

#: Last dependency digest (the `.cu` plus every `.cuh` in its include directories) seen per kernel
#: path, used to invalidate a stale compiled binary. `lru_cache` keys on the path, so without this an
#: edited `.cu` keeps running the binary built from the previous revision inside a long-lived
#: process (`BUG-58`), and without the headers in the digest an edited `.cuh` does the same (`BUG-141`).
_KERNEL_DEPENDENCY_DIGESTS: dict[str, str] = {}

#: `(st_mtime_ns, st_size, sha256 hex)` per header path. A header is re-read and re-hashed only when
#: its `(st_mtime_ns, st_size)` changes, which keeps the cached `load_kernel` lookup cheap (`BUG-141`).
_HEADER_DIGESTS: dict[str, tuple[int, int, str]] = {}

#: `(st_mtime_ns, headers)` per include directory: the sorted `*.cuh` listing is rebuilt only when the
#: directory's mtime changes (a header added or removed), so a cached lookup stats instead of globbing.
_HEADER_LISTINGS: dict[str, tuple[int, tuple[str, ...]]] = {}


def _kernel_compile_options(kernel_dir: Path | None = None) -> tuple[str, ...]:
  """Return the nvcc options every JIT-compiled kernel is built with.

  Includes `-I<src/utils/kernels>` (`block_reductions.cuh`) and
  `-I<src/distances/kernels>` (`pairwise_device.cuh`, `DP10-19`) plus
  `-I<kernel_dir>` when distinct so co-located `.cuh` headers resolve cleanly.
  """
  options: list[str] = [f"-I{UTILS_KERNELS_DIR}", f"-I{DISTANCE_KERNELS_DIR}"]
  if kernel_dir is not None and kernel_dir not in (UTILS_KERNELS_DIR, DISTANCE_KERNELS_DIR):
    options.append(f"-I{kernel_dir}")
  return tuple(options)


@functools.lru_cache(maxsize=32)
def _compile_kernel_cached(
  kernel_path_str: str, kernel_function_name: str, extra_options: tuple[str, ...] = ()
) -> RawKernel:
  """Compile and cache a CUDA kernel from an absolute file path.

  `extra_options` (for example `-DFLAG=1`) is part of the cache key, so each specialisation
  of one source file is compiled once and owns one cache entry.
  """
  cp = require_gpu()
  kernel_path = Path(kernel_path_str)
  # CuPy's disk-cache key is this text plus the options; it never sees the `#include`d files. The
  # trailing comment makes the key change whenever any header in the include directories changes.
  kernel_source = (
    kernel_path.read_text(encoding="utf-8")
    + f"\n// kernel-dependency-digest: {_kernel_dependency_digest(kernel_path)}\n"
  )
  kernel: RawKernel = cp.RawKernel(
    kernel_source,
    kernel_function_name,
    options=(*_kernel_compile_options(kernel_path.parent), *extra_options),
  )
  return kernel


def load_kernel(
  kernel_filename: str,
  kernel_function_name: str,
  caller_file_path: str,
  *,
  extra_options: tuple[str, ...] = (),
) -> RawKernel:
  """
  Loads and compiles a CUDA kernel from a .cu file (with compilation caching).

  Searches in the following order relative to `caller_file_path`:
  1. `<caller_dir>/kernels/<kernel_filename>` (modular strategy/monolithic local kernels)
  2. `<caller_dir>/../kernels/<kernel_filename>` (parent kernels directory)
  3. `<caller_dir>/../../kernels/<kernel_filename>` (package-level `algorithms/kernels`)

  Args:
      kernel_filename (str): The name of the .cu file (e.g., "my_kernel.cu").
      kernel_function_name (str): The name of the kernel function to load.
      caller_file_path (str): The __file__ attribute of the calling script.
      extra_options (tuple[str, ...]): Extra nvcc options such as `-DFLAG=1`; each distinct tuple is a
          separate compiled specialisation with its own cache entry.

  Returns:
      A CuPy RawKernel object.
  """
  caller_dir = Path(caller_file_path).resolve().parent
  candidate_dirs = [
    caller_dir / "kernels",
    caller_dir.parent / "kernels",
    caller_dir.parent.parent / "kernels",
  ]

  for kernel_dir in candidate_dirs:
    kernel_path = kernel_dir / kernel_filename
    if kernel_path.exists():
      _invalidate_if_source_changed(kernel_path)
      return _compile_kernel_cached(str(kernel_path), kernel_function_name, extra_options)

  searched = ", ".join(str(d / kernel_filename) for d in candidate_dirs)
  raise FileNotFoundError(f"Kernel file '{kernel_filename}' not found. Searched locations: {searched}")


def _directory_headers(directory: str) -> tuple[str, ...]:
  """Return the sorted `*.cuh` paths of `directory`, re-listing it only when its mtime changes."""
  try:
    mtime = os.stat(directory).st_mtime_ns
  except FileNotFoundError:
    return ()
  cached = _HEADER_LISTINGS.get(directory)
  if cached is not None and cached[0] == mtime:
    return cached[1]
  listing = tuple(sorted(str(header) for header in Path(directory).glob("*.cuh")))
  _HEADER_LISTINGS[directory] = (mtime, listing)
  return listing


def _header_digest(header: str) -> str:
  """Return the sha256 of the header at `header`, re-reading it only when its `(st_mtime_ns, st_size)` changed.

  Limitation: an edit that keeps the size and lands inside one filesystem timestamp tick (a few
  milliseconds on ext4) is not seen. An edit-then-run cycle spans a compilation, far longer.
  """
  stat = os.stat(header)
  cached = _HEADER_DIGESTS.get(header)
  if cached is not None and cached[0] == stat.st_mtime_ns and cached[1] == stat.st_size:
    return cached[2]
  digest = hashlib.sha256(Path(header).read_bytes()).hexdigest()
  _HEADER_DIGESTS[header] = (stat.st_mtime_ns, stat.st_size, digest)
  return digest


def _kernel_dependency_digest(kernel_path: Path) -> str:
  """Return one digest over the `.cu` and every `*.cuh` in the include directories, sorted by path.

  The include directories are those of `_kernel_compile_options(kernel_path.parent)`. Hashing every
  header there is simpler than parsing `#include` and can only over-invalidate (an unrelated header
  edit recompiles a kernel that did not use it), never serve a stale binary. The `.cu` is hashed on
  every call; headers go through `_header_digest`.
  """
  include_dirs = [option[2:] for option in _kernel_compile_options(kernel_path.parent) if option.startswith("-I")]
  headers = sorted({header for directory in include_dirs for header in _directory_headers(directory)})
  combined = hashlib.sha256(hashlib.sha256(kernel_path.read_bytes()).digest())
  for header in headers:
    combined.update(header.encode())
    combined.update(_header_digest(header).encode())
  return combined.hexdigest()


def _invalidate_if_source_changed(kernel_path: Path) -> None:
  """Drop every cached binary when a kernel or one of its headers differs from the last one compiled.

  The compilation cache is keyed by path, which is what keeps it cheap, but that key
  says nothing about the file contents. Editing a `.cu` inside a long-lived process ---
  a running benchmark, an interactive session --- would otherwise keep executing the
  binary built from the previous revision, with no error and no log, so the collected
  numbers could come from code that is no longer in the repository (`BUG-58`).
  `BUG-58` covered only the `.cu`: a `.cuh` edit changed neither this check nor CuPy's disk-cache
  key (the `.cu` text plus the options), so header edits ran stale binaries (`BUG-141`). The digest
  therefore covers the headers too; `_compile_kernel_cached` also appends it to the compiled source.
  """
  digest: str = _kernel_dependency_digest(kernel_path)
  previous: str | None = _KERNEL_DEPENDENCY_DIGESTS.get(str(kernel_path))
  if previous is not None and previous != digest:
    _compile_kernel_cached.cache_clear()
  _KERNEL_DEPENDENCY_DIGESTS[str(kernel_path)] = digest


def prev_power_of_2(value: int, min_val: int = 1, max_val: int = 256) -> int:
  """Round `value` down to the greatest power of 2 in `[min_val, max_val]` for CUDA block/warp sizing."""
  power = 1 << ((max(1, value)).bit_length() - 1)
  return max(min_val, min(power, max_val))
