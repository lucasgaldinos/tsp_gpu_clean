"""Header edits must invalidate both kernel caches in `utils.gpu_helpers` (`BUG-141`).

WHAT: `load_kernel` after a `.cuh` that the kernel includes is rewritten in the same process.
WHY: `BUG-58` made the in-process cache notice `.cu` edits only. CuPy's disk-cache key is the `.cu`
text plus the options, without the `#include`d files, so editing a header kept running the binary
built from the old header, with no error: benchmark numbers and mutation checks came from code
that was no longer in the repository.
EXPECTED: the source handed to the compiler changes when a header in an include directory changes,
the in-process cache recompiles, and the device runs the new header value.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

import utils.gpu_helpers as gpu_helpers
from protocols.backend import cupy_backend, require_gpu
from utils.gpu_helpers import load_kernel

if TYPE_CHECKING:
  from pathlib import Path

KERNEL_SOURCE = '#include "h.cuh"\nextern "C" __global__ void probe_kernel(int *out) { out[0] = H_VALUE; }\n'


class RecordingRawKernel:
  """Stand-in for `cp.RawKernel` that records the source text it would compile."""

  def __init__(self) -> None:
    self.sources: list[str] = []

  def __call__(self, source: str, name: str, options: tuple[str, ...] = ()) -> object:
    self.sources.append(source)
    return object()


def _layout(tmp_path: Path) -> tuple[Path, Path, Path]:
  """Create `<tmp>/pkg/kernels/{k.cu,h.cuh}` and return `(caller file, kernel, header)`."""
  kernels_dir = tmp_path / "pkg" / "kernels"
  kernels_dir.mkdir(parents=True)
  caller = tmp_path / "pkg" / "module.py"
  caller.write_text("", encoding="utf-8")
  kernel = kernels_dir / "k.cu"
  header = kernels_dir / "h.cuh"
  kernel.write_text(KERNEL_SOURCE, encoding="utf-8")
  return caller, kernel, header


def _rewrite(path: Path, text: str) -> None:
  """Rewrite `path` and push its mtime forward, so a same-size edit inside the filesystem's timestamp tick shows."""
  before = path.stat().st_mtime_ns
  path.write_text(text, encoding="utf-8")
  os.utime(path, ns=(before + 1_000_000_000, before + 1_000_000_000))


def _reset_caches() -> None:
  """Drop every module-level cache so each test starts cold."""
  gpu_helpers._compile_kernel_cached.cache_clear()
  gpu_helpers._KERNEL_DEPENDENCY_DIGESTS.clear()


def test_header_edit_changes_the_source_handed_to_the_compiler(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  """WHAT: the `.cu` text given to `RawKernel` across an unchanged load, a cached load and a header edit.

  WHY: CuPy hashes only that text and the options, so the text itself must carry the header state.

  EXPECTED: the second load is served from the in-process cache; after the header edit the compiler
  runs again with a different source,.
  """
  recorder = RecordingRawKernel()
  monkeypatch.setattr(gpu_helpers, "require_gpu", lambda: SimpleNamespace(RawKernel=recorder))
  caller, _, header = _layout(tmp_path)
  header.write_text("#define H_VALUE 1\n", encoding="utf-8")
  _reset_caches()
  try:
    load_kernel("k.cu", "probe_kernel", str(caller))
    load_kernel("k.cu", "probe_kernel", str(caller))
    assert len(recorder.sources) == 1, "an unchanged header must be served from the in-process cache"

    _rewrite(header, "#define H_VALUE 22\n")
    load_kernel("k.cu", "probe_kernel", str(caller))
  finally:
    _reset_caches()

  assert len(recorder.sources) == 2, "an edited header must trigger a recompilation"
  assert recorder.sources[0] != recorder.sources[1], "the compiler source must change with the header"


@pytest.mark.gpu
def test_load_kernel_runs_the_new_header_value_after_a_header_edit(tmp_path: Path) -> None:
  """WHAT: a kernel writing `H_VALUE` from an included header, loaded, run, edited and run again.

  WHY: end-to-end proof that neither the in-process cache nor CuPy's disk cache serves the old binary.

  EXPECTED: the kernel writes `1`, then `2` after the header edit, in the same process.
  """
  require_gpu()
  cp = cupy_backend()
  assert cp is not None
  caller, _, header = _layout(tmp_path)
  header.write_text("#define H_VALUE 1\n", encoding="utf-8")
  _reset_caches()
  try:
    first = load_kernel("k.cu", "probe_kernel", str(caller))
    out = cp.zeros(1, dtype=cp.int32)
    first((1,), (1,), (out,))
    assert int(out[0]) == 1

    _rewrite(header, "#define H_VALUE 2\n")
    second = load_kernel("k.cu", "probe_kernel", str(caller))
    out = cp.zeros(1, dtype=cp.int32)
    second((1,), (1,), (out,))
    assert int(out[0]) == 2, "an edited header must be recompiled, not served from either cache"
  finally:
    _reset_caches()
