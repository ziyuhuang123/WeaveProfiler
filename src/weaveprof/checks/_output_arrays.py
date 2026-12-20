"""Saved-output arrays: where they are, how they are read, and their error summary.

Responsible for: the `_Saved`/`_Array` shapes, reading a saved file (once per output
name), element types the helper writes, and the compact bitwise error statistics.
Not responsible for: deciding whether two arrays agree, or what a failure means.
"""

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from weaveprof.engine.checks._common import (
    Process,
)


@dataclass(frozen=True)
class _Saved:
    path: Path
    dtype: str
    shape: tuple[int, ...]
    nbytes: int | None = None  # what the helper said it copied; None when it said nothing


@dataclass(frozen=True)
class _Array:
    raw: bytes
    dtype: str
    shape: tuple[int, ...]
    nbytes: int | None = None


@dataclass
class _Stats:
    """Compact bitwise error summary aggregated across compared output pairs."""

    max_abs_diff: int | float = 0.0
    max_rel_diff: float = 0.0
    elements_differing: int = 0
    total: int = 0
    has_numeric: bool = False
    max_abs_at: tuple[str, str] | None = None
    max_rel_at: tuple[str, str] | None = None
    bytes_elements_differing: int = 0
    bytes_total: int = 0
    bytes_outputs_differing: list[dict[str, str]] = field(default_factory=list)
    shape_or_dtype_mismatches: list[dict[str, Any]] = field(default_factory=list)
    size_mismatches: list[dict[str, Any]] = field(default_factory=list)

    @property
    def has_diff(self) -> bool:
        return (
            self.elements_differing > 0
            or self.bytes_elements_differing > 0
            or bool(self.shape_or_dtype_mismatches)
            or bool(self.size_mismatches)
        )

    def record(self, ref: _Array, diff: dict[str, Any] | None, gpu: str, output: str) -> None:
        if diff is not None and (size := diff.get("size_mismatch")) is not None:
            entry = {"gpu": gpu, "output": output, **size}
            if entry not in self.size_mismatches:
                self.size_mismatches.append(entry)
            return
        if diff is not None and "dtype" in diff and "shape" in diff:
            entry = {
                "gpu": gpu,
                "output": output,
                "dtype": diff["dtype"],
                "shape": diff["shape"],
            }
            if entry not in self.shape_or_dtype_mismatches:
                self.shape_or_dtype_mismatches.append(entry)
            return
        n = math.prod(ref.shape)
        is_bytes = (diff is not None and diff.get("compared") == "bytes") or (
            diff is None and not _is_numeric_dtype(ref.dtype)
        )
        if is_bytes:
            self.bytes_total += n
            if diff is not None:
                self.bytes_elements_differing += int(diff["elements_differing"])
                loc = {"gpu": gpu, "output": output}
                if loc not in self.bytes_outputs_differing:
                    self.bytes_outputs_differing.append(loc)
            return
        self.has_numeric = True
        self.total += n
        if diff is None:
            return
        self.elements_differing += int(diff["elements_differing"])
        raw_abs = diff["max_abs_diff"]
        abs_val: int | float = (
            raw_abs
            if isinstance(raw_abs, int) and not isinstance(raw_abs, bool)
            else float(raw_abs)
        )
        rel_val = float(diff["max_rel_diff"])
        if _larger(abs_val, self.max_abs_diff):
            self.max_abs_diff = abs_val
            self.max_abs_at = (gpu, output)
        if _larger(rel_val, self.max_rel_diff):
            self.max_rel_diff = rel_val
            self.max_rel_at = (gpu, output)

    def to_dict(self, *, include_location: bool = True) -> dict[str, Any]:
        bytes_only = self.total == 0 and self.bytes_total > 0
        show_numeric = self.has_numeric and not bytes_only
        out: dict[str, Any] = {
            "max_abs_diff": _number(self.max_abs_diff) if show_numeric else None,
            "max_rel_diff": _number(self.max_rel_diff) if show_numeric else None,
            "elements_differing": self.elements_differing,
            "of": self.total,
        }
        if include_location:
            if self.max_abs_at is not None and _is_nonzero(self.max_abs_diff):
                out["max_abs_gpu"], out["max_abs_output"] = self.max_abs_at
            if self.max_rel_at is not None and _is_nonzero(self.max_rel_diff):
                out["max_rel_gpu"], out["max_rel_output"] = self.max_rel_at
        if self.bytes_total > 0:
            out["bytes_elements_differing"] = self.bytes_elements_differing
            out["bytes_of"] = self.bytes_total
            if self.bytes_outputs_differing and include_location:
                out["bytes_outputs_differing"] = list(self.bytes_outputs_differing)
            if bytes_only and not self.shape_or_dtype_mismatches:
                out["compared"] = "bytes"
        if self.shape_or_dtype_mismatches:
            out["shape_or_dtype_mismatches"] = list(self.shape_or_dtype_mismatches)
        if self.size_mismatches:
            out["size_mismatches"] = list(self.size_mismatches)
        return out


def _larger(candidate: int | float, current: int | float) -> bool:
    c_nan = isinstance(candidate, float) and math.isnan(candidate)
    cur_nan = isinstance(current, float) and math.isnan(current)
    if c_nan:
        return not cur_nan
    if cur_nan:
        return False
    return candidate > current


def _is_nonzero(value: int | float) -> bool:
    if isinstance(value, int) and not isinstance(value, bool):
        return value != 0
    return value > 0.0 or math.isnan(value)


def _saved(process: Process) -> dict[int, dict[str, _Saved]]:
    """The outputs one process saved: call number -> output name -> where it is."""
    return {
        int(call): {
            name: _Saved(
                process.directory / entry["file"],
                entry["dtype"],
                tuple(entry["shape"]),
                entry.get("bytes"),
            )
            for name, entry in outputs.items()
        }
        for call, outputs in process.result.get("outputs", {}).items()
    }


def _load(saved: _Saved) -> _Array:
    return _Array(saved.path.read_bytes(), saved.dtype, saved.shape, saved.nbytes)


def _load_once(saved: _Saved, seen: dict[Path, bytes]) -> _Array:
    """Read a saved output's bytes at most once per file.

    The run-to-run comparison and the stateful-call agreement check ask for the same
    files; an output can be hundreds of megabytes, so the second ask is served from what
    the first already read rather than from the disk again. Only the bytes are cached:
    every ask is answered with the dtype, shape and declared length of the call asking,
    so a second call describing the same file differently is still checked against its
    own declaration instead of inheriting the first one's.

    The cache is keyed by the resolved path, so two spellings of one file share one read
    instead of posing as two independent outputs.
    """
    key = saved.path.resolve()
    if key not in seen:
        seen[key] = saved.path.read_bytes()
    return _Array(seen[key], saved.dtype, saved.shape, saved.nbytes)


# Element types as the helper writes them (torch's names, or an array interface's
# typestr) that numpy reads directly.
_TORCH = {
    "torch.float64": "<f8",
    "torch.float32": "<f4",
    "torch.float16": "<f2",
    "torch.int64": "<i8",
    "torch.int32": "<i4",
    "torch.int16": "<i2",
    "torch.int8": "|i1",
    "torch.uint64": "<u8",
    "torch.uint32": "<u4",
    "torch.uint16": "<u2",
    "torch.uint8": "|u1",
    "torch.bool": "|b1",
}


def _dtype_of(dtype: str) -> np.dtype | None:
    if dtype == "torch.bfloat16":
        return None
    try:
        kind = np.dtype(_TORCH.get(dtype, dtype))
    except TypeError:
        return None
    return kind if kind.kind in "fiub" else None


def _storage_itemsize(dtype: str) -> int | None:
    """Bytes one element occupies on disk, whether or not numpy can read its values.

    Storage width and numeric parsing are separate questions: bfloat16, fp8 and complex
    all have a known width even where `_dtype_of` declines to interpret them, and the
    byte-integrity gate needs the width to cross-check the helper's declared length.
    """
    name = dtype.removeprefix("torch.")
    lowered = name.lower()
    if lowered in ("bfloat16", "bf16"):
        return 2
    if lowered.startswith(("float8", "fp8")):
        return 1
    try:
        return int(np.dtype(_TORCH.get(dtype, name)).itemsize)
    except TypeError:
        return None


def _is_numeric_dtype(dtype: str) -> bool:
    return dtype == "torch.bfloat16" or _dtype_of(dtype) is not None


def _values(array: _Array) -> np.ndarray | None:
    """The elements as float64, or None for a type numpy cannot read (fp8, complex)."""
    if array.dtype == "torch.bfloat16":  # the top half of a float32
        return (np.frombuffer(array.raw, "<u2").astype(np.uint32) << 16).view("<f4").astype(float)
    kind = _dtype_of(array.dtype)
    return np.frombuffer(array.raw, kind).astype(float) if kind is not None else None


def _index(flat: int, shape: tuple[int, ...]) -> list[int]:
    return [int(i) for i in np.unravel_index(flat, shape)] if shape else []


def _number(value: int | float) -> int | float | str:
    """An int or float JSON can hold: inf and nan as text, exact ints preserved."""
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return int(value)
    value = float(value)
    return value if math.isfinite(value) else str(value)
