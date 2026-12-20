"""Whether two saved outputs agree, and how they differ.

Responsible for: shape/dtype/size agreement, exact integer and near float comparison,
the tolerance-aware difference report, and recognising a degenerate reference.
Not responsible for: reading files, or turning a difference into a gate verdict.
"""

import math
from fractions import Fraction
from typing import Any

import numpy as np

from weaveprof.engine.checks._output_arrays import (
    _Array,
    _dtype_of,
    _index,
    _number,
    _storage_itemsize,
    _values,
)
from weaveprof.engine.formats.run import Tolerance


def _int64_difference(
    a: _Array,
    b: _Array,
    kind: np.dtype,
    same: np.ndarray,
    tolerance: Tolerance | None,
) -> dict[str, Any] | None:
    """Exact comparison for 64-bit integer arrays without float64 precision loss."""
    raw_a = np.frombuffer(a.raw, kind)
    raw_b = np.frombuffer(b.raw, kind)
    if kind.kind == "u":
        ua = np.asarray(raw_a, dtype=np.uint64)
        ub = np.asarray(raw_b, dtype=np.uint64)
        exact_diff = np.where(ua >= ub, ua - ub, ub - ua)
        abs_a = ua
    else:
        ia = np.asarray(raw_a, dtype=np.int64)
        ib = np.asarray(raw_b, dtype=np.int64)
        sign_bit = np.uint64(1 << 63)
        ua = ia.view(np.uint64) ^ sign_bit
        ub = ib.view(np.uint64) ^ sign_bit
        exact_diff = np.where(ua >= ub, ua - ub, ub - ua)
        with np.errstate(over="ignore"):
            abs_a = np.where(ia >= 0, ia.astype(np.uint64), np.uint64(0) - ia.view(np.uint64))

    if tolerance is not None and (tolerance.atol > 0.0 or tolerance.rtol > 0.0):
        atol, rtol = tolerance.atol, tolerance.rtol
        if math.isinf(atol):
            return None
        diff_f = exact_diff.astype(np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            rhs_f = atol + rtol * abs_a.astype(np.float64)
        margin = 1e-12
        finite_rhs = np.isfinite(rhs_f)
        def_near = (~same) & finite_rhs & (diff_f < rhs_f * (1.0 - margin) - margin)
        def_far = (~same) & finite_rhs & (diff_f > rhs_f * (1.0 + margin) + margin)
        same = same | def_near
        uncertain = np.flatnonzero((~same) & (~def_far))
        if len(uncertain):
            f_atol = Fraction(atol)
            rtol_inf = math.isinf(rtol)
            f_rtol = None if rtol_inf else Fraction(rtol)
            for idx in uncertain.tolist():
                d_val = int(exact_diff[idx])
                r_val = int(abs_a[idx])
                if rtol_inf:
                    if r_val > 0 or Fraction(d_val) <= f_atol:
                        same[idx] = True
                elif Fraction(d_val) <= f_atol + f_rtol * r_val:
                    same[idx] = True
    if same.all():
        return None
    differ = ~same
    n = math.prod(a.shape)
    masked_diff = np.where(differ, exact_diff, np.uint64(0))
    at = int(np.argmax(masked_diff))
    nonzero_ref = differ & (abs_a != 0)
    if nonzero_ref.any():
        with np.errstate(divide="ignore", invalid="ignore"):
            relative = np.where(
                nonzero_ref,
                exact_diff.astype(np.float64) / abs_a.astype(np.float64),
                -1.0,
            )
        max_float = float(relative.max())
        candidates = np.flatnonzero(nonzero_ref & (relative >= max_float * (1.0 - 1e-12)))
        best_idx = int(candidates[0])
        best_num = int(exact_diff[best_idx])
        best_den = int(abs_a[best_idx])
        for idx in candidates[1:].tolist():
            cand_num = int(exact_diff[idx])
            cand_den = int(abs_a[idx])
            if cand_num * best_den > best_num * cand_den:
                best_idx = idx
                best_num = cand_num
                best_den = cand_den
        rel_at = best_idx
        max_rel = float(best_num / best_den)
    else:
        rel_at = int(np.argmax(differ))
        max_rel = 0.0
    return {
        "elements_differing": int(differ.sum()),
        "of": n,
        "max_abs_diff": int(exact_diff[at]),
        "max_rel_diff": _number(max_rel),
        "at": _index(at, a.shape),
        "values": [int(raw_a[at]), int(raw_b[at])],
        "max_rel_at": _index(rel_at, a.shape),
        "max_rel_values": [int(raw_a[rel_at]), int(raw_b[rel_at])],
    }


def _float_near(x: np.ndarray, y: np.ndarray, tolerance: Tolerance) -> np.ndarray:
    """Overflow-safe `|x - y| <= atol + rtol * |x|` on finite elements."""
    both_finite = np.isfinite(x) & np.isfinite(y)
    atol, rtol = tolerance.atol, tolerance.rtol
    if math.isinf(atol):
        return both_finite
    if math.isinf(rtol):
        return both_finite & ((x != 0) | (np.abs(y) <= atol))
    with np.errstate(invalid="ignore", over="ignore"):
        raw_gap = np.abs(x - y)
        rhs = atol + rtol * np.abs(x)
        direct = both_finite & np.isfinite(raw_gap) & np.isfinite(rhs) & (raw_gap <= rhs)
        need_scale = both_finite & (~np.isfinite(raw_gap) | ~np.isfinite(rhs))
        if not need_scale.any():
            return direct
        scale = np.where(need_scale, np.maximum(np.maximum(np.abs(x), np.abs(y)), 1.0), 1.0)
        scaled_gap = np.abs(x / scale - y / scale)
        scaled_rhs = (atol / scale) + rtol * np.abs(x / scale)
        return direct | (need_scale & (scaled_gap <= scaled_rhs))


def _size_mismatch(array: _Array) -> dict[str, Any] | None:
    """Whether one saved output holds fewer (or more) bytes than it declares.

    Two runs truncated the same way agree bit for bit, so equality alone cannot say the
    output is whole: the bytes on disk must match both the helper's declared `bytes` and
    the length the declared shape and storage width imply. A type whose width cannot be
    derived and whose helper declared no length has nothing to cross-check it, so it is
    refused rather than passed on equality alone.
    """
    itemsize = _storage_itemsize(array.dtype)
    expected = math.prod(array.shape) * itemsize if itemsize is not None else None
    actual = len(array.raw)
    if (expected is None and array.nbytes is None) or (
        array.nbytes is not None and actual != array.nbytes
    ) or (expected is not None and actual != expected):
        return {
            "size_mismatch": {
                "bytes_actual": actual,
                "bytes_declared": array.nbytes,
                "bytes_expected": expected,
                "dtype": array.dtype,
                "shape": list(array.shape),
            }
        }
    return None


def _difference(a: _Array, b: _Array, tolerance: Tolerance | None) -> dict[str, Any] | None:
    """None when equal: bit for bit, or within the tolerance. Otherwise where and by how much.

    `a` is the reference output and `b` is the output being checked against it, so both the
    relative tolerance bound and the reported relative difference scale by `|a|`.
    """
    for array in (a, b):
        if (bad := _size_mismatch(array)) is not None:
            return bad
    if (a.dtype, a.shape) != (b.dtype, b.shape) or len(a.raw) != len(b.raw):
        return {"dtype": [a.dtype, b.dtype], "shape": [list(a.shape), list(b.shape)]}
    if a.raw == b.raw:
        return None
    n = math.prod(a.shape)
    same = (
        np.frombuffer(a.raw, np.uint8).reshape(n, -1)
        == np.frombuffer(b.raw, np.uint8).reshape(n, -1)
    ).all(axis=1)
    kind = _dtype_of(a.dtype)
    if kind is not None and kind.kind in "iu" and kind.itemsize >= 8:
        return _int64_difference(a, b, kind, same, tolerance)
    x, y = _values(a), _values(b)
    if tolerance and x is not None and y is not None:
        same |= _float_near(x, y, tolerance) | (np.isnan(x) & np.isnan(y))
    if same.all():
        return None
    differ = ~same
    found: dict[str, Any] = {"elements_differing": int(differ.sum()), "of": n}
    if (
        x is None or y is None
    ):  # a type numpy cannot read: compared bit for bit, any tolerance aside
        at = int(np.argmax(differ))
        return {**found, "first_at": _index(at, a.shape), "compared": "bytes"}
    both_finite = np.isfinite(x) & np.isfinite(y)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        raw_gap = np.abs(x - y)
        gap = np.where(differ, np.where(both_finite, raw_gap, np.inf), 0.0)
        gap = np.nan_to_num(gap, nan=np.inf, posinf=np.inf, neginf=np.inf)
        scale_rel = np.where(both_finite & (x != 0), np.maximum(np.abs(x), np.abs(y)), 1.0)
        scaled_rel = np.abs(x / scale_rel - y / scale_rel) / np.abs(x / scale_rel)
        direct_rel = np.where(x != 0, raw_gap / np.abs(x), 0.0)
        finite_rel = np.where(x == 0, 0.0, np.where(np.isfinite(raw_gap), direct_rel, scaled_rel))
        relative = np.where(differ, np.where(both_finite, finite_rel, np.inf), 0.0)
        relative = np.nan_to_num(relative, nan=np.inf, posinf=np.inf, neginf=np.inf)
    at = int(np.argmax(np.where(differ, gap, -1.0)))
    rel_at = int(np.argmax(np.where(differ, relative, -1.0)))
    return {
        **found,
        "max_abs_diff": _number(gap[at]),
        "max_rel_diff": _number(relative[rel_at]),
        "at": _index(at, a.shape),
        "values": [_number(x[at]), _number(y[at])],
        "max_rel_at": _index(rel_at, a.shape),
        "max_rel_values": [_number(x[rel_at]), _number(y[rel_at])],
    }


def _degenerate_kind(array: _Array) -> str | None:
    """Return `'all_zero'` or `'all_nan'` for a non-empty degenerate tensor, else None."""
    n = math.prod(array.shape)
    raw = array.raw
    if n <= 0 or not raw:
        return None
    if raw[0] == 0 and raw.count(0) == len(raw):
        return "all_zero"
    if array.dtype in ("torch.float8_e4m3fn", "torch.float8_e5m2"):
        if len(raw) != n:
            return None
        mag0 = raw[0] & 0x7F
        nan_ok = (mag0 == 0x7F) if array.dtype == "torch.float8_e4m3fn" else (mag0 > 0x7C)
        if mag0 != 0 and not nan_ok:
            return None
        mag = np.frombuffer(raw, dtype=np.uint8) & np.uint8(0x7F)
        if mag0 == 0:
            return "all_zero" if bool((mag == 0).all()) else None
        is_nan = (mag == 0x7F) if array.dtype == "torch.float8_e4m3fn" else (mag > 0x7C)
        return "all_nan" if bool(is_nan.all()) else None
    is_bf16 = array.dtype == "torch.bfloat16"
    kind = None if is_bf16 else _dtype_of(array.dtype)
    elem_size = 2 if is_bf16 else (kind.itemsize if kind is not None and kind.kind == "f" else 0)
    if not elem_size or len(raw) != n * elem_size:
        return None
    first_vals = _values(_Array(raw[:elem_size], array.dtype, (1,)))
    if first_vals is None or not len(first_vals):
        return None
    first_val = float(first_vals[0])
    if first_val == 0.0:
        vals = _values(array)
        return "all_zero" if vals is not None and bool(np.all(vals == 0.0)) else None
    if math.isnan(first_val):
        view = np.frombuffer(raw, dtype=np.dtype(f"V{elem_size}"))
        if bool(np.all(view == view[0])):
            return "all_nan"
        vals = _values(array)
        return "all_nan" if vals is not None and bool(np.all(np.isnan(vals))) else None
    return None
