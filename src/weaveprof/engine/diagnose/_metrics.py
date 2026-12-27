"""Metric extraction and summary-digest helpers for deterministic diagnosis.

Responsible for: verifying summary byte digests against an authenticated digest
from `seal.verify()`, normalizing cross-vendor software/hardware curves, and
computing global warp-time shares, paired async depth, and skew.
Not responsible for: calling sibling capabilities, reading disk files, ranking
hypotheses, or CLI I/O.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import re
from collections.abc import Mapping
from typing import Any

from weaveprof.backends.base import MATRIX_ACTIVITY_PCT, VECTOR_ACTIVITY_PCT

_STG_TOKS = frozenset({"load", "lds", "smem", "l1", "l0", "copy", "staging", "gather"})
_STG_CATS = frozenset({"memory", "data"})
_SPLIT = re.compile(r"[^a-z0-9]+")


def as_map(v: Any) -> Mapping[str, Any]:
    return v if isinstance(v, Mapping) else {}


def as_seq(v: Any) -> list[Any]:
    return list(v) if isinstance(v, list | tuple) else []


def check_summary_digest(expected_digest: str | None, raw_summary: bytes) -> str | None:
    """Return None when `raw_summary` matches the authenticated `summary.json` digest."""
    if not isinstance(expected_digest, str) or not expected_digest.startswith("sha256:"):
        return "seal verification did not yield an authenticated summary.json digest"
    actual = f"sha256:{hashlib.sha256(raw_summary).hexdigest()}"
    if not hmac.compare_digest(expected_digest, actual):
        return "summary.json bytes changed relative to authenticated seal digest"
    return None


def num(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, int | float):
        return None
    try:
        out = float(v)
    except OverflowError:
        return None
    return out if math.isfinite(out) else None


def pct(v: Any) -> float | None:
    n = num(v)
    return n if n is not None and 0.0 <= n <= 100.0 else None


def ratio(a: float | None, b: float | None) -> float | None:
    if a is None or b is None or b <= 0.0:
        return None
    try:
        out = a / b
    except (OverflowError, ZeroDivisionError):
        return None
    return out if math.isfinite(out) else None


def rnd(v: float | None, d: int = 2) -> float | None:
    return round(v, d) if v is not None and math.isfinite(v) else None


def curve(curves: Mapping[str, Any], name: str) -> tuple[float | None, float | None]:
    r = curves.get(name)
    return (num(r.get("mean")), num(r.get("peak"))) if isinstance(r, Mapping) else (None, None)


def is_staging(p: Mapping[str, Any]) -> bool:
    if p.get("waiting") is True:
        return False
    if p.get("category") in _STG_CATS:
        return True
    return bool({t for t in _SPLIT.split(str(p.get("name") or "").lower()) if t} & _STG_TOKS)


def _warp_lanes(spec: Any) -> frozenset[int] | None:
    """Parse a legacy lane scope only when every lane can be identified."""
    if not isinstance(spec, str) or not spec.strip():
        return None
    lanes: set[int] = set()
    for part in spec.split(","):
        match = re.fullmatch(r"([0-9]{1,9})(?:-([0-9]{1,9}))?", part.strip())
        if match is None:
            return None
        lo, hi = int(match[1]), int(match[2] or match[1])
        if not 0 <= hi - lo < 4096 or not lanes.isdisjoint(range(lo, hi + 1)):
            return None
        lanes.update(range(lo, hi + 1))
    return frozenset(lanes)


def warps_count(spec: Any) -> int:
    return len(_warp_lanes(spec) or ()) or 1


def _activity(
    curves: Mapping[str, Any], *names: str
) -> tuple[float | None, float | None, str | None]:
    # Summary curves are already scaled to percent, including legacy ratio names.
    for name in names:
        mean, peak = curve(curves, name)
        if pct(mean) is not None:
            return mean, pct(peak), name
    return None, None, None


def extract_gpu(g: Mapping[str, Any], summary: Mapping[str, Any]) -> dict[str, Any]:
    """Extract normalized per-GPU software, hardware, and power signals."""
    hw = as_map(g.get("hardware"))
    raw_al, raw_c = hw.get("alignment_confidence"), hw.get("curves")
    align = raw_al if isinstance(raw_al, str) else None
    usable = hw.get("available") is True and align != "rejected" and isinstance(raw_c, Mapping)
    cs: Mapping[str, Any] = raw_c if usable else {}

    active, act_pk, act_unit = _activity(cs, *MATRIX_ACTIVITY_PCT)
    vec, vec_pk, vec_unit = _activity(cs, *VECTOR_ACTIVITY_PCT)

    eff, eff_pk = curve(cs, "effective_tensor_pct")
    eff_prov = "measured" if eff is not None else None
    if eff is None:
        eff, eff_pk = curve(cs, "effective_mfma_pct")
        eff_prov = "measured" if eff is not None else None

    clk, clk_pk = curve(cs, "sm_clock_mhz")
    cmax, cmax_pk = curve(cs, "sm_clock_max_mhz")
    cratio = ratio(clk, cmax)
    if eff is None and active is not None and cratio is not None and math.isfinite(active * cratio):
        eff, eff_prov = active * cratio, "estimated_mean_product"

    sm_hw, _ = curve(cs, "sm_active_pct")
    bw, bw_pk = curve(cs, "memory_bw_pct")
    ltx, _ = curve(cs, "link_tx_pct")
    lrx, _ = curve(cs, "link_rx_pct")
    hw_ok = usable and any(v is not None for v in (active, vec, eff, sm_hw, bw, ltx, lrx, clk))

    busy = as_map(as_map(g.get("sm")).get("busy_pct"))
    smin, smed, smax = pct(busy.get("min")), pct(busy.get("median")), pct(busy.get("max"))
    if (
        (smin is not None and smed is not None and smin > smed)
        or (smed is not None and smax is not None and smed > smax)
        or (smin is not None and smax is not None and smin > smax)
    ):
        smin = smed = smax = None

    win, dur = None, None
    rw = g.get("kernel_window_us")
    if isinstance(rw, list | tuple) and len(rw) >= 2:
        s0, s1 = num(rw[0]), num(rw[1])
        if s0 is not None and s1 is not None and s1 >= s0 and math.isfinite(s1 - s0):
            win, dur = [s0, s1], s1 - s0

    phases = [p for p in as_seq(g.get("phases")) if isinstance(p, Mapping)]
    groups = [x for x in as_seq(g.get("groups")) if isinstance(x, Mapping)]
    cshare, gw_w, gw_m, pw = _warp_shares(g, phases, groups)
    aw, adepth = _async_sig(g.get("async"))
    wait_pct = max((v for v in (gw_w, pw, aw) if v is not None), default=None)

    raw_gpu = g.get("gpu")
    gpu_id = raw_gpu if (type(raw_gpu) is int or isinstance(raw_gpu, str)) else None
    p_gpus = as_map(as_map(summary.get("power")).get("gpus"))
    p_row = as_map(p_gpus.get(str(gpu_id)))
    p_run = as_map(p_row.get("run_power_w"))
    pk, mn, lim = num(p_run.get("peak_w")), num(p_run.get("mean_w")), num(p_run.get("limit_w"))
    raw_pal = p_row.get("alignment_confidence")
    p_al = raw_pal if isinstance(raw_pal, str) else None
    power = {
        "available": p_row.get("available") is True and p_al != "rejected",
        "decoupled": p_row.get("decoupled") is True,
        "alignment_confidence": p_al,
        "peak_w": pk,
        "mean_w": mn,
        "limit_w": lim,
        "ratio": ratio(pk, lim),
    }
    return {
        "gpu": gpu_id, "dur": dur, "win": win, "active": active, "act_pk": act_pk,
        "act_unit": act_unit, "vec": vec, "vec_pk": vec_pk, "eff": eff, "eff_pk": eff_pk,
        "eff_prov": eff_prov, "vec_unit": vec_unit,
        "peak_comp": max((v for v in (eff, vec) if v is not None), default=None),
        "peak_act": max((v for v in (active, vec) if v is not None), default=None),
        "sm_busy": sm_hw if sm_hw is not None else smed,
        "smin": smin, "smed": smed, "smax": smax, "bw": bw, "bw_pk": bw_pk, "ltx": ltx,
        "lrx": lrx, "clk": clk, "clk_pk": clk_pk, "cmax": cmax, "cmax_pk": cmax_pk,
        "cratio": cratio, "cdrop": ratio(clk, clk_pk), "gw_w": gw_w, "gw_m": gw_m, "pw": pw,
        "cshare": cshare, "aw": aw, "adepth": adepth, "wait_pct": wait_pct,
        "wait_complete": gw_w is not None,
        "compute_ok": any(v is not None for v in (active, vec, eff)),
        "phases": phases, "groups": groups, "power": power, "hw_ok": hw_ok,
        "decoupled": hw.get("decoupled") is True, "same_exec": hw.get("same_execution"),
        "align": align,
    }


def _legacy_group_times(
    phases: list[Mapping[str, Any]], groups: list[Mapping[str, Any]]
) -> list[float] | None:
    """Recover one consistent time per disjoint group from old per-phase scopes."""
    scopes: dict[frozenset[int], float | None] = {}
    seen: set[int] = set()
    for group in groups:
        lanes = _warp_lanes(group.get("warps"))
        if not lanes or not lanes.isdisjoint(seen):
            return None
        seen.update(lanes)
        scopes[lanes] = num(group.get("denominator_ns"))
    for phase in phases:
        lanes = _warp_lanes(phase.get("warps"))
        duration = num(phase.get("denominator_ns"))
        if not lanes or lanes not in scopes or duration is None or duration <= 0:
            return None
        if scopes[lanes] is not None and scopes[lanes] != duration:
            return None
        scopes[lanes] = duration
    times = [v for v in scopes.values() if v is not None and v > 0]
    return times if times and len(times) == len(groups) else None


def _share(ns: float | None, total: float | None) -> float | None:
    fraction = ratio(ns, total)
    return pct(100 * fraction) if fraction is not None else None


def _exclusive_ns(rows: list[Mapping[str, Any]]) -> float | None:
    values = [num(p.get("exclusive_ns")) for p in rows]
    if not values or any(v is None or v < 0 for v in values):
        return None
    return sum(v for v in values if v is not None)


def _warp_shares(
    gpu: Mapping[str, Any], phases: list[Mapping[str, Any]], groups: list[Mapping[str, Any]]
) -> tuple[float | None, float | None, float | None, float | None]:
    """Global compute, union wait, peak group wait and exclusive phase wait percentages."""
    waits = [pct(row.get("waiting_pct")) for row in groups]
    peak = max((v for v in waits if v is not None), default=None)
    times = gpu.get("warp_time")
    if "warp_time" in gpu:
        # The decoder knows the actual segment set and unions nested and async waits.
        # A missing measurement here must not be inferred from rounded legacy rows.
        if not isinstance(times, Mapping):
            return None, None, peak, None
        total = num(times.get("total_ns"))
        compute = _share(num(times.get("compute_exclusive_ns")), total)
        wait = _share(num(times.get("waiting_union_ns")), total)
        if wait is None:
            return compute, None, peak, None
    else:
        if (len(groups) != len(as_seq(gpu.get("groups")))
                or len(phases) != len(as_seq(gpu.get("phases")))):
            return None, None, peak, None
        weights = _legacy_group_times(phases, groups)
        if weights is None:
            return None, peak if len(groups) == 1 else None, peak, None
        total = num(sum(weights))
        computing = [
            p for p in phases if p.get("category") == "compute" and p.get("waiting") is not True
        ]
        compute = _share(_exclusive_ns(computing), total)
        wait = None
        if all(v is not None for v in waits):
            waited = sum(
                w * (v / 100) for w, v in zip(weights, waits, strict=True) if v is not None
            )
            wait = _share(waited, total)
    phase_wait = _share(_exclusive_ns([p for p in phases if p.get("waiting") is True]), total)
    return compute, wait, peak, phase_wait


def _async_sig(ops: Any) -> tuple[float | None, float | None]:
    bw: float | None = None
    bd: float | None = None
    for op in as_seq(ops):
        if not isinstance(op, Mapping):
            continue
        for c in as_seq(op.get("consumers")):
            if not isinstance(c, Mapping):
                continue
            w = pct(as_map(c.get("exposed_wait")).get("share_of_group_pct"))
            d = num(as_map(c.get("in_flight")).get("mean"))
            if w is not None and (
                bw is None or w > bw or (w == bw and d is not None and (bd is None or d < bd))
            ):
                bw, bd = w, d
    return bw, bd


def dur_skew(ms: list[dict[str, Any]]) -> float | None:
    ds = [m["dur"] for m in ms if m["dur"] is not None and m["dur"] > 0.0]
    return ratio(max(ds), min(ds)) if len(ds) >= 2 else None


def sm_skew(ms: list[dict[str, Any]]) -> float | None:
    rs = [r for m in ms if m["smax"] is not None and m["smed"]
          and (r := ratio(m["smax"], m["smed"]))]
    return max(rs) if rs else None


def sm_spread(ms: list[dict[str, Any]]) -> float | None:
    sps = [m["smax"] - m["smin"] for m in ms if m["smax"] is not None and m["smin"] is not None]
    return max(sps) if sps else None


def observed_summary(ms: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [
        {
            "gpu": m["gpu"], "compute_active_pct": rnd(m["active"]),
            "compute_active_unit": m["act_unit"], "vec_active_pct": rnd(m["vec"]),
            "effective_compute_pct": rnd(m["eff"]), "effective_compute_provenance": m["eff_prov"],
            "sm_busy_pct": rnd(m["sm_busy"]), "memory_bw_pct": rnd(m["bw"]),
            "link_tx_pct": rnd(m["ltx"]), "link_rx_pct": rnd(m["lrx"]),
            "sm_clock_mhz": {"mean": rnd(m["clk"]), "peak": rnd(m["clk_pk"])},
            "sm_clock_max_mhz": {"mean": rnd(m["cmax"]), "peak": rnd(m["cmax_pk"])},
            "clock_ratio": rnd(m["cratio"], 4), "power": m["power"], "kernel_window_us": m["win"],
            "duration_us": rnd(m["dur"]), "waiting_pct": rnd(m["gw_w"]),
            "async_exposed_wait_pct": rnd(m["aw"]), "compute_share_pct": rnd(m["cshare"]),
        }
        for m in ms
    ]
    return {"per_gpu": rows, "duration_skew": rnd(dur_skew(ms), 4),
            "sm_busy_skew": rnd(sm_skew(ms), 4), "sm_busy_spread": rnd(sm_spread(ms))}


def confidence_level(ms: list[dict[str, Any]]) -> str:
    hw = [m for m in ms if m["hw_ok"]]
    pw = [m for m in ms if m["power"]["available"]]
    if not hw and not pw:
        return "software_only"
    if any(m["decoupled"] or m["same_exec"] is False for m in hw) or any(
        m["power"]["decoupled"] for m in pw
    ):
        return "decoupled_cross_run"
    hw_same = all(
        m["same_exec"] is True or (m["align"] == "ok" and not m["decoupled"]) for m in hw
    )
    pw_same = all(
        m["power"]["alignment_confidence"] == "ok" and not m["power"]["decoupled"] for m in pw
    )
    if hw_same and pw_same:
        return "same_execution"
    return "unverified_provenance"


def missing_signals(ms: list[dict[str, Any]]) -> list[str]:
    return [
        k for k, ok in (
            ("hardware_curves", any(m["hw_ok"] for m in ms)),
            ("compute_activity", any(m["compute_ok"] for m in ms)),
            ("compute_share_pct", any(m["cshare"] is not None for m in ms)),
            ("sm_clock_mhz", any(m["clk"] is not None for m in ms)),
            ("memory_bw_pct", any(m["bw"] is not None for m in ms)),
            ("effective_compute_pct", any(m["peak_comp"] is not None for m in ms)),
            ("power", any(m["power"]["available"] for m in ms)),
            ("waiting_pct", bool(ms) and all(m["wait_complete"] for m in ms)),
        ) if not ok
    ]


def collect_notes(ms: list[dict[str, Any]], conf: str) -> list[str]:
    out = []
    if conf == "decoupled_cross_run":
        out.append("hardware/power counters came from a decoupled pass; interpret cautiously")
    elif conf == "unverified_provenance":
        out.append("hardware provenance was not affirmatively marked same-execution or ok")
    global_missing = set(missing_signals(ms)) if len(ms) > 1 else set()
    for m in ms:
        if m["eff_prov"] == "estimated_mean_product":
            out.append(f"gpu {m['gpu']}: effective_compute estimated from mean(active)*mean(f)/max")
        if m["power"]["peak_w"] is not None and not m["power"]["available"]:
            out.append(f"gpu {m['gpu']}: power is process-scope (not kernel-aligned); context only")
        if m["align"] in {"low", "rejected"}:
            out.append(f"gpu {m['gpu']}: hardware alignment_confidence={m['align']}")
        if len(ms) > 1:
            missing = [s for s in missing_signals([m]) if s not in global_missing]
            if missing:
                out.append(
                    f"gpu {m['gpu']}: signals missing relative to global coverage: "
                    + ", ".join(missing)
                )
    return out


def has_strong_software(ms: list[dict[str, Any]]) -> bool:
    ds, ss, sp = dur_skew(ms), sm_skew(ms), sm_spread(ms)
    return (
        (ds is not None and ds >= 1.20)
        or (ss is not None and ss >= 1.20)
        or (sp is not None and sp >= 20.0)
        or any(
            (m["gw_w"] is not None and m["gw_w"] >= 20.0)
            or (m["pw"] is not None and m["pw"] >= 20.0)
            or (m["aw"] is not None and m["aw"] >= 15.0)
            for m in ms
        )
    )
