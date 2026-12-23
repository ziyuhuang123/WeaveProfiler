"""Metric extraction and summary-digest helpers for deterministic diagnosis.

Responsible for: verifying summary byte digests against an authenticated digest
from `seal.verify()`, normalizing cross-vendor software/hardware curves, and
computing warp-weighted compute/wait shares, paired async depth, and skew.
Not responsible for: calling sibling capabilities, reading disk files, ranking
hypotheses, or CLI I/O.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import re
from collections.abc import Callable, Mapping
from typing import Any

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


def _is_uint(s: str) -> bool:
    return bool(s) and s.isascii() and s.isdigit()


def _warp_lanes(spec: Any) -> frozenset[int] | None:
    if not isinstance(spec, str) or not spec.strip():
        return None
    lanes: set[int] = set()
    for part in (s.strip() for s in spec.split(",")):
        if "-" in part:
            lo, hi = part.split("-", 1)
            lo_s, hi_s = lo.strip(), hi.strip()
            if _is_uint(lo_s) and _is_uint(hi_s):
                a, b = int(lo_s), int(hi_s)
                if 0 <= a <= b and b - a < 4096:
                    lanes.update(range(a, b + 1))
                    continue
                return None
        if _is_uint(part):
            lanes.add(int(part))
    return frozenset(lanes) if lanes else None


def warps_count(spec: Any) -> int:
    if not isinstance(spec, str) or not spec.strip():
        return 1
    tot = 0
    for part in (s.strip() for s in spec.split(",")):
        if "-" in part:
            lo, hi = part.split("-", 1)
            lo_s, hi_s = lo.strip(), hi.strip()
            if _is_uint(lo_s) and _is_uint(hi_s):
                tot += max(1, int(hi_s) - int(lo_s) + 1)
                continue
        if _is_uint(part):
            tot += 1
    return max(1, tot)


def extract_gpu(g: Mapping[str, Any], summary: Mapping[str, Any]) -> dict[str, Any]:
    """Extract normalized per-GPU software, hardware, and power signals."""
    hw = as_map(g.get("hardware"))
    raw_al, raw_c = hw.get("alignment_confidence"), hw.get("curves")
    align = raw_al if isinstance(raw_al, str) else None
    usable = hw.get("available") is True and align != "rejected" and isinstance(raw_c, Mapping)
    cs: Mapping[str, Any] = raw_c if usable else {}

    active, act_pk = curve(cs, "tensor_active_pct")
    act_unit = "tensor_active_pct" if active is not None else None
    if active is None:
        active, act_pk = curve(cs, "aic_mac_ratio")
        act_unit = "aic_mac_ratio" if active is not None else None
    vec, vec_pk = curve(cs, "aiv_vec_ratio")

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
    raw_groups = as_seq(g.get("groups"))
    groups = [x for x in raw_groups if isinstance(x, Mapping)]
    gw_w, gw_m, gw_complete = _group_wait(groups, total_groups=len(raw_groups))
    pw = _phase_share(phases, groups, lambda p: p.get("waiting") is True)
    cshare = _phase_share(
        phases, groups, lambda p: p.get("category") == "compute" and p.get("waiting") is not True
    )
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
        "eff_prov": eff_prov,
        "peak_comp": max((v for v in (eff, vec) if v is not None), default=None),
        "peak_act": max((v for v in (active, vec) if v is not None), default=None),
        "sm_busy": sm_hw if sm_hw is not None else smed,
        "smin": smin, "smed": smed, "smax": smax, "bw": bw, "bw_pk": bw_pk, "ltx": ltx,
        "lrx": lrx, "clk": clk, "clk_pk": clk_pk, "cmax": cmax, "cmax_pk": cmax_pk,
        "cratio": cratio, "cdrop": ratio(clk, clk_pk), "gw_w": gw_w, "gw_m": gw_m, "pw": pw,
        "cshare": cshare or 0.0, "aw": aw, "adepth": adepth, "wait_pct": wait_pct,
        "wait_complete": gw_complete,
        "phases": phases, "groups": groups, "power": power, "hw_ok": hw_ok,
        "decoupled": hw.get("decoupled") is True, "same_exec": hw.get("same_execution"),
        "align": align,
    }


def _group_wait(
    groups: list[Mapping[str, Any]], *, total_groups: int | None = None
) -> tuple[float | None, float | None, bool]:
    expected = len(groups) if total_groups is None else total_groups
    valid = [
        (p, warps_count(x.get("warps")))
        for x in groups
        if (p := pct(x.get("waiting_pct"))) is not None
    ]
    if not valid:
        return None, None, False
    complete = expected > 0 and len(valid) == expected
    mx = max(p for p, _ in valid)
    if expected == 1:
        return mx, mx, complete
    tot = sum(w for _, w in valid) or 1
    return sum(p * w for p, w in valid) / tot, mx, complete


def _phase_share(
    phases: list[Mapping[str, Any]],
    groups: list[Mapping[str, Any]],
    pred: Callable[[Mapping[str, Any]], bool],
) -> float | None:
    """Aggregate phase `self_pct` weighted by each phase's warp-lane share of the CTA."""
    group_map = {
        x["name"]: warps_count(x.get("warps"))
        for x in groups
        if isinstance(x.get("name"), str)
    }
    if groups:
        tot_w = sum(warps_count(x.get("warps")) for x in groups)
    else:
        union: set[int] = set()
        for p in phases:
            if (ls := _warp_lanes(p.get("warps"))) is not None:
                union.update(ls)
        tot_w = len(union)
    acc, seen = 0.0, False
    for p in phases:
        if not pred(p) or (sp := pct(p.get("self_pct"))) is None:
            continue
        seen = True
        pw_spec = p.get("warps")
        if isinstance(pw_spec, str) and pw_spec.strip() and tot_w > 0:
            w = min(1.0, warps_count(pw_spec) / tot_w)
        elif isinstance(p.get("group"), str) and p["group"] in group_map and tot_w > 0:
            w = min(1.0, group_map[p["group"]] / tot_w)
        elif p.get("denominator_scope") == "group" and len(groups) >= 2:
            w = 1.0 / len(groups)
        else:
            w = 1.0
        acc += sp * w
    return min(100.0, acc) if seen else None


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
    for m in ms:
        if m["eff_prov"] == "estimated_mean_product":
            out.append(f"gpu {m['gpu']}: effective_compute estimated from mean(active)*mean(f)/max")
        if m["power"]["peak_w"] is not None and not m["power"]["available"]:
            out.append(f"gpu {m['gpu']}: power is process-scope (not kernel-aligned); context only")
        if m["align"] in {"low", "rejected"}:
            out.append(f"gpu {m['gpu']}: hardware alignment_confidence={m['align']}")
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
