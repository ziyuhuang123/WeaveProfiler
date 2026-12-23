"""Metric extraction and summary-digest helpers for deterministic diagnosis.

Responsible for: verifying summary byte digests against a seal file's `files`
map, normalizing cross-vendor software/hardware curves, and computing
warp-weighted wait, paired async depth, and skew summaries.
Not responsible for: calling sibling capabilities, ranking hypotheses, or CLI I/O.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from weaveprof.engine.formats import artifacts

_STG_TOKS = frozenset({"load", "lds", "smem", "l1", "l0", "copy", "staging", "gather"})
_STG_CATS = frozenset({"memory", "data"})
_SPLIT = re.compile(r"[^a-z0-9]+")


def check_summary_digest(out_dir: Path, raw_summary: bytes) -> str | None:
    """Return None when `raw_summary` matches the digest recorded in `seal.json`."""
    try:
        seal_obj = json.loads((out_dir / "seal.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        return f"seal.json unreadable during summary binding check: {err}"
    expected = (seal_obj.get("files") or {}).get(artifacts.SUMMARY)
    actual = f"sha256:{hashlib.sha256(raw_summary).hexdigest()}"
    if not isinstance(expected, str) or expected != actual:
        return "summary.json bytes changed relative to seal.json digest"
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


def warps_count(spec: Any) -> int:
    if not isinstance(spec, str) or not spec.strip():
        return 1
    tot = 0
    for part in (s.strip() for s in spec.split(",")):
        if "-" in part:
            lo, hi = part.split("-", 1)
            if lo.strip().isdigit() and hi.strip().isdigit():
                tot += max(1, int(hi) - int(lo) + 1)
                continue
        if part.isdigit():
            tot += 1
    return max(1, tot)


def extract_gpu(g: Mapping[str, Any], summary: Mapping[str, Any]) -> dict[str, Any]:
    """Extract normalized per-GPU software, hardware, and power signals."""
    hw = g.get("hardware") or {}
    align, raw_c = hw.get("alignment_confidence"), hw.get("curves") or {}
    usable = bool(hw.get("available")) and align != "rejected" and isinstance(raw_c, Mapping)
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

    busy = (g.get("sm") or {}).get("busy_pct") or {}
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

    phases = [p for p in (g.get("phases") or []) if isinstance(p, Mapping)]
    groups = [x for x in (g.get("groups") or []) if isinstance(x, Mapping)]
    gw_w, gw_m = _group_wait(groups)
    pw = _phase_wait(phases, groups)
    cshare = sum(num(p.get("self_pct")) or 0.0 for p in phases if p.get("category") == "compute")
    aw, adepth = _async_sig(g.get("async") or [])

    p_row = ((summary.get("power") or {}).get("gpus") or {}).get(str(g.get("gpu"))) or {}
    p_run = p_row.get("run_power_w") or {}
    pk, mn, lim = num(p_run.get("peak_w")), num(p_run.get("mean_w")), num(p_run.get("limit_w"))
    p_al = p_row.get("alignment_confidence")
    power = {
        "available": bool(p_row.get("available")) and p_al != "rejected",
        "decoupled": bool(p_row.get("decoupled")),
        "alignment_confidence": p_al,
        "peak_w": pk,
        "mean_w": mn,
        "limit_w": lim,
        "ratio": ratio(pk, lim),
    }
    return {
        "gpu": g.get("gpu"), "dur": dur, "win": win, "active": active, "act_pk": act_pk,
        "act_unit": act_unit, "vec": vec, "vec_pk": vec_pk, "eff": eff, "eff_pk": eff_pk,
        "eff_prov": eff_prov, "sm_busy": sm_hw if sm_hw is not None else smed,
        "smin": smin, "smed": smed, "smax": smax, "bw": bw, "bw_pk": bw_pk, "ltx": ltx,
        "lrx": lrx, "clk": clk, "clk_pk": clk_pk, "cmax": cmax, "cmax_pk": cmax_pk,
        "cratio": cratio, "cdrop": ratio(clk, clk_pk), "gw_w": gw_w, "gw_m": gw_m, "pw": pw,
        "cshare": cshare, "aw": aw, "adepth": adepth, "phases": phases, "groups": groups,
        "power": power, "hw_ok": hw_ok, "decoupled": bool(hw.get("decoupled")),
        "same_exec": hw.get("same_execution"), "align": align,
    }


def _group_wait(groups: list[Mapping[str, Any]]) -> tuple[float, float]:
    rows = [(pct(x.get("waiting_pct")), warps_count(x.get("warps"))) for x in groups]
    valid = [p for p, _ in rows if p is not None]
    if not valid:
        return 0.0, 0.0
    mx = max(valid)
    tot = sum(w for _, w in rows) or 1
    return (mx, mx) if len(groups) == 1 else (sum((p or 0.0) * w for p, w in rows) / tot, mx)


def _phase_wait(phases: list[Mapping[str, Any]], groups: list[Mapping[str, Any]]) -> float:
    tot_w = sum(warps_count(x.get("warps")) for x in groups) if groups else 0
    acc = 0.0
    for p in phases:
        if p.get("waiting") is True and (sp := pct(p.get("self_pct"))) is not None:
            if p.get("denominator_scope") == "group" and len(groups) >= 2 and tot_w > 0:
                acc += sp * min(1.0, warps_count(p.get("warps")) / tot_w)
            else:
                acc += sp
    return min(100.0, acc)


def _async_sig(ops: list[Any]) -> tuple[float, float | None]:
    bw, bd = 0.0, None
    for op in ops:
        for c in (op.get("consumers") or []) if isinstance(op, Mapping) else ():
            if not isinstance(c, Mapping):
                continue
            w = pct((c.get("exposed_wait") or {}).get("share_of_group_pct"))
            d = num((c.get("in_flight") or {}).get("mean"))
            if w is not None and (w > bw or (w == bw and d is not None and (bd is None or d < bd))):
                bw, bd = w, d
    return bw, bd


def dur_skew(ms: list[dict[str, Any]]) -> float | None:
    ds = [m["dur"] for m in ms if m["dur"] is not None and m["dur"] > 0.0]
    return ratio(max(ds), min(ds)) if len(ds) >= 2 else None


def sm_skew(ms: list[dict[str, Any]]) -> float | None:
    rs = [r for m in ms if m["smax"] is not None and m["smed"]
          and (r := ratio(m["smax"], m["smed"]))]
    return max(rs) if rs else None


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
            "sm_busy_skew": rnd(sm_skew(ms), 4)}


def confidence_level(ms: list[dict[str, Any]]) -> str:
    hw = [m for m in ms if m["hw_ok"]]
    if not hw:
        return "software_only"
    if any(m["decoupled"] or m["same_exec"] is False or m["power"]["decoupled"] for m in hw):
        return "decoupled_cross_run"
    if all(m["same_exec"] is True or (m["align"] == "ok" and not m["decoupled"]) for m in hw):
        return "same_execution"
    return "unverified_provenance"


def missing_signals(ms: list[dict[str, Any]]) -> list[str]:
    return [
        k for k, ok in (
            ("hardware_curves", any(m["hw_ok"] for m in ms)),
            ("sm_clock_mhz", any(m["clk"] is not None for m in ms)),
            ("memory_bw_pct", any(m["bw"] is not None for m in ms)),
            ("effective_compute_pct", any(m["eff"] is not None for m in ms)),
            ("power", any(m["power"]["available"] for m in ms)),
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
    ds, ss = dur_skew(ms), sm_skew(ms)
    return (
        (ds is not None and ds >= 1.20) or (ss is not None and ss >= 1.20)
        or any(m["gw_w"] >= 20.0 or m["pw"] >= 20.0 or m["aw"] >= 15.0 for m in ms)
    )
