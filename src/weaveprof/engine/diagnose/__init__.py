"""Capability: deterministic, evidence-based bottleneck diagnosis.

Responsible for: ranking deterministic bottleneck hypotheses with explicit
measurement-backed counter-evidence (Exclusion Rules) across compute,
memory/conflict, sync-wait, load-imbalance, and power/clock throttling.
Not responsible for: calling sibling capabilities, running GPU code, modifying
artifact directories, calling LLMs, or estimating end-to-end speedup.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from weaveprof.engine.diagnose import _metrics as dm
from weaveprof.engine.diagnose._metrics import check_summary_digest, extract_gpu

SCHEMA = 1
_SEV = {"high": 0, "medium": 1, "low": 2}

__all__ = ["SCHEMA", "check_summary_digest", "diagnose", "extract_gpu"]


def _names(phases: list[Mapping[str, Any]], pred=None) -> list[str]:
    return [
        p["name"] for p in phases
        if isinstance(p.get("name"), str) and (pred is None or pred(p))
    ]


def diagnose(summary: Mapping[str, Any], probe: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Analyse an already-verified summary mapping and return a deterministic report."""
    kernel = summary.get("kernel")
    kname = kernel.get("name") if isinstance(kernel, Mapping) else None
    base: dict[str, Any] = {
        "schema": SCHEMA,
        "status": "diagnosed",
        "evidence_confidence": "software_only",
        "kernel": kname if isinstance(kname, str) else None,
        "observed_metrics": {},
        "candidates": [],
        "missing_signals": [],
        "notes": [],
    }
    schema = summary.get("schema")
    if type(schema) is not int or schema != SCHEMA:
        base["status"] = "rejected_unsealed"
        base["notes"] = [f"unsupported summary schema {schema!r}; expected integer {SCHEMA}"]
        return base
    code = summary.get("code")
    if type(code) is not int or code != 0:
        base["status"] = "rejected_unsealed"
        base["notes"] = ["summary code is not integer 0; nothing is diagnosed"]
        return base

    ms = [
        dm.extract_gpu(g, summary)
        for g in dm.as_seq(summary.get("per_gpu"))
        if isinstance(g, Mapping)
    ]
    ms.sort(key=lambda m: (0, f"{m['gpu']:08d}") if type(m["gpu"]) is int else (1, str(m["gpu"])))
    base["observed_metrics"] = dm.observed_summary(ms)
    base["evidence_confidence"] = dm.confidence_level(ms)
    base["missing_signals"] = dm.missing_signals(ms)
    base["notes"] = dm.collect_notes(ms, base["evidence_confidence"])

    cands = _detect(ms)
    if not any(m["hw_ok"] for m in ms) and not dm.has_strong_software(ms) and not cands:
        base["status"] = "insufficient_evidence"
        base["notes"].append(
            "no usable hardware curves and no strong software bottleneck; cannot attribute cause"
        )
        return base

    cands.sort(
        key=lambda c: (
            _SEV[c["severity"]],
            -(
                c["quantified_indicator"]["value"]
                if c["quantified_indicator"]["value"] is not None
                else -1.0
            ),
            c["type"],
            c["subtype"],
            c["scope"],
        )
    )
    base["candidates"] = cands
    if not cands:
        base["notes"].append("no bottleneck threshold was crossed by the recorded evidence")
    return base


def _cand(
    tp: str, sub: str, sev: str, sc: str, aff: list[str], ev: dict[str, Any],
    excl: list[dict[str, str]], val: float | None, metric: str, kind: str,
    note: str, acts: list[str], fals: str,
) -> dict[str, Any]:
    return {
        "type": tp, "subtype": sub, "severity": sev, "affected_phases": aff, "scope": sc,
        "evidence": ev, "excluded_explanations": excl,
        "quantified_indicator": {
            "metric": metric, "value": dm.rnd(val), "unit": "percent", "kind": kind, "note": note,
        },
        "priority_actions": acts, "falsification_check": fals,
    }


def _excl(hyp: str, ctr: str) -> dict[str, str]:
    return {"hypothesis": hyp, "counter_evidence": ctr}


def _detect(ms: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in ms:
        sc = f"gpu_{m['gpu']}"
        out += _power_clock(m, sc) + _sync_wait(m, sc) + _memory(m, sc) + _compute(m, sc)
    return out + _imbalance(ms)


def _power_clock(m: Mapping[str, Any], sc: str) -> list[dict[str, Any]]:
    r, dr, pw = m["cratio"], m["cdrop"], m["power"]
    clk_low = r is not None and r <= 0.85
    clk_drop = dr is not None and dr <= 0.85
    pwr_lim = pw["available"] and pw["ratio"] is not None and pw["ratio"] >= 0.95
    tr = [t for cond, t in (
        (clk_low, f"mean/max clock ratio {r or 0:.3f} <= 0.85"),
        (clk_drop, f"intra-kernel clock ratio {dr or 0:.3f} <= 0.85"),
        (pwr_lim, f"aligned power peak {pw['peak_w']}W >= 0.95 * limit {pw['limit_w']}W"),
    ) if cond]
    if not tr:
        return []
    clk_trig = clk_low or clk_drop
    crs = [x for x in (r if clk_low else None, dr if clk_drop else None) if x is not None]
    val = (
        max(0.0, (1.0 - min(crs)) * 100.0)
        if clk_trig
        else (pw["ratio"] * 100.0 if pw["ratio"] is not None else None)
    )
    sev = "high" if (clk_trig and val is not None and val >= 20.0) else "medium"
    aff = (
        [
            p["name"] for p in m["phases"]
            if isinstance(p.get("name"), str)
            and (pr := dm.ratio(
                dm.num(dm.as_map(p.get("hardware")).get("sm_clock_mhz")),
                dm.num(dm.as_map(p.get("hardware")).get("sm_clock_max_mhz")),
            )) is not None
            and pr <= 0.85
        ]
        if m["hw_ok"] and clk_trig else []
    ) or _names(m["phases"])
    act, eff = m["active"], m["eff"]
    excl = (
        [_excl("raw_active_alone_proves_full_throughput",
               f"raw active {act:.1f}% masks depressed clocks (effective {eff:.1f}%)")]
        if act is not None and eff is not None and act >= 75.0 and act - eff >= 10.0 else []
    )
    ev = {
        "sm_clock_mhz": {"mean": dm.rnd(m["clk"]), "peak": dm.rnd(m["clk_pk"])},
        "sm_clock_max_mhz": {"mean": dm.rnd(m["cmax"]), "peak": dm.rnd(m["cmax_pk"])},
        "clock_ratio": dm.rnd(r, 4), "clock_drop_ratio": dm.rnd(dr, 4),
        "power": pw, "triggers": tr,
    }
    return [_cand(
        "power_clock_throttled", "clock_below_max" if clk_trig else "power_at_limit",
        sev, sc, aff, ev, excl, val,
        "sm_clock_mhz" if clk_trig else "power_limit_ratio",
        "clock_deficit_pct" if clk_trig else "power_limit_pct",
        (
            "relative frequency deficit below boost/peak clock (not a direct speedup guarantee)"
            if clk_trig else "aligned board power peak as percentage of power limit"
        ),
        ["verify power limit and thermal headroom before micro-tuning instructions",
         "lock or raise clocks where supported and re-measure"],
        "re-run with raised/locked clocks; runtime dropping in step with clock confirms throttling",
    )]


def _sync_wait(m: Mapping[str, Any], sc: str) -> list[dict[str, Any]]:
    gw, pw, aw, dp = m["gw_w"], m["pw"], m["aw"], m["adepth"]
    tr = [t for cond, t in (
        (gw is not None and gw >= 20.0, f"global warp-time waiting {gw or 0:.1f}% >= 20%"),
        (pw is not None and pw >= 20.0, f"disjoint waiting-phase share {pw or 0:.1f}% >= 20%"),
        (aw is not None and aw >= 15.0, f"async exposed wait {aw or 0:.1f}% >= 15% (depth={dp})"),
    ) if cond]
    if not tr:
        return []
    ws = max(v for v in (gw, pw, aw) if v is not None)
    hi_c = m["peak_act"] is not None and m["peak_act"] >= 75.0
    sev = ("medium" if ws >= 35.0 else "low") if hi_c else ("high" if ws >= 40.0 else "medium")
    comp = m["peak_comp"]
    excl = (
        [_excl("compute_saturated_by_instructions",
               f"warps wait {ws:.1f}% while effective compute is {comp:.1f}%")]
        if comp is not None and comp < 65.0 else []
    )
    ev = {
        "group_waiting_weighted_pct": dm.rnd(gw), "group_waiting_max_pct": dm.rnd(m["gw_m"]),
        "waiting_phase_self_pct": dm.rnd(pw), "async_exposed_wait_pct": dm.rnd(aw),
        "async_paired_in_flight_depth": dm.rnd(dp), "triggers": tr,
    }
    return [_cand(
        "sync_wait_bound", "barrier_or_async_wait", sev, sc,
        _names(m["phases"], lambda p: p.get("waiting") is True), ev, excl, ws,
        "waiting_pct", "waiting_share_pct", "observed warp waiting share",
        ["reduce barrier frequency or keep intermediates in registers to remove mid-tile syncs",
         "deepen async pipeline (double/multi-buffer) or rebalance producer/consumer warps"],
        "remove/defer barrier or deepen pipeline: both wait share and runtime should drop",
    )]


def _memory(m: Mapping[str, Any], sc: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    sb, comp, act, bw = m["sm_busy"], m["peak_comp"], m["peak_act"], m["bw"]
    stg = [
        p for p in m["phases"]
        if isinstance(p.get("name"), str)
        and dm.is_staging(p)
        and (dm.pct(p.get("self_pct")) or 0.0) >= 35.0
    ]
    ca = (
        sb is not None and sb >= 80.0 and comp is not None and comp < 40.0
        and (bw is None or bw < 50.0)
    )
    cb = bool(stg) and bw is not None and bw < 50.0 and (act is None or act < 75.0)
    if ca or cb:
        val = (sb - comp) if ca else max(dm.pct(p.get("self_pct")) or 0.0 for p in stg)
        sev = "high" if val >= 40.0 or (comp is not None and comp < 25.0) else "medium"
        aff = (
            [p["name"] for p in stg]
            or _names(m["phases"], lambda p: p.get("category") == "compute")
        )
        excl = []
        if bw is not None and bw < 50.0:
            excl.append(_excl("hbm_bandwidth_wall", f"measured memory_bw_pct is {bw:.1f}% (<50%)"))
        if comp is not None and comp < 40.0 and sb is not None:
            excl.append(_excl(
                "compute_saturated_by_instructions",
                f"SM/CUs busy {sb:.1f}% while effective compute is {comp:.1f}%",
            ))
        ev = {
            "sm_busy_pct": dm.rnd(sb), "effective_compute_pct": dm.rnd(comp),
            "memory_bw_pct": dm.rnd(bw),
            "staging_phases": [
                {"name": p["name"], "self_pct": dm.rnd(dm.pct(p.get("self_pct")))} for p in stg
            ],
        }
        if ca:
            note = (
                "gap between busy CUs and effective compute with measured low off-chip traffic"
                if bw is not None else "gap with unmeasured off-chip HBM (cannot rule out DRAM)"
            )
        else:
            note = f"staging phase share {val:.1f}% with measured low external bandwidth"
        out.append(_cand(
            "memory_or_conflict_bound", "on_chip_memory_or_conflict", sev, sc, aff, ev, excl, val,
            "sm_busy_minus_effective_compute_pct" if ca else "staging_phase_self_pct",
            "utilization_gap_pct" if ca else "phase_share_pct", note,
            ["add shared-memory (LDS) padding or XOR swizzle to eliminate bank conflicts",
             "vectorize global/shared loads (128-bit) or double-buffer on-chip staging"],
            "pad/swizzle shared memory: effective compute rises and runtime drops at similar HBM",
        ))
    if bw is not None and bw >= 65.0 and (comp is None or comp < 65.0):
        excl = (
            [_excl("compute_saturated_by_instructions",
                   f"measured HBM {bw:.1f}% while effective compute is {comp:.1f}%")]
            if comp is not None and comp < 65.0 else []
        )
        out.append(_cand(
            "memory_or_conflict_bound", "hbm_bandwidth_bound", "high" if bw >= 85.0 else "medium",
            sc, _names(m["phases"], dm.is_staging),
            {"memory_bw_pct": dm.rnd(bw), "effective_compute_pct": dm.rnd(comp)}, excl, bw,
            "memory_bw_pct", "bandwidth_util_pct", "observed off-chip HBM bandwidth utilization",
            ["increase tile size / cache blocking to boost arithmetic intensity and data reuse",
             "coalesce global memory accesses and use 128-bit vectorized loads"],
            "enlarge tile reuse: HBM pressure and uninstrumented runtime both drop",
        ))
    return out


def _compute(m: Mapping[str, Any], sc: str) -> list[dict[str, Any]]:
    eff, vec, pk, r, bw, wt = (
        m["eff"], m["vec"], m["peak_comp"], m["cratio"], m["bw"], m["wait_pct"]
    )
    if not (
        m["cshare"] is not None and m["cshare"] >= 50.0
        and pk is not None and pk >= 65.0 and r is not None and r >= 0.90
        and (wt is None or wt < 15.0) and (bw is None or bw < 65.0)
    ):
        return []
    excl: list[dict[str, str]] = []
    if m["wait_complete"] and wt is not None:
        excl.append(_excl("sync_wait_bound", f"combined warp/async waiting is {wt:.1f}% (<15%)"))
    if bw is not None:
        excl.append(_excl("hbm_bandwidth_wall", f"measured memory_bw_pct is {bw:.1f}% (<65%)"))
    vec_dom = vec is not None and (eff is None or vec > eff)
    ev = {
        "effective_compute_pct": dm.rnd(eff), "vec_active_pct": dm.rnd(vec),
        "clock_ratio": dm.rnd(r, 4), "memory_bw_pct": dm.rnd(bw),
        "waiting_pct": dm.rnd(wt), "compute_share_pct": dm.rnd(m["cshare"]),
    }
    return [_cand(
        "compute_bound", "vector_compute_roof" if vec_dom else "compute_roof", "low", sc,
        _names(m["phases"], lambda p: p.get("category") == "compute"), ev, excl, 100.0 - pk,
        m["vec_unit"] if vec_dom else "effective_compute_pct", "unused_capacity_pct",
        "unused nominal compute capacity at near-boost clock",
        ["reduce algorithmic FLOPs or use higher-throughput math instructions"],
        "reduce math instruction count: runtime should scale down proportionally",
    )]


def _imbalance(ms: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    sk = dm.dur_skew(ms)
    if sk is not None and sk >= 1.15:
        out.append(_cand(
            "load_imbalance", "multi_gpu_skew", "high" if sk >= 1.5 else "medium", "multi_gpu", [],
            {"duration_skew": dm.rnd(sk, 4),
             "durations_us": {str(m["gpu"]): dm.rnd(m["dur"]) for m in ms}},
            [_excl("single_sm_local_compute_only", f"cross-GPU duration skew is {sk:.2f}x")],
            (1.0 - 1.0 / sk) * 100.0, "kernel_window_us", "multi_gpu_tail_gap_pct",
            "fractional duration gap (1 - min/max) across GPUs",
            ["rebalance sharding / expert routing across GPUs",
             "check whether the slowest GPU is thermally or power throttled"],
            "equalize work per GPU: max GPU duration falls toward the mean",
        ))
    for m in ms:
        mx, med, mn = m["smax"], m["smed"], m["smin"]
        if mx is None or med is None:
            continue
        r = dm.ratio(mx, med) if med > 0.0 else None
        sp = (mx - mn) if mn is not None else 0.0
        if (r is None or r < 1.20) and sp < 20.0:
            continue
        val = max(sp, (1.0 - med / mx) * 100.0) if mx > 0.0 else sp
        sev = "high" if sp >= 40.0 or (r is not None and r >= 1.5) else "medium"
        r_txt = f", ratio {r:.2f}x" if r is not None else ""
        out.append(_cand(
            "load_imbalance", "sm_busy_skew", sev, f"gpu_{m['gpu']}", [],
            {"sm_busy_pct": {"min": dm.rnd(mn), "median": dm.rnd(med), "max": dm.rnd(mx)},
             "skew_ratio": dm.rnd(r, 4)},
            [_excl("single_sm_local_compute_only",
                   f"SM/CU busy spans {mn}%..{mx}% (median {med}%{r_txt})")],
            val, "sm_busy_pct", "sm_busy_spread_pct", "observed SM/CU busy spread",
            ["rebalance CTA/tile scheduling or persistent-kernel work stealing across SMs/CUs"],
            "balance tiles across SMs/CUs: busy spread narrows and runtime falls",
        ))
    return out
