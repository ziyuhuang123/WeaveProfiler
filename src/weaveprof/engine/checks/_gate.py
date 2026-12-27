"""Capability: evaluate Correctness CI and Performance CI gates on sealed runs.

Responsible for: comparing a candidate summary (and optional baseline summary) plus
seal verification results against `CiPolicy`, detecting thermal/power throttling to
avoid false-positive blocks, and rendering Markdown PR reports.
Not responsible for: invoking `seal.verify` or reading files from disk.
"""

from collections.abc import Mapping, Sequence
from typing import Any, Literal

from weaveprof.engine.formats.policy import (
    CiPolicy,
    GateCheckItem,
    GateResult,
    GateStatus,
)
from weaveprof.engine.formats.seal import Status, VerifyResult
from weaveprof.engine.formats.vocab import ExitCode

_COMPUTE_ALIASES = ("effective_tensor_pct", "effective_mfma_pct", "tensor_active_pct")
_Cat = Literal["correctness", "performance", "environment", "comparability"]


def _num(v: Any) -> float | None:
    return float(v) if isinstance(v, int | float) and not isinstance(v, bool) else None


def _row(
    cat: _Cat, name: str, status: GateStatus, thr: str, base: str | None = None,
    cand: str | None = None, detail: str | None = None, measured: dict[str, Any] | None = None,
) -> GateCheckItem:
    return GateCheckItem(
        category=cat, name=name, status=status, baseline=base, candidate=cand,
        threshold=thr, detail=detail, measured=measured or {},
    )


def _orig_us(s: Mapping[str, Any], basis: str | None = None) -> float | None:
    t = s.get("time") or {}
    kus = _num((t.get("kernel_us") or {}).get("orig"))
    cus = _num((t.get("call_us") or {}).get("orig_median"))
    if basis is not None:
        return kus if basis == "kernel" else cus
    return kus if kus is not None else cus


def _common_latency(
    base: Mapping[str, Any], cand: Mapping[str, Any]
) -> tuple[str | None, float | None, float | None]:
    """Original-run latency on a scope both summaries measured: kernel first, then call.

    A `None` basis with two values means each side timed a different scope, so the
    numbers are not comparable; a `None` value keeps the old skip behavior.
    """
    for basis in ("kernel", "call"):
        b, c = _orig_us(base, basis), _orig_us(cand, basis)
        if b is not None and c is not None:
            return basis, b, c
    return None, _orig_us(base), _orig_us(cand)


def _curve_mean(s: Mapping[str, Any], key: str) -> float | None:
    keys = _COMPUTE_ALIASES if key == "effective_compute_pct" else (key,)
    vals = []
    for gpu in s.get("per_gpu") or ():
        curves = (gpu.get("hardware") or {}).get("curves") or {}
        for k in keys:
            e = curves.get(k)
            if isinstance(e, Mapping) and (m := _num(e.get("mean"))) is not None:
                vals.append(m)
                break
    return sum(vals) / len(vals) if vals else None


def _wait_pct(s: Mapping[str, Any]) -> float | None:
    vals: list[float] = []
    for gpu in s.get("per_gpu") or ():
        for g in gpu.get("groups") or ():
            if (w := _num(g.get("waiting_pct"))) is not None:
                vals.append(w)
        by_role: dict[str, float] = {}
        for ph in gpu.get("phases") or ():
            if ph.get("waiting") is True and (sp := _num(ph.get("self_pct"))) is not None:
                r = str(ph.get("role") or "all")
                by_role[r] = by_role.get(r, 0.0) + sp
        vals.extend(by_role.values())
    return max(vals) if vals else None


def _sm_bal(s: Mapping[str, Any]) -> float | None:
    out = []
    for gpu in s.get("per_gpu") or ():
        b = (gpu.get("sm") or {}).get("busy_pct") or {}
        lo, hi = _num(b.get("min")), _num(b.get("max"))
        if lo is not None and hi is not None and hi > 0:
            out.append(lo / hi)
    return min(out) if out else None


def _mgpu_skew(s: Mapping[str, Any]) -> float | None:
    per_gpu = s.get("per_gpu") or ()
    if len(per_gpu) <= 1:
        return None
    durs = []
    for gpu in per_gpu:
        win = gpu.get("kernel_window_us")
        if isinstance(win, Sequence) and len(win) == 2:
            lo, hi = _num(win[0]), _num(win[1])
            if lo is not None and hi is not None and hi > lo:
                durs.append(hi - lo)
    return (max(durs) / min(durs)) if len(durs) > 1 and min(durs) > 0 else None


def _power_stats(s: Mapping[str, Any]) -> tuple[float | None, float | None, float | None]:
    pks, mns, lms = [], [], []
    for e in ((s.get("power") or {}).get("gpus") or {}).values():
        if not isinstance(e, Mapping):
            continue
        src = e.get("run_power_w") if isinstance(e.get("run_power_w"), Mapping) else e
        for k, dst, pos in (("peak_w", pks, False), ("mean_w", mns, False), ("limit_w", lms, True)):
            if (v := _num(src.get(k))) is not None and (not pos or v > 0):
                dst.append(v)
    avg = sum(mns) / len(mns) if mns else None
    return (max(pks) if pks else None, avg, min(lms) if lms else None)


def _phase_map(s: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Aggregate per-region semantic signatures (role, waiting, count) across GPUs."""
    out: dict[str, dict[str, Any]] = {}
    for gpu in s.get("per_gpu") or ():
        for ph in gpu.get("phases") or ():
            name = str(ph.get("name") or "")
            if not name:
                continue
            cnt = _num(ph.get("count"))
            if cnt is None:
                cnt = _num(ph.get("executions"))
            cur = out.get(name)
            if cur is None:
                out[name] = {
                    "role": ph.get("role"),
                    "waiting": bool(ph.get("waiting")),
                    "count": cnt,
                }
            elif cnt is not None:
                cur["count"] = (cur["count"] or 0.0) + cnt
    return out


def _probe_correspondence(
    cand: Mapping[str, Any], base: Mapping[str, Any], policy: CiPolicy
) -> tuple[tuple[str, ...], GateCheckItem]:
    """Verify cross-revision probe region correspondence before comparing region metrics."""
    b_map, c_map = _phase_map(base), _phase_map(cand)
    max_drift = policy.performance.max_event_count_ratio_drift
    bad: list[str] = []
    reasons: list[str] = []
    for name in sorted(set(b_map) | set(c_map)):
        if name not in c_map:
            bad.append(name)
            reasons.append(f"region '{name}' missing in candidate")
        elif name not in b_map:
            bad.append(name)
            reasons.append(f"region '{name}' newly added in candidate")
        else:
            b, c = b_map[name], c_map[name]
            if b["role"] != c["role"] or b["waiting"] != c["waiting"]:
                bad.append(name)
                reasons.append(
                    f"region '{name}' semantics changed (role {b['role']}->{c['role']}, "
                    f"waiting {b['waiting']}->{c['waiting']})"
                )
            elif (
                b["count"] is not None and c["count"] is not None
                and b["count"] > 0 and c["count"] >= 0
            ):
                ratio_drift = abs(c["count"] - b["count"]) / b["count"]
                if ratio_drift > max_drift:
                    bad.append(name)
                    reasons.append(
                        f"region '{name}' event count drifted {ratio_drift * 100:.1f}% "
                        f"({int(b['count'])}->{int(c['count'])})"
                    )
    status: GateStatus = "incomparable" if bad else "pass"
    item = _row(
        "comparability", "probe_correspondence", status,
        f"same regions/roles & count drift <= {max_drift * 100:.0f}%",
        base=f"{len(b_map)} regions", cand=f"{len(c_map)} regions",
        detail="; ".join(reasons) if reasons else "region identities and event counts align",
        measured={"incomparable_regions": bad, "baseline_regions": len(b_map),
                  "candidate_regions": len(c_map)},
    )
    return tuple(bad), item


def _throttle_check(
    cand: Mapping[str, Any], base: Mapping[str, Any] | None, policy: CiPolicy
) -> tuple[bool, str | None, GateCheckItem]:
    pp = policy.performance
    c_clk, c_max = _curve_mean(cand, "sm_clock_mhz"), _curve_mean(cand, "sm_clock_max_mhz")
    b_clk = _curve_mean(base, "sm_clock_mhz") if base is not None else None
    c_pk, c_mn, c_lim = _power_stats(cand)
    reasons: list[str] = []
    if c_clk is not None and b_clk is not None and b_clk > 0:
        drop = (b_clk - c_clk) / b_clk * 100.0
        if drop >= pp.clock_throttle_warn_drop_pct:
            reasons.append(f"clock dropped {drop:.1f}% ({b_clk:.0f}->{c_clk:.0f} MHz)")
    if (
        c_pk is not None and c_lim is not None and c_pk >= pp.power_cap_ratio_threshold * c_lim
        and c_clk is not None and c_max is not None and c_max > 0
        and c_clk < pp.throttle_clock_ratio_threshold * c_max
    ):
        reasons.append(f"power hit {c_pk:.0f}W/{c_lim:.0f}W cap, clock {c_clk:.0f}/{c_max:.0f} MHz")
    why = "; ".join(reasons) if reasons else None
    c_str = f"{c_clk:.0f} MHz" if c_clk is not None else "n/a"
    if c_mn is not None and c_lim is not None:
        peak = f"{c_pk:.0f}W" if c_pk is not None else "n/a"
        c_str += f" ({c_mn:.0f}W, peak {peak}/{c_lim:.0f}W)"
    meas = {"cand_clock_mhz": c_clk, "base_clock_mhz": b_clk, "cand_power_peak_w": c_pk}
    env_st: GateStatus = (
        ("retest_required" if pp.throttle_policy == "retest" else "warn_throttled")
        if why
        else "pass"
    )
    # An unmeasured peak is missing evidence, never a presumed hit of the power cap.
    headroom = (
        "power peak not measured; cap proximity unknown"
        if c_pk is None and c_mn is not None and c_lim is not None
        else "stable clock and power headroom"
    )
    item = _row(
        "environment", "clock_and_power", env_st,
        f"clock drop < {pp.clock_throttle_warn_drop_pct:.1f}%",
        base=f"{b_clk:.0f} MHz" if b_clk is not None else None, cand=c_str,
        detail=why or headroom, measured=meas,
    )
    return bool(why), why, item


def _correctness(
    cand: Mapping[str, Any], cv: VerifyResult | None, policy: CiPolicy,
    base: Mapping[str, Any] | None, bv: VerifyResult | None, base_src: bool,
) -> tuple[list[GateCheckItem], int]:
    items, cp = [], policy.correctness
    code = int(cand.get("code", ExitCode.STOP))
    raw = cand.get("checks") or {}
    bad = [k for k in ("output", "records", "overhead", "structure", "occupancy")
           if isinstance(raw.get(k), Mapping) and raw[k].get("pass") is False]
    ok = code == int(ExitCode.PASS) and not bad
    items.append(_row("correctness", "profile_checks", "pass" if ok else "fail",
                      "code == 0 and all blocking checks pass",
                      cand=f"code={code}" + (f" failed={bad}" if bad else ""),
                      detail=None if ok else f"profile failed ({bad or code})"))
    if cp.require_seal:
        ok = cv is not None and cv.code == ExitCode.PASS
        items.append(_row("correctness", "seal_integrity", "pass" if ok else "fail", "verify == 0",
                          cand="sealed" if ok else "unverified",
                          detail=None if ok else (cv.why if cv else "seal missing")))
    if base is not None and cp.require_baseline_seal:
        ok = bv is not None and (
            bv.code == ExitCode.PASS if base_src
            else {bv.produced, bv.signature, bv.required} == {Status.OK}
        )
        items.append(_row("correctness", "baseline_seal_integrity", "pass" if ok else "fail",
                          "baseline seal ok", base="sealed" if ok else "unverified",
                          detail=None if ok else (bv.why if bv else "baseline seal missing")))
    occ = (raw.get("occupancy") or {}).get("ctas_per_sm") or {}
    o0, o1 = _num(occ.get("orig")), _num(occ.get("inst"))
    if not cp.allow_occupancy_drop and o0 is not None and o1 is not None:
        ok = o1 >= o0
        items.append(_row("correctness", "occupancy_preserved", "pass" if ok else "fail",
                          "inst >= orig", cand=f"{int(o0)} -> {int(o1)} CTA/SM",
                          detail=None if ok else "instrumentation reduced CTA/SM occupancy"))
    if cp.require_main_instructions_preserved:
        mi = (raw.get("structure") or {}).get("main_instructions") or {}
        m0, m1 = _num(mi.get("orig")), _num(mi.get("inst"))
        if m0 is not None and m1 is not None:
            ok = m1 == m0
            items.append(_row("correctness", "main_instructions", "pass" if ok else "fail",
                              "inst == orig", cand=f"{int(m0)} -> {int(m1)} ops",
                              detail=None if ok else "main compute instruction count changed"))
    spills = int((cand.get("spill") or {}).get("loop_flags") or 0)
    ok = spills <= cp.max_loop_spill_flags
    items.append(_row("correctness", "loop_spill_budget", "pass" if ok else "fail",
                      f"<= {cp.max_loop_spill_flags}", cand=f"{spills} loop flags",
                      detail=None if ok else "added register spills inside hot loop"))
    return items, code


def evaluate_gate(
    candidate: Mapping[str, Any], candidate_verify: VerifyResult | None, policy: CiPolicy,
    *, baseline: Mapping[str, Any] | None = None, baseline_verify: VerifyResult | None = None,
    baseline_checked_sources: bool = False,
) -> GateResult:
    """Evaluate Correctness CI and Performance CI gates and return a `GateResult`."""
    items, cand_code = _correctness(
        candidate, candidate_verify, policy, baseline, baseline_verify, baseline_checked_sources,
    )
    throttled, why_thr, env_item = _throttle_check(candidate, baseline, policy)
    items.append(env_item)

    pp = policy.performance
    has_hw = any(
        bool((g.get("hardware") or {}).get("available")) for g in candidate.get("per_gpu") or ()
    )
    if pp.require_hardware:
        items.append(_row("performance", "hardware_present", "pass" if has_hw else "fail",
                          "hardware curves available", cand="available" if has_hw else "missing",
                          detail=None if has_hw else "hardware metrics unavailable"))
    rfail: GateStatus = (
        "retest_required"
        if (throttled and pp.throttle_policy == "retest")
        else "warn_throttled"
        if (throttled and pp.throttle_policy == "warn")
        else "fail"
    )
    incomp_regions: tuple[str, ...] = ()
    if baseline is not None:
        if pp.require_probe_correspondence:
            incomp_regions, corr_item = _probe_correspondence(candidate, baseline, policy)
            items.append(corr_item)
        basis, b_lat, c_lat = _common_latency(baseline, candidate)
        if basis is None and b_lat is not None and c_lat is not None:
            b_scope = "kernel" if _orig_us(baseline, "kernel") is not None else "call"
            c_scope = "kernel" if _orig_us(candidate, "kernel") is not None else "call"
            items.append(_row(
                "performance", "latency_regression", "incomparable",
                f"<= +{pp.max_latency_regression_pct:.1f}%",
                base=f"{b_lat:.1f} us ({b_scope})", cand=f"{c_lat:.1f} us ({c_scope})",
                detail=(f"baseline timed {b_scope} but candidate timed {c_scope}: "
                        "no common timing basis"),
                measured={"baseline_us": b_lat, "candidate_us": c_lat, "basis": None,
                          "baseline_basis": b_scope, "candidate_basis": c_scope},
            ))
        elif b_lat is not None and c_lat is not None and b_lat > 0:
            dp = (c_lat - b_lat) / b_lat * 100.0
            ok = dp <= pp.max_latency_regression_pct
            msg = (f"latency {dp:+.2f}% under suspected throttle ({why_thr}); retest cool"
                   if rfail in ("retest_required", "warn_throttled")
                   else f"uninstrumented latency regressed {dp:+.2f}%")
            items.append(_row("performance", "latency_regression", "pass" if ok else rfail,
                              f"<= +{pp.max_latency_regression_pct:.1f}%", base=f"{b_lat:.1f} us",
                              cand=f"{c_lat:.1f} us ({dp:+.2f}%)", detail=None if ok else msg,
                              measured={"baseline_us": b_lat, "candidate_us": c_lat,
                                        "delta_pct": round(dp, 3), "basis": basis}))
        for mkey, max_drop in pp.max_hw_drop_pp.items():
            bv, cv = _curve_mean(baseline, mkey), _curve_mean(candidate, mkey)
            if bv is not None and cv is not None:
                drop = bv - cv
                ok = drop <= max_drop
                msg = (f"{mkey} dropped {drop:.1f} pp under suspected throttle ({why_thr})"
                       if rfail in ("retest_required", "warn_throttled")
                       else f"{mkey} dropped by {drop:.1f} pp")
                items.append(_row("performance", f"hw_{mkey}", "pass" if ok else rfail,
                                  f"drop <= {max_drop:.1f} pp", base=f"{bv:.1f}%",
                                  cand=f"{cv:.1f}% ({cv - bv:+.1f} pp)", detail=None if ok else msg,
                                  measured={"baseline": bv, "candidate": cv,
                                            "drop_pp": round(drop, 3)}))
        bw, cw = _wait_pct(baseline), _wait_pct(candidate)
        if bw is not None and cw is not None:
            if incomp_regions:
                items.append(
                    _row(
                        "performance", "in_kernel_wait", "incomparable",
                        f"<= +{pp.max_wait_increase_pp:.1f} pp", base=f"{bw:.1f}%",
                        cand=f"{cw:.1f}% (skipped)",
                        detail=f"skipped: probe correspondence failed on {list(incomp_regions)}",
                    )
                )
            else:
                inc = cw - bw
                ok = inc <= pp.max_wait_increase_pp
                t_ov = (baseline.get("time") or {}).get("overhead_pct") or {}
                c_ov = (candidate.get("time") or {}).get("overhead_pct") or {}
                ov_b = abs(_num(t_ov.get("kernel")) or 0.0)
                ov_c = abs(_num(c_ov.get("kernel")) or 0.0)
                items.append(
                    _row(
                        "performance", "in_kernel_wait", "pass" if ok else "fail",
                        f"<= +{pp.max_wait_increase_pp:.1f} pp", base=f"{bw:.1f}%",
                        cand=f"{cw:.1f}% ({inc:+.1f} pp)",
                        detail=None if ok else f"in-kernel wait increased by {inc:+.1f} pp",
                        measured={
                            "baseline_pct": bw, "candidate_pct": cw,
                            "delta_pp": round(inc, 3),
                            "perturbation_bound_pct": round(ov_b + ov_c, 3),
                        },
                    )
                )

    if (c_bal := _sm_bal(candidate)) is not None:
        ok = c_bal >= pp.min_sm_balance_ratio
        b_bal = _sm_bal(baseline) if baseline is not None else None
        items.append(_row("performance", "sm_balance", "pass" if ok else "fail",
                          f">= {pp.min_sm_balance_ratio:.2f}",
                          base=f"{b_bal:.3f}" if b_bal is not None else None, cand=f"{c_bal:.3f}",
                          detail=None if ok else "SM tail imbalance below policy floor",
                          measured={"candidate_ratio": round(c_bal, 4)}))
    if (c_skew := _mgpu_skew(candidate)) is not None:
        ok = c_skew <= pp.max_multi_gpu_skew_ratio
        b_skew = _mgpu_skew(baseline) if baseline is not None else None
        items.append(_row("performance", "multi_gpu_skew", "pass" if ok else "fail",
                          f"<= {pp.max_multi_gpu_skew_ratio:.2f}x",
                          base=f"{b_skew:.2f}x" if b_skew is not None else None,
                          cand=f"{c_skew:.2f}x",
                          detail=None if ok else f"multi-GPU skew {c_skew:.2f}x exceeds budget",
                          measured={"candidate_skew": round(c_skew, 4)}))

    failed = tuple(i.name for i in items if i.status == "fail")
    retest_items = tuple(i.name for i in items if i.status == "retest_required")
    incomp_items = tuple(i.name for i in items if i.status == "incomparable")
    warnings = tuple(
        f"{i.name}: {i.detail}"
        for i in items
        if i.status in ("warn_throttled", "retest_required", "incomparable") and i.detail
    )
    if failed:
        if failed == ("profile_checks",) and cand_code == int(ExitCode.AGENT_CAN_FIX):
            code, decision = ExitCode.AGENT_CAN_FIX, "repair"
        else:
            code, decision = ExitCode.STOP, "block"
    elif retest_items:
        code, decision = ExitCode.STOP, "retest"
    elif incomp_items:
        code, decision = ExitCode.STOP, "inconclusive"
    else:
        code, decision = ExitCode.PASS, "pass"
    kernel = (candidate.get("kernel") or {}).get("name")
    device = (candidate.get("env") or {}).get("device")
    tag = decision.upper()
    line = (
        f"Gate {tag} (code={int(code)})"
        + (f" [{kernel} @ {device}]" if kernel else "")
        + (f": failed={list(failed)}" if failed else "")
        + (f" (retest: {why_thr})" if decision == "retest" else "")
        + (f" (incomparable={list(incomp_regions)})" if incomp_regions else "")
        + (f" (throttle warning: {why_thr})" if throttled and decision != "retest" else "")
    )
    return GateResult(
        code=code, decision=decision, passed=(decision == "pass"), kernel=kernel, device=device,
        throttle_suspected=throttled, throttle_reason=why_thr,
        incomparable_regions=incomp_regions, checks=tuple(items),
        failed_checks=failed, warnings=warnings, summary_line=line,
    )


def render_markdown(result: GateResult) -> str:
    """Format a `GateResult` as a Markdown gate summary table."""
    badge = {
        "pass": "PASS", "repair": "REPAIR REQUIRED", "retest": "RETEST REQUIRED",
        "inconclusive": "INCONCLUSIVE", "block": "BLOCKED",
    }[result.decision]
    lines = [
        f"### WeaveProfiler Gate — **{badge}** (`code={int(result.code)}`)", "",
        f"- Kernel: `{result.kernel or 'unknown'}` · Device: `{result.device or 'unknown'}`",
    ]
    if result.throttle_suspected:
        lines.append(f"- **Environment Notice**: Throttle suspected ({result.throttle_reason}).")
    if result.incomparable_regions:
        regs = list(result.incomparable_regions)
        lines.append(f"- **Comparability**: Probe correspondence changed on `{regs}`.")
    lines += [
        "", "| Category | Check | Baseline | Candidate | Threshold | Verdict |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    icons = {
        "pass": "PASS", "fail": "FAIL", "warn_throttled": "WARN (throttled)",
        "retest_required": "RETEST (throttled)", "incomparable": "INCOMPARABLE", "skip": "SKIP",
    }
    for i in result.checks:
        lines.append(
            f"| {i.category} | `{i.name}` | {i.baseline or '-'} | "
            f"{i.candidate or '-'} | {i.threshold} | {icons[i.status]} |"
        )
    if result.failed_checks:
        lines += ["", "**Blocking failures:**"]
        for i in result.checks:
            if i.status == "fail":
                lines.append(f"- `{i.name}`: {i.detail or 'failed'}")
    return "\n".join(lines) + "\n"
