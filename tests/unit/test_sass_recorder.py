"""The NVBit SASS runtime recorder's contract, without a GPU.

What the recorder does on a device is verified on real hardware. What is pinned here is
the part a static audit can decide: the layout it shares with the host reader, and the
guards whose absence produced the deterministic counterexamples of the SASS audit
(P0-1..P0-7, P1-2, P1-4, P1-5). Each test names the counterexample it refuses.
"""

import json
import os
import re
from pathlib import Path

import pytest

from weaveprof.backends.runtimes import cuda as runtime_pkg
from weaveprof.engine.formats import records

SOURCE = Path(runtime_pkg.__file__).parent / "wp_nvbit_tool.cu"
TEXT = SOURCE.read_text(encoding="utf-8")
DEVICE = TEXT.split("#else  // host half")[0]
HOST = TEXT.split("#else  // host half")[1]
REFUSE_INSTALL = (
    "if (!install(ctx, f, dev, name, stream)) { revoke(ctx, f, pending.token); return; }"
)
REVOKE = "nvbit_enable_instrumented(ctx, f, false)"


def defines(text: str) -> dict[str, int]:
    found = re.findall(
        r"^#define (WP_\w+) (0x[0-9a-fA-F]+|\d+)(?:u|ULL|ull)?\b", text, flags=re.MULTILINE
    )
    return {name: int(value, 0) for name, value in found}


def test_recorder_and_the_host_reader_agree_on_the_whole_layout():
    d = defines(TEXT)
    assert d["WP_BASE"] == records.BASE
    assert d["WP_STATE_OPEN"] == records.STATE_OPEN
    assert d["WP_STATE_CLOSED"] == records.STATE_CLOSED
    assert d["WP_FLAG_UNWRAPPED"] == records.FLAG_UNWRAPPED
    assert d["WP_FLAG_STALE"] == records.FLAG_STALE
    assert d["WP_TAG_OPEN"] == records.TAG_OPEN
    assert d["WP_TAG_CLOSE"] == records.TAG_CLOSE
    assert d["WP_TAG_CLOCK"] == records.TAG_CLOCK
    assert d["WP_FLAG_MIXED_LAUNCH"] == records.FLAG_MIXED_LAUNCH
    assert d["WP_INFO_FLAGS_"] == 7 and d["WP_INFO_OWNER_"] == 8
    assert d["WP_INFO_WORDS_"] == records._INFO_WORDS
    # The owner token is a 64-bit atomic: its place must be 8-byte aligned for every
    # segment size the build can choose (a segment is at least 16 bytes).
    assert (records.buffer_bytes(3, 1) - 4 * records._INFO_WORDS + 4 * d["WP_INFO_OWNER_"]) % 8 == 0


def test_p0_1_the_trailing_launch_metadata_is_inside_the_verified_range():
    """Audit P0-1: n_segments=1, segment_log2=17 puts info at exactly 2 MiB, so a 2 MiB
    mapping passed the old first-address-only check while info[0] wrote past its end."""
    assert "cuMemGetAddressRange_v2" in HOST
    assert "cuMemGetAccess(" not in HOST
    need = re.search(r"uint64_t need_bytes\(\) \{ return (.+); \}", HOST).group(1)
    assert "4ull * WP_INFO_WORDS_" in need
    one_segment_2mib = (1 << (17 + 4)) + 4 * records._INFO_WORDS
    assert one_segment_2mib > (1 << (17 + 4))  # the metadata is outside the old range
    # The driver's own range, not merely the descriptor's claim, must cover the need.
    assert "size >= need_bytes()" in HOST
    assert "base == (CUdeviceptr)WP_BASE" in HOST


def test_p0_1_the_allocation_descriptor_binds_run_process_and_device():
    assert 'field(text, "run_id") != g_run_id' in HOST
    assert 'field(text, "pid")' in HOST
    assert 'field(text, "gpu_uuid") != uuid' in HOST
    assert 'strtoull(field(text, "base").c_str(), nullptr, 0) != WP_BASE' in HOST
    assert "file_bytes < need_bytes() || !file_bid || !file_handle" in HOST
    assert "CU_POINTER_ATTRIBUTE_BUFFER_ID" in HOST
    assert "cuMemRetainAllocationHandle(&live_h, (void*)WP_BASE)" in HOST
    assert "live_bid == file_bid && retained && (uint64_t)live_h == file_handle" in HOST
    assert "alloc_ok(dev)" in HOST


def test_p0_1_every_refusal_after_enabling_revokes_the_instrumentation():
    """A bare `return` left a partially instrumented function enabled."""
    install = HOST.split("bool install(")[1].split("\nvoid reset_ordinals")[0]
    after = install.split("nvbit_enable_instrumented(ctx, f, true);")[1]
    for block in re.findall(r"\{[^{}]*return false;[^{}]*\}", after):
        assert "nvbit_enable_instrumented(ctx, f, false)" in block
    assert after.count("return false") == after.count("nvbit_enable_instrumented(ctx, f, false)")
    event = HOST.split("void nvbit_at_cuda_event(")[1]
    assert REFUSE_INSTALL in event


def test_p0_2_the_launch_ordinal_is_central_on_the_host_and_mutex_protected():
    """Audit P0-2: with target_launch=1 and two segments, L1 opened segment 0 and L2
    opened segment 1, splicing one timeline out of two dispatches."""
    assert "std::map<FuncKey, uint64_t> g_ord;" in HOST
    assert "pending.next_ord = g_ord[key] + 1ull;" in HOST
    assert "g_ord[key] = pending.next_ord;" in HOST
    assert "++g_ord" not in HOST
    assert "std::lock_guard<std::mutex> lk(g_mu);" in HOST
    event = HOST.split("void nvbit_at_cuda_event(")[1]
    assert "nvbit_set_at_launch" not in HOST
    assert "nvbit_add_call_arg_launch_val64" not in HOST
    assert event.index("CUresult token_rc = cuMemsetD32Async") < event.index(
        "g_launch_pending = pending;"
    )
    # The device never selects on its own per-segment count.
    assert "seen != target_launch" not in DEVICE
    assert "h[2] = seen + 1u" not in DEVICE
    assert "wp_sat_add(h + 2, 1u" in DEVICE  # h[2] is only a launches-seen tally
    assert "if (token == 0ull || !wp_claim(n_seg, cfg, token)) goto done;" in DEVICE


def test_p0_2_a_foreign_launch_cannot_write_into_an_open_segment():
    """Audit P1-1 interleaving: launch A opens nothing, launch B opens, A's probe and
    close then wrote B's segment without setting any flag."""
    assert "atomicCAS((unsigned long long*)owner, 0ull, (unsigned long long)token)" in DEVICE
    assert (
        "if (owner != token) { atomicOr(info + WP_INFO_FLAGS_, WP_FLAG_MIXED_LAUNCH); "
        "return false; }"
    ) in DEVICE
    assert (
        "if ((h[0] & WP_STATE_OPEN) != 0u && owner != 0ull) "
        "atomicOr(info + WP_INFO_FLAGS_, WP_FLAG_MIXED_LAUNCH);"
    ) in DEVICE
    for fn in ("wp_sass_probe", "wp_sass_close"):
        body = DEVICE.split(f"void {fn}(")[1].split("\n}")[0]
        assert "wp_owned(h, n_seg, cfg, token)" in body


def test_p0_2_a_warp_beyond_the_mapped_segments_flags_the_overflow():
    assert (
        "if (seg >= (uint64_t)n_seg) { atomicOr(wp_info(n_seg, cfg) + WP_INFO_FLAGS_, "
        "WP_FLAG_OVERFLOW); return false; }"
    ) in DEVICE
    assert DEVICE.count("wp_seg_ok(seg, n_seg, cfg)") == 3
    assert "(uint64_t)gridDim.x * gridDim.y * gridDim.z * w > n_seg" in DEVICE


def test_p0_3_the_digest_covers_every_instruction_not_only_the_pc_layout():
    """Audit P0-3: MOV/FADD/EXIT and MOV/FMUL/EXIT share name, count, first and last PC."""
    assert "for (Instr* ins : v)" in HOST
    canon = HOST.split("std::string digest_of(")[1].split("\nstd::string uuid_of")[0]
    assert "ins->getOffset()" in canon
    assert "trim(ins->getOpcode())" in canon  # FADD and FMUL differ here
    assert "ins->isPredNeg()" in canon  # @P0 and @!P0 differ here
    assert "branch_target(ins)" in canon
    assert "digest_of(pre) != g_func_digest" in HOST


def test_p0_3_exact_arch_and_every_site_and_exit_are_checked_before_enabling():
    install = HOST.split("bool install(")[1].split("\nvoid reset_ordinals")[0]
    before, after = install.split("nvbit_enable_instrumented(ctx, f, true);")
    assert "maj * 10 + min_v != g_sm" in before  # sm_103a is not sm_100
    assert "sm_v // 10" not in HOST and "/ 10) != " not in HOST
    # WP_TAG_CLOSE is inserted by the installation loop below, so requiring it here made
    # install() always return false and no launch was ever recorded.
    assert "if (g_rules[i].func == name && rule_hits[i] != 1) return false;" in before
    assert "if (!has_exit) return false;" in before
    assert "!tags.count(WP_TAG_CLOSE)" not in HOST
    assert "tags.insert(WP_TAG_CLOSE);" in before  # the installation loop registers it
    assert "const std::string oc = counts_json(pre" in before  # snapshot before enabling
    assert '(r.after ? "true" : "false")' in before and '(r.guarded ? "true" : "false")' in before
    assert "pre.size() != g_n_ins" in before
    assert "g_func_digest" in before
    assert after.strip().startswith("// What NVBit really exposes")


def test_p0_3_a_plan_without_metadata_or_a_foreign_digest_never_reaches_the_device():
    init = HOST.split("void nvbit_at_init()")[1].split("void nvbit_at_cuda_event")[0]
    assert "meta && !g_func.empty() && g_n_ins > 0" in init
    assert "Sha256 plan; plan.update(raw);" in init
    assert "raw.find('\\r')" in init and "if (ln.empty()) { bad = true; continue; }" in init
    assert 'g_func_digest == env("WP_SASS_FUNC_DIGEST")' in init
    assert 'std::to_string(g_sm) == env("WP_SASS_EXPECTED_SM")' in init
    assert "g_plan_digest == want" in init
    assert "g_valid = !bad && meta" in init
    assert "g_valid = !g_rules.empty()" not in HOST


def test_p0_4_the_manifest_name_carries_run_id_pid_and_gpu_uuid():
    """Audit P0-4 counterexample A: two GPUs of one PID both wrote .wp_sass_runtime.<pid>.json."""
    assert 'g_runtime + "." + g_run_id + "." + std::to_string(pid) + "." + uuid + ".json"' in HOST
    assert (
        'const std::string tmp = it->second.dst + "." + '
        'std::to_string((long)getpid()) + ".tmp";'
    ) in HOST
    assert "std::rename(tmp.c_str(), it->second.dst.c_str()) != 0" in HOST
    install = HOST.split("bool install(")[1].split("void reset_ordinals")[0]
    assert "std::rename" not in install and "launch_committed" not in install
    assert '\\"launch_committed\\":true' in HOST
    assert '\\"launch_ordinal\\":" << ordinal' in HOST
    assert '\\"launch_token\\":" << token' in HOST
    assert '"run_id":"' not in HOST  # the run id is the one this run was handed, not a literal
    assert 'json_str(g_run_id)' in HOST and 'json_str(uuid)' in HOST


def test_p0_5_no_instruction_is_ever_synthesized_from_a_resource_delta():
    """Audit P0-5: local_bytes delta was turned into STL counts and into STL ops."""
    assert '\\"local_bytes_delta\\":" << (ilocal-olocal)' in HOST
    counts = HOST.split("std::string counts_json(")[1].split("\nvoid add_consts")[0]
    assert 'if (mn == "STL") *stl += 1;' in counts
    assert 'if (mn == "LDL") *ldl += 1;' in counts
    assert "m[mn] += 1;" in counts  # every count comes from one real instruction
    assert "+ sb" not in HOST and "max(1," not in HOST and "Op(" not in HOST
    assert '\\"inst_binary_observed\\":' in HOST
    assert "post.size() != pre_n || inst_fd != g_func_digest" in HOST
    assert all("WP" + tag not in TEXT for tag in ("DBG", "DIAG", "TRACE"))
    assert '\\"inst_func_digest\\":" << json_str(inst_fd)' in HOST
    assert '\\"inserted_open\\":" << inserted_open' in HOST
    assert '\\"inserted_close\\":" << inserted_close' in HOST
    assert '\\"inst_stl\\":" << istl' in HOST and '\\"orig_stl\\":" << ostl' in HOST


def test_p1_2_the_lowest_active_lane_records_and_predicated_sites_are_guarded():
    assert "__activemask()" in DEVICE
    assert "if (wp_lane() == leader) {" in DEVICE
    assert "__syncwarp(active);" in DEVICE
    assert "atomicExch(live + seg, active);" in DEVICE
    assert "if (lane != 0u) return" not in DEVICE
    install = HOST.split("bool install(")[1]
    assert install.count("nvbit_add_call_arg_guard_pred_val(ins)") == 2  # guarded probe + EXIT
    assert "if (r.guarded) nvbit_add_call_arg_guard_pred_val(ins);" in install


def test_p1_2_a_guarded_site_elects_the_lowest_lane_whose_predicate_holds():
    """Audit P1-2: returning on `!pred` before `__activemask()` left lane 0 elected even
    when the guard excluded it, so a predicated probe recorded nothing at all."""
    assert "if (!pred) return;" not in DEVICE
    for fn in ("wp_sass_probe", "wp_sass_close"):
        body = DEVICE.split(f"void {fn}(")[1].split("\n}")[0]
        lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
        assert lines[1] == (
            "uint32_t active = __activemask(); uint32_t lanes = __ballot_sync(active, pred != 0);"
        )
        assert "wp_lane() != (uint32_t)(__ffs((int)lanes) - 1)) return;" in body
        assert body.index("__ballot_sync") < body.index("wp_seg(cfg)")


def test_p1_4_counters_saturate_and_the_byte_offset_is_checked_in_64_bits():
    """Audit P1-4: h[1] starting at 3 wrapped to 3 after 2**32 probes, reading as zero."""
    assert "uint32_t want = (old > WP_SAT - n) ? WP_SAT : old + n" in DEVICE
    assert "atomicOr(flags, WP_FLAG_OVERFLOW)" in DEVICE
    assert "h[1] = idx + 1u" not in DEVICE and "h[3] += 1u" not in DEVICE
    assert (
        "16ull * (((uint64_t)seg << log2) | idx) + 16ull > ((uint64_t)n_seg << wp_shift(cfg))"
    ) in DEVICE
    assert "const uint64_t off = 16ull * cur;" in DEVICE


def test_p1_4_an_anchor_reserves_both_records_and_the_cursor_is_64_bit():
    """wp_anchor writes r[0..7] = 32 bytes. A 16-byte bound let the buffer's last anchor
    write past the mapping, and a 32-bit cursor wrapped on a large segment layout."""
    assert "void wp_anchor(uint64_t cur, uint32_t tag, uint32_t n_seg, uint32_t cfg)" in DEVICE
    assert "if (off + 32ull > ((uint64_t)n_seg << wp_shift(cfg))) return;" in DEVICE
    assert "off + 16ull" not in DEVICE
    assert "r[6] = WP_TAG_CLOCK; r[7] = 0u;" in DEVICE


def test_p0_2_every_segment_index_and_shift_is_computed_in_64_bits():
    """`seg << log2` on a uint32 wraps to 0 once a segment layout passes 4 GiB, so two
    warps write the same bytes; `cta * w` wraps the same way on a large grid."""
    assert "uint64_t wp_seg(uint32_t cfg)" in DEVICE
    assert "return (uint64_t)cta * (uint64_t)w + (uint64_t)(tid >> 5);" in DEVICE
    assert "(uint64_t)gridDim.x * (blockIdx.y + (uint64_t)gridDim.y * blockIdx.z)" in DEVICE
    assert "bool wp_seg_ok(uint64_t seg, uint32_t n_seg, uint32_t cfg)" in DEVICE
    assert "uint32_t* wp_hdr(uint64_t seg, uint32_t cfg)" in DEVICE
    assert "(seg << log2)" not in DEVICE.replace("((uint64_t)seg << log2)", "")
    assert DEVICE.count("((uint64_t)seg << log2)") == 4
    for fn in ("wp_sass_open", "wp_sass_probe", "wp_sass_close"):
        assert "const uint64_t seg = wp_seg(cfg);" in DEVICE.split(f"void {fn}(")[1]


def test_p0_1_the_helper_hands_over_the_exact_mapped_size(tmp_path, monkeypatch):
    """The injector cannot ask the helper what it mapped: the descriptor carries the
    driver's granularity-rounded size, not the request, and lands by atomic rename."""
    from weaveprof import runonce

    class Core:
        def base(self):
            return records.BASE

        def mapped_size(self):
            return (1 << 21) + 4096

    prefix, uuid = tmp_path / ".wp_sass_alloc", "ab" * 16
    monkeypatch.setenv(runonce.ALLOC_ENV, str(prefix))
    monkeypatch.setenv(runonce.RUN_ID_ENV, "run42")
    runonce._alloc_descriptor({"buffer_bytes": 1 << 21}, Core(), {"device": {"uuid": uuid}})
    path = Path(f"{prefix}.{os.getpid()}.{uuid}.json")
    assert json.loads(path.read_text()) == {
        "run_id": "run42", "pid": os.getpid(), "gpu_uuid": uuid,
        "base": records.BASE, "bytes": (1 << 21) + 4096,
        "buffer_id": 0, "alloc_handle": 0, "clear_seq": 0,
    }
    assert not list(tmp_path.glob("*.tmp"))
    assert 'g_alloc + "." + pid + "." + uuid + ".json"' in HOST
    for src in (runonce._SOURCE, runonce._HIP_SOURCE):
        assert "unsigned long long wp_mapped_size(void)" in src.read_text()


def test_the_recorder_asset_is_the_source_the_runtime_builder_compiles():
    from weaveprof.backends.runtimes.cuda import sass_nvbit

    assert sass_nvbit.TOOL == "wp_nvbit_tool.cu" and sass_nvbit.source() == TEXT


def test_p1_5_g_done_is_registered_only_after_a_full_install_and_is_invalidated():
    """Audit P1-5: g_done.insert ran before verification, so a failed first install was
    never retried, and a reused handle after module unload skipped installation."""
    event = HOST.split("void nvbit_at_cuda_event(")[1]
    assert REFUSE_INSTALL in event
    assert "g_done[ctx].insert(f);" in event
    assert event.index("if (!install(") < event.index("g_done[ctx].insert(f);")
    assert "API_CUDA_cuCtxDestroy_v2" in event
    assert "API_CUDA_cuModuleUnload" in event and "API_CUDA_cuLibraryUnload" in event
    assert "erase_context(ctx);" in event and "erase_func(key);" in event


def test_p1_5_the_host_ordinals_restart_when_the_helper_clears_the_buffer():
    event = HOST.split("void nvbit_at_cuda_event(")[1]
    assert "API_CUDA_cuMemsetD8_v2" in event
    assert "dstDevice == (CUdeviceptr)WP_BASE" in event
    assert "reset_ordinals(ctx);" in event


@pytest.mark.parametrize("guard", [
    "co > 1u", "nseg == 0u", "log2 < 3u || log2 > 30u", "wpc < 1u || wpc > 64u",
    "((uint64_t(nseg) << log2) >= (1ULL << 32))",
])
def test_the_constants_keep_every_numeric_guard_of_the_layout(guard):
    assert guard in HOST


def test_p0_n2_a_partial_predicated_exit_never_closes_the_warp():
    """Audit P0-N2: with only some lanes taking a predicated EXIT, closing the whole warp
    dropped every later probe of the surviving lanes and truncated the timeline."""
    body = DEVICE.split("void wp_sass_close(")[1].split("\n}")[0]
    assert "uint32_t prev = atomicAnd(live + seg, ~lanes);" in body
    assert "if ((prev & ~lanes) != 0u) return;" in body
    assert body.index("atomicAnd") < body.index("WP_STATE_CLOSED")
    assert "lanes != active" not in body
    probe = DEVICE.split("void wp_sass_probe(")[1].split("\n}")[0]
    assert "lanes != active" not in probe


def test_p0_1_every_launch_rechecks_the_allocation_even_when_already_installed():
    """Audit P0-1: a g_done hit skipped alloc_ok, so an unmapped-and-remapped buffer kept
    being written as if it were still the mapping the helper described."""
    event = HOST.split("void nvbit_at_cuda_event(")[1]
    assert "} else if (!alloc_ok(dev)) {" in event
    branch = event.split("} else if (!alloc_ok(dev)) {")[1].split("\n")[0]
    assert "revoke(ctx, f, pending.token); return;" in branch
    assert "nvbit_enable_instrumented(ctx, f, false)" in HOST.split("void revoke(")[1]
    assert "g_done[ctx].erase(f);" in HOST.split("void revoke(")[1]
    alloc = event.index("} else if (!alloc_ok(dev))")
    assert alloc < event.index("CUresult token_rc = cuMemsetD32Async", alloc)


def test_p0_2_ordinals_reset_only_after_a_successful_memset_and_owner_is_read_atomically():
    """Audit P0-2: any memset targeting WP_BASE reset ordinals before the call succeeded,
    and owner mixed an atomicCAS write with a plain read."""
    event = HOST.split("void nvbit_at_cuda_event(")[1]
    memset = event.split("API_CUDA_cuMemsetD8_v2 ||")[1].split("\n    }")[0]
    assert "is_exit && status != nullptr && *status == CUDA_SUCCESS" in memset
    assert "p->uc == 0" in memset and "p->N == mapped_bytes" in memset
    assert "cseq > g_clear_seq[ctx]" in memset
    assert "cuMemsetD8Async" not in event
    assert "atomicAdd((unsigned long long*)(info + WP_INFO_OWNER_), 0ull)" in DEVICE
    assert "*reinterpret_cast<uint64_t*>(info + WP_INFO_OWNER_)" not in DEVICE


def test_p1_4_the_segment_index_and_the_probe_slot_bound_are_explicit():
    """Audit P1-4: `cta * w` in 32 bits wraps on a large grid, and the probe cursor had no
    independent in-segment upper bound beside the byte-offset check."""
    assert "return (uint64_t)cta * (uint64_t)w + (uint64_t)(tid >> 5);" in DEVICE
    assert "if (seg >= (uint64_t)n_seg)" in DEVICE
    probe = DEVICE.split("void wp_sass_probe(")[1].split("\n}")[0]
    assert "wp_reserve(h + 1, 1u, cap)" in probe
    assert "if (old > cap || need > cap - old) return 0u;" in DEVICE
    assert "uint32_t old = atomicAdd(p, 0u);" in DEVICE
    assert "wp_sat_add(h + 1, 1u" not in probe.split("uint64_t cyc")[0].split("if (co)")[0]


def test_p1_5_context_destroy_invalidates_all_state_but_module_unload_is_scoped():
    """A reused CUfunction handle must re-verify without resetting unrelated functions."""
    event = HOST.split("void nvbit_at_cuda_event(")[1]
    assert "is_exit && status != nullptr && *status == CUDA_SUCCESS" in event
    assert "if (cbid == API_CUDA_cuCtxDestroy_v2) { erase_context(ctx); return; }" in event
    cleanup = HOST.split("void erase_context(")[1].split("void revoke(")[0]
    assert "reset_ordinals(ctx);" in cleanup
    assert "g_done.erase(ctx); g_clear_seq.erase(ctx);" in cleanup
    assert "cuMemFree(lit->second);" in cleanup and "g_live.erase(ctx);" in cleanup
    unload = event.split("const bool by_module")[1].split("return;")[0]
    assert "for (const auto& kv : g_mod) if (kv.second == unloaded)" in unload
    assert "for (const auto& kv : g_lib) if (kv.second == unloaded)" in unload
    assert "g_clear_seq.erase" not in unload and "g_done.erase(ctx)" not in unload


def test_p1_5_teardown_preserves_committed_manifests():
    cleanup = HOST.split("void erase_context(")[1].split("void revoke(")[0]
    assert "if (!it->second.committed) unlink(it->second.dst.c_str());" in cleanup
    assert "it = g_pending.erase(it);" in cleanup


def test_p0_1_alloc_descriptor_clear_sequence_precedes_zero_and_unlink_precedes_unmap(
    tmp_path, monkeypatch,
):
    from weaveprof import runonce

    prefix, uuid = tmp_path / "alloc", "ab" * 16
    path = Path(f"{prefix}.{os.getpid()}.{uuid}.json")
    events = []

    class Core:
        def open(self):
            return {"uuid": uuid, "ordinal": 0}

        def sync(self, context):
            pass

        def map(self, nbytes):
            events.append("map")

        def base(self):
            return records.BASE

        def mapped_size(self):
            return 4096

        def buffer_id(self):
            return 17

        def alloc_handle(self):
            return 19

        def zero(self):
            events.append(("zero", json.loads(path.read_text())["clear_seq"]))

        def unmap(self):
            events.append(("unmap", path.exists()))

    core = Core()
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({
        "calls": 2, "out_dir": str(tmp_path / "out"), "lib_dir": str(tmp_path / "lib"),
        "buffer_bytes": 4096,
    }))
    monkeypatch.setattr(runonce, "_core", lambda *a, **k: core)
    monkeypatch.setattr(runonce, "_ran", False)
    monkeypatch.setenv(runonce.PLAN, str(plan))
    monkeypatch.setenv(runonce.ALLOC_ENV, str(prefix))
    monkeypatch.setenv(runonce.RUN_ID_ENV, "run-life")
    runonce.run(lambda: None, outputs={})
    assert [e for e in events if isinstance(e, tuple) and e[0] == "zero"] == [
        ("zero", 1), ("zero", 2),
    ]
    assert ("unmap", False) in events and not path.exists()


def test_p0_r3_1_context_launches_are_serialized_and_default_streams_include_thread():
    event = HOST.split("void nvbit_at_cuda_event(")[1]
    entry = event.split("if (!is_exit) {")[1].split("g_launch_pending = pending;")[0]
    assert "std::set<CUcontext> g_ctx_inflight;" in HOST
    assert "if (g_ctx_tainted.count(ctx) || g_ctx_inflight.count(ctx)) {" in entry
    assert "taint_context(ctx); return;" in entry
    assert entry.index("g_ctx_inflight.insert(ctx);") < entry.index("pending.next_ord")
    assert event.index("g_ctx_inflight.erase(ctx);") < event.index("g_ord[key] = pending.next_ord;")
    assert "#include <thread>" in HOST
    assert "std::pair<CUstream, std::thread::id>> g_last_stream;" in HOST
    assert "current{stream, std::this_thread::get_id()}" in entry
    assert "g_last_stream[ctx] != current && cuCtxSynchronize()" in entry
    assert entry.index("cuCtxSynchronize()") < entry.index("cuMemsetD32Async")


def test_p0_r4_2_context_taint_is_irreversible_and_commit_binds_clear_sequence():
    taint = HOST.split("void taint_context(")[1].split("void erase_func(")[0]
    assert "g_ctx_tainted.insert(ctx);" in taint
    assert "for (CUfunction f : g_done[ctx]) nvbit_enable_instrumented(ctx, f, false);" in taint
    assert "for (const auto& dst : g_ctx_dsts[ctx]) unlink(dst.c_str());" in taint
    assert "unlink(it->second.dst.c_str()); it = g_pending.erase(it);" in taint
    assert "g_commit_seqs[ctx].clear();" in taint
    cleanup = HOST.split("void erase_context(")[1].split("void revoke(")[0]
    assert "g_ctx_tainted.erase(ctx);" in cleanup
    assert HOST.count("g_ctx_tainted.erase(ctx);") == 1
    event = HOST.split("void nvbit_at_cuda_event(")[1]
    zero = event.split("API_CUDA_cuMemsetD8_v2 ||")[1].split("API_CUDA_cuLibraryGetKernel")[0]
    assert "if (g_ctx_tainted.count(ctx)) { taint_context(ctx); return; }" in zero
    assert "pending.clear_seq = g_clear_seq[ctx];" in event
    assert "pending.clear_seq != g_clear_seq[ctx]" in event
    revoke = HOST.split("void revoke(")[1].split("bool commit(")[0]
    assert "token != 0 || (it != g_pending.end() && it->second.committed)" in revoke
    assert "taint_context(ctx); return;" in revoke
    commit = HOST.split("bool commit(")[1].split("\n}")[0]
    assert "seq != clear_seq" in commit
    assert (
        "if (!seqs.empty() && seq <= seqs.back()) { taint_context(ctx); return false; }"
        in commit
    )
    assert "if (!wrote || std::rename" in commit and "out.close(); wrote = !out.fail();" in commit


def test_r3_2_module_and_library_unload_use_only_real_ownership():
    install = HOST.split("bool install(")[1].split("void reset_ordinals")[0]
    assert "std::map<CUfunction, CUlibrary> g_kernel_lib;" in HOST
    assert "std::map<FuncKey, CUlibrary> g_lib;" in HOST
    assert "std::set<FuncKey> g_owner_unknown;" in HOST
    first = install.index("cuFuncGetModule(&mod, f)")
    second = install.index("cuKernelGetLibrary(&lib, reinterpret_cast<CUkernel>(f))")
    assert first < second < install.index("g_kernel_lib.count(f)")
    assert install.index("g_kernel_lib.count(f)") < install.index("g_owner_unknown.insert(key)")
    event = HOST.split("void nvbit_at_cuda_event(")[1]
    assert "API_CUDA_cuLibraryGetKernel" in event
    assert "g_kernel_lib[reinterpret_cast<CUfunction>(*p->pKernel)] = p->library;" in event
    unload = event.split("const bool by_module")[1].split("return;")[0]
    assert "kv.first.first == ctx" not in unload
    assert "reinterpret_cast<cuLibraryUnload_params*>(params)->library" in unload
    assert "it->second == unloaded) it = g_kernel_lib.erase(it);" in unload
    assert "taint_context(key.first); erase_func(key);" in unload
    assert "g_clear_seq.erase" not in unload and "g_commit_seqs.erase" not in unload


def test_p0_r3_2_zero_revokes_every_manifest_but_keeps_commit_history():
    event = HOST.split("void nvbit_at_cuda_event(")[1]
    zero = event.split("API_CUDA_cuMemsetD8_v2 ||")[1].split("if (!g_valid)")[0]
    assert "for (const auto& dst : g_ctx_dsts[ctx]) unlink(dst.c_str());" in zero
    assert "entry.second.committed = false;" in zero
    assert "g_commit_seqs.erase" not in zero and "g_clear_seq.erase" not in zero
    assert "g_ctx_dsts[ctx].insert(dst);" in HOST and "cuFuncGetModule(&mod, f)" in HOST


def test_p0_r3_3_commit_history_is_ordered_unique_and_serialized():
    commit = HOST.split("bool commit(")[1].split("\n}")[0]
    assert (
        "if (!seqs.empty() && seq <= seqs.back()) { taint_context(ctx); return false; }"
        in commit
    )
    assert '\\"clear_seq\\":" << seq' in commit
    assert '\\"committed_clear_seqs\\":" << history.str()' in commit
    assert commit.index("std::rename") < commit.index("seqs.push_back(seq);")


def test_p0_3_constant_false_branches_have_no_target_and_open_synchronizes_all_lanes():
    assert "ins->isPredNeg() && ins->getPredNum() == 7) return -1;" in HOST
    opened = DEVICE.split("void wp_sass_open(")[1].split("\n}")[0]
    assert "return;" not in opened
    assert opened.index("atomicOr(h, WP_STATE_OPEN);") < opened.index("__syncwarp(active);")


def test_p0_r4_launch_tokens_use_one_coherent_per_context_device_state_buffer():
    assert (
        "return (uint64_t)atomicAdd(reinterpret_cast<unsigned long long*>(state_ptr), 0ull);"
        in DEVICE
    )
    for fn in ("wp_sass_open", "wp_sass_probe", "wp_sass_close"):
        body = DEVICE.split(f"void {fn}(")[1].split("\n}")[0]
        assert "const uint64_t token = wp_read_token(state_ptr);" in body
    for fn in ("wp_sass_open", "wp_sass_close"):
        body = DEVICE.split(f"void {fn}(")[1].split("\n}")[0]
        assert "reinterpret_cast<uint32_t*>(state_ptr + 8ull)" in body
    install = HOST.split("bool install(")[1].split("void reset_ordinals")[0]
    assert "(2ull + (uint64_t)g_nseg) * sizeof(uint32_t)" in install
    assert "cuMemsetD8Async(live, 0, bytes, stream)" in install
    assert install.count("nvbit_add_call_arg_const_val64") == 3
    event = HOST.split("void nvbit_at_cuda_event(")[1]
    assert "std::pair<CUstream, std::thread::id>> g_last_stream;" in HOST
    assert "std::map<CUcontext, bool> g_has_stream;" in HOST
    assert "g_last_stream[ctx] != current && cuCtxSynchronize()" in event
    assert "cuMemsetD32Async(g_live[ctx], (uint32_t)pending.token, 1, stream)" in event
    assert "cuMemsetD32Async(g_live[ctx] + 4, (uint32_t)(pending.token >> 32), 1, stream)" in event
    assert "cuMemcpyHtoDAsync" not in event
    cleanup = HOST.split("void erase_context(")[1].split("void revoke(")[0]
    assert "g_last_stream.erase(ctx); g_has_stream.erase(ctx);" in cleanup
