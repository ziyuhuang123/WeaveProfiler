"""The MCP server, tested through the official SDK's in-process client."""

import asyncio
import json
import time
from pathlib import Path

import pytest

from weaveprof import cli, doctor, pipeline, seal
from weaveprof.export import Selection
from weaveprof.formats.result import ProfileResult
from weaveprof.formats.seal import Status, VerifyResult
from weaveprof.formats.vocab import ExitCode, HardwareMode

mcp = pytest.importorskip("mcp", reason="the MCP SDK is only needed by `weaveprof mcp`")
Client = mcp.Client

from weaveprof import mcp_server  # noqa: E402 - needs the skip above


def asked(coroutine):
    """Run one exchange with the server in this process."""

    async def once():
        async with Client(mcp_server.server()) as client:
            return await coroutine(client)

    return asyncio.run(once())


def text_of(answer) -> str:
    (block,) = answer.content
    return block.text


def test_exactly_the_tools_whose_functions_exist_are_offered():
    tools = asked(lambda c: c.list_tools())
    assert sorted(tool.name for tool in tools.tools) == [
        "doctor",
        "export_trace",
        "plan",
        "profile",
        "verify",
    ]


def test_the_parameters_are_the_ones_the_interface_defines():
    tools = {tool.name: tool for tool in asked(lambda c: c.list_tools()).tools}
    profile = tools["profile"].input_schema
    assert sorted(profile["properties"]) == ["hardware", "input_dir", "out_dir", "source_dir"]
    assert sorted(profile["required"]) == ["hardware", "input_dir", "source_dir"]
    plan_tool = tools["plan"].input_schema
    assert sorted(plan_tool["properties"]) == ["include_diff", "input_dir", "source_dir"]
    assert sorted(plan_tool["required"]) == ["input_dir", "source_dir"]
    assert tools["doctor"].input_schema.get("properties", {}) == {}
    verify = tools["verify"].input_schema
    assert sorted(verify["properties"]) == ["out_dir", "source_dir"]
    assert sorted(verify["required"]) == ["out_dir", "source_dir"]
    exporting = tools["export_trace"].input_schema
    assert sorted(exporting["properties"]) == ["cta", "gpu", "out", "out_dir", "sm"]
    assert sorted(exporting["required"]) == ["out_dir"]


def test_the_three_ways_of_collecting_are_the_only_ones_offered():
    tools = {tool.name: tool for tool in asked(lambda c: c.list_tools()).tools}
    schema = json.dumps(tools["profile"].input_schema)
    for mode in HardwareMode:
        assert f'"{mode.value}"' in schema
    assert "auto" not in schema


def test_no_internal_sudo_flags_are_exposed_to_agents():
    tools = {tool.name: tool for tool in asked(lambda c: c.list_tools()).tools}
    for tool in tools.values():
        assert "known_full_sudo" not in json.dumps(tool.input_schema)
        assert "full_sudo" not in json.dumps(tool.input_schema)


ANSWER = ProfileResult(
    code=ExitCode.STOP,
    who="user",
    host="a-machine",
    out="/runs/kernel-1206-2242-3f9c",
    failed=(),
    flagged=0,
    read="feedback.json",
    files={"feedback.json": 1400},
)


def test_profile_answers_the_very_line_the_command_line_prints(monkeypatch):
    monkeypatch.setattr(pipeline, "profile", lambda *a, **k: ANSWER)
    answer = asked(
        lambda c: c.call_tool(
            "profile", {"source_dir": "/src", "input_dir": "/in", "hardware": "off"}
        )
    )
    assert text_of(answer) == ANSWER.line()
    assert answer.structured_content == json.loads(ANSWER.line())
    assert answer.is_error is False


def test_profile_hands_the_pipeline_what_the_command_line_hands_it(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(pipeline, "profile", lambda *a, **k: seen.append((a, k)) or ANSWER)
    arguments = {
        "source_dir": "~/src",
        "input_dir": "in",
        "hardware": "sudo",
        "out_dir": str(tmp_path / "out"),
    }
    asked(lambda c: c.call_tool("profile", arguments))
    cli.main(["profile", "~/src", "in", "--hardware", "sudo", "--out", str(tmp_path / "out")])
    assert len(seen) == 2 and seen[0] == seen[1]
    (source, inputs, hardware, out), rest = seen[0]
    assert (source, inputs) == (Path("~/src"), Path("in"))
    assert hardware is HardwareMode.SUDO and out == tmp_path / "out" and rest == {}


def test_a_call_that_fails_comes_back_the_same_way_as_on_the_command_line(tmp_path, capsys):
    inputs = tmp_path / "in"
    inputs.mkdir()
    (tmp_path / "src").mkdir()
    through_mcp = text_of(
        asked(
            lambda c: c.call_tool(
                "profile",
                {
                    "source_dir": str(tmp_path / "src"),
                    "input_dir": str(inputs),
                    "hardware": "off",
                    "out_dir": str(tmp_path / "out-mcp"),
                },
            )
        )
    )
    code = cli.main(
        [
            "profile",
            str(tmp_path / "src"),
            str(inputs),
            "--hardware",
            "off",
            "--out",
            str(tmp_path / "out-cli"),
        ]
    )
    through_cli = capsys.readouterr().out.strip().splitlines()[-1]
    one, two = json.loads(through_mcp), json.loads(through_cli)
    assert one["code"] == two["code"] == code != 0
    assert one.pop("out") != two.pop("out")
    assert one == two


def test_doctor_answers_the_very_line_the_command_line_prints(monkeypatch):
    facts = {"schema": 1, "host": "a-machine", "disk": {"exists": False}}
    monkeypatch.setattr(doctor, "doctor", lambda: facts)
    answer = asked(lambda c: c.call_tool("doctor"))
    assert text_of(answer) == doctor.line(facts)
    assert answer.structured_content == facts and answer.is_error is False


def test_doctor_failing_is_a_tool_error_with_secret_looking_values_masked(monkeypatch):
    monkeypatch.setenv("WEAVEPROF_API_KEY", "s3cret-value-not-to-be-repeated")

    def fails():
        raise ValueError("reading it printed s3cret-value-not-to-be-repeated")

    monkeypatch.setattr(doctor, "doctor", fails)
    answer = asked(lambda c: c.call_tool("doctor"))
    assert answer.is_error is True and answer.structured_content is None
    said = text_of(answer)
    assert "s3cret-value-not-to-be-repeated" not in said
    assert "[WEAVEPROF_API_KEY removed]" in said and "ValueError" in said


EDITED = VerifyResult(
    produced=Status.OK,
    supplied=Status.DIFFERS,
    signature=Status.OK,
    required=Status.OK,
    changed=(),
    missing=(),
    unexpected=(),
    stale=("probe.json:/sources/matmul.cu",),
    why="the source files have changed since this seal was written",
)


def test_verify_answers_the_very_line_the_command_line_prints(monkeypatch, capsys):
    monkeypatch.setattr(seal, "verify", lambda *a, **k: EDITED)
    answer = asked(lambda c: c.call_tool("verify", {"out_dir": "/runs/k", "source_dir": "/src"}))
    code = cli.main(["verify", "/runs/k", "/src"])
    through_cli = capsys.readouterr().out.strip().splitlines()[-1]
    assert text_of(answer) == through_cli
    assert answer.structured_content == json.loads(through_cli)
    assert answer.is_error is False
    assert code == ExitCode.AGENT_CAN_FIX
    assert answer.structured_content["code"] == ExitCode.AGENT_CAN_FIX


def test_verify_where_nothing_was_sealed_is_a_tool_error_both_ways(tmp_path, capsys):
    arguments = {"out_dir": str(tmp_path), "source_dir": str(tmp_path)}
    answer = asked(lambda c: c.call_tool("verify", arguments))
    assert answer.is_error is True and answer.structured_content is None
    assert "has been sealed" in text_of(answer)
    assert cli.main(["verify", str(tmp_path), str(tmp_path)]) == ExitCode.STOP
    printed = capsys.readouterr()
    assert "has been sealed" in printed.err and printed.out == ""


def test_export_trace_where_nothing_was_kept_is_a_tool_error_both_ways(tmp_path, capsys):
    arguments = {"out_dir": str(tmp_path), "sm": [3]}
    answer = asked(lambda c: c.call_tool("export_trace", arguments))
    assert answer.is_error is True and answer.structured_content is None
    assert "is not the artifact directory of a call" in text_of(answer)
    assert cli.main(["trace", str(tmp_path), "--sm", "3"]) == ExitCode.STOP
    printed = capsys.readouterr()
    assert "is not the artifact directory of a call" in printed.err and printed.out == ""
    assert not list(tmp_path.glob("*.perfetto-trace.gz"))


def test_export_trace_answers_the_very_line_the_command_line_prints(monkeypatch, capsys):
    made = {"path": "trace.gpu0.sm3.perfetto-trace.gz", "bytes": 4096, "covers": {}}
    monkeypatch.setattr(pipeline, "export_trace", lambda *a, **k: made)
    answer = asked(lambda c: c.call_tool("export_trace", {"out_dir": "/runs/k", "sm": [3]}))
    code = cli.main(["trace", "/runs/k", "--sm", "3"])
    through_cli = capsys.readouterr().out.strip().splitlines()[-1]
    assert text_of(answer) == through_cli
    assert answer.structured_content == json.loads(through_cli) == made
    assert answer.is_error is False and code == ExitCode.PASS


def test_export_trace_hands_the_pipeline_what_the_command_line_hands_it(monkeypatch, tmp_path):
    seen = []
    made = {"path": "x", "bytes": 1, "covers": {}}
    monkeypatch.setattr(pipeline, "export_trace", lambda *a: seen.append(a) or made)
    asked(lambda c: c.call_tool("export_trace", {"out_dir": "out", "sm": [3, 17], "gpu": 1}))
    cli.main(["trace", "out", "--sm", "3,17", "--gpu", "1"])
    assert len(seen) == 2 and seen[0] == seen[1]
    assert seen[0] == (Path("out"), 1, Selection(sms=(3, 17), ctas=None), None)

    seen.clear()
    custom = tmp_path / "custom.perfetto-trace.gz"
    asked(
        lambda c: c.call_tool(
            "export_trace", {"out_dir": "out", "cta": [0, 4], "out": str(custom)}
        )
    )
    cli.main(["trace", "out", "--cta", "0,4", "--out", str(custom)])
    assert len(seen) == 2 and seen[0] == seen[1]
    assert seen[0] == (Path("out"), 0, Selection(sms=None, ctas=(0, 4)), custom)


@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"sm": [3], "cta": [2]},
        {"sm": []},
        {"cta": []},
        {"sm": [3], "cta": []},
        {"sm": [], "cta": [2]},
    ],
    ids=["neither", "both", "empty-sm", "empty-cta", "sm-and-empty-cta", "empty-sm-and-cta"],
)
def test_export_trace_requires_exactly_one_non_empty_selection(extra, monkeypatch):
    called = []
    monkeypatch.setattr(pipeline, "export_trace", lambda *a: called.append(a) or {})
    answer = asked(lambda c: c.call_tool("export_trace", {"out_dir": "out", **extra}))
    assert answer.is_error is True and answer.structured_content is None
    assert called == []


def test_export_trace_refuses_out_inside_artifact_dir_and_preserves_artifacts(
    tmp_path, monkeypatch
):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    summary = artifacts / "summary.json"
    summary.write_text('{"sealed": true}\n', encoding="utf-8")

    link_dir = tmp_path / "link-to-artifacts"
    link_dir.symlink_to(artifacts)
    link_file = tmp_path / "link-to-summary.gz"
    link_file.symlink_to(summary)
    dangling_into = tmp_path / "dangling-into.gz"
    dangling_into.symlink_to(artifacts / "new.perfetto-trace.gz")

    monkeypatch.chdir(tmp_path)
    called = []
    monkeypatch.setattr(pipeline, "export_trace", lambda *a: called.append(a) or {})

    for bad_out in (
        "artifacts/summary.json",
        "artifacts/nested/trace.perfetto-trace.gz",
        "artifacts",
        str(summary),
        str(link_dir / "summary.json"),
        str(link_file),
        str(dangling_into),
    ):
        answer = asked(
            lambda c, target=bad_out: c.call_tool(
                "export_trace",
                {"out_dir": "artifacts", "sm": [3], "out": target},
            )
        )
        assert answer.is_error is True and answer.structured_content is None
        assert "out_dir" in text_of(answer) or "artifact" in text_of(answer)
    assert called == []
    assert summary.read_text(encoding="utf-8") == '{"sealed": true}\n'

    # Sibling directory with shared name prefix is allowed.
    sibling = tmp_path / "artifacts_out" / "trace.perfetto-trace.gz"
    monkeypatch.setattr(
        pipeline,
        "export_trace",
        lambda *a: called.append(a) or {"path": str(sibling), "bytes": 1, "covers": {}},
    )
    ok = asked(
        lambda c: c.call_tool(
            "export_trace",
            {"out_dir": "artifacts", "sm": [3], "out": str(sibling)},
        )
    )
    assert ok.is_error is False and len(called) == 1


def test_export_trace_default_out_refused_inside_artifacts_and_allowed_outside(
    tmp_path, monkeypatch
):
    artifacts = tmp_path / "artifacts"
    nested = artifacts / "sub"
    nested.mkdir(parents=True)
    summary = artifacts / "summary.json"
    summary.write_text('{"sealed": true}\n', encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()

    called = []
    made = {"path": "trace.gpu0.sm3.perfetto-trace.gz", "bytes": 1, "covers": {}}
    monkeypatch.setattr(pipeline, "export_trace", lambda *a: called.append(a) or made)

    # CWD is the artifact directory itself (out omitted).
    monkeypatch.chdir(artifacts)
    in_root = asked(lambda c: c.call_tool("export_trace", {"out_dir": ".", "sm": [3]}))
    assert in_root.is_error is True and in_root.structured_content is None

    # CWD is a subdirectory inside the artifact directory (out omitted).
    monkeypatch.chdir(nested)
    in_sub = asked(lambda c: c.call_tool("export_trace", {"out_dir": "..", "sm": [3]}))
    assert in_sub.is_error is True and in_sub.structured_content is None
    assert called == []

    # CWD is outside, but the default output filename is a symlink into artifacts.
    monkeypatch.chdir(outside)
    default_link = outside / "trace.gpu0.sm3.perfetto-trace.gz"
    default_link.symlink_to(summary)
    linked = asked(lambda c: c.call_tool("export_trace", {"out_dir": str(artifacts), "sm": [3]}))
    assert linked.is_error is True and linked.structured_content is None
    assert called == []
    assert summary.read_text(encoding="utf-8") == '{"sealed": true}\n'

    # Clean CWD outside artifacts allows omitted out and forwards None to pipeline.
    default_link.unlink()
    clean = asked(lambda c: c.call_tool("export_trace", {"out_dir": str(artifacts), "sm": [3]}))
    assert clean.is_error is False
    assert called == [(artifacts, 0, Selection(sms=(3,), ctas=None), None)]


class _Slow:
    """Stands in for a long-running profile call to exercise concurrency locking."""

    seconds = 0.6

    def __init__(self, *_: object) -> None:
        self.failed = ()
        self.notices: list[str] = []
        self.keep_work = False

    def run(self) -> ExitCode:
        time.sleep(self.seconds)
        return ExitCode.PASS


def test_a_second_profile_at_the_same_time_is_refused_at_once(monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline, "_Call", _Slow)
    (tmp_path / "src").mkdir()
    (tmp_path / "in").mkdir()

    def call(where: str):
        return {
            "source_dir": str(tmp_path / "src"),
            "input_dir": str(tmp_path / "in"),
            "hardware": "off",
            "out_dir": str(tmp_path / where),
        }

    async def both(client):
        return await asyncio.gather(
            client.call_tool("profile", call("out-1")),
            client.call_tool("profile", call("out-2")),
        )

    answers = asked(both)
    codes = sorted(json.loads(text_of(answer))["code"] for answer in answers)
    assert codes == [0, 2]
    refused = next(a for a in answers if json.loads(text_of(a))["code"] == 2)
    assert json.loads(text_of(refused))["who"] == "user"


def test_plan_tool_matches_cli_offline_without_lock_and_returns_structured_feedback(
    tmp_path, capsys, monkeypatch
):
    """MCP `plan` validates offline without GPUs or locks, supports include_diff, and returns
    structured Feedback JSON identical to `weaveprof plan` on agent/user rejections."""
    example = Path(__file__).parents[2] / "examples" / "quickstart-gemm"
    src, inp = example / "src", example / "input"

    # Works even while the profile lock is held and must never touch GPU detection.
    monkeypatch.setattr(
        pipeline,
        "detect_platform",
        lambda: (_ for _ in ()).throw(AssertionError("plan must not probe GPUs")),
    )
    with pipeline.OneCall():
        mcp_ok = asked(
            lambda c: c.call_tool(
                "plan", {"source_dir": str(src), "input_dir": str(inp), "include_diff": True}
            )
        )
    assert mcp_ok.is_error is False
    assert cli.main(["plan", str(src), str(inp), "--diff"]) == ExitCode.PASS
    cli_ok = capsys.readouterr().out.strip().splitlines()[-1]
    assert text_of(mcp_ok) == cli_ok
    assert mcp_ok.structured_content == json.loads(cli_ok)
    assert mcp_ok.structured_content["code"] == 0 and "diff" in mcp_ok.structured_content

    # Agent-fixable rejection -> code 1 structured Feedback JSON matching CLI.
    bad_in = tmp_path / "bad_in"
    bad_in.mkdir()
    (bad_in / "probe.json").write_text("{broken", encoding="utf-8")
    mcp_bad = asked(
        lambda c: c.call_tool("plan", {"source_dir": str(src), "input_dir": str(bad_in)})
    )
    assert mcp_bad.is_error is False
    assert cli.main(["plan", str(src), str(bad_in)]) == ExitCode.AGENT_CAN_FIX
    cli_bad = capsys.readouterr().out.strip().splitlines()[-1]
    assert text_of(mcp_bad) == cli_bad
    assert mcp_bad.structured_content == json.loads(cli_bad)
    assert mcp_bad.structured_content["code"] == 1
    assert mcp_bad.structured_content["problems"][0]["who"] == "agent"

    # User-stop rejection (e.g. goal.json red-line lock violation) -> code 2 Feedback JSON.
    locked_in = tmp_path / "locked_in"
    locked_in.mkdir()
    (locked_in / "probe.json").write_bytes((inp / "probe.json").read_bytes())
    (locked_in / "goal.json").write_text(
        json.dumps({"locked_kernel": "different_kernel"}), encoding="utf-8"
    )
    mcp_stop = asked(
        lambda c: c.call_tool("plan", {"source_dir": str(src), "input_dir": str(locked_in)})
    )
    assert mcp_stop.is_error is False
    assert cli.main(["plan", str(src), str(locked_in)]) == ExitCode.STOP
    cli_stop = capsys.readouterr().out.strip().splitlines()[-1]
    assert text_of(mcp_stop) == cli_stop
    assert mcp_stop.structured_content["code"] == 2
    assert mcp_stop.structured_content["problems"][0]["who"] == "user"
