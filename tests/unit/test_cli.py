"""The command line: subcommand parsing, exit statuses, and delegation.

Statuses 0 to 3 match ExitCode, so nothing else may exit with 1 or 2:
a bad command line exits with 64, an unexpected exception with 3.
"""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from weaveprof.engine.formats import seal as seal_format
from weaveprof.engine.formats.feedback import Problem, Rejected
from weaveprof.engine.formats.seal import Status
from weaveprof.engine.formats.vocab import Action, Check, ExitCode
from weaveprof.integrations import cli

ROOT = Path(__file__).parents[2]


def test_help_lists_every_command(capsys):
    with pytest.raises(SystemExit) as exit_:
        cli.main(["--help"])
    assert exit_.value.code == 0
    text = capsys.readouterr().out
    for name in ("profile", "plan", "doctor", "verify", "trace", "clean", "mcp", "install"):
        assert name in text
    assert "hook" not in text


def test_verify_prints_what_can_be_claimed_and_the_object_last(monkeypatch, capsys):
    """The word is "matches its seal", never "verified"; the JSON object goes last."""
    whole = seal_format.VerifyResult(
        produced=Status.OK,
        supplied=Status.OK,
        signature=Status.OK,
        required=Status.OK,
        changed=(),
        missing=(),
        unexpected=(),
        stale=(),
        why=None,
    )
    monkeypatch.setattr(cli.seal, "verify", lambda out_dir, source_dir: whole)
    assert cli.main(["verify", "out", "src"]) == ExitCode.PASS
    printed = capsys.readouterr().out.splitlines()
    assert printed[0].startswith("out matches its seal")
    assert "verified" not in printed[0].lower()
    assert json.loads(printed[-1])["signature"] == "ok"


def test_verify_prints_the_reason_instead_when_there_is_one(monkeypatch, capsys):
    changed = seal_format.VerifyResult(
        produced=Status.DIFFERS,
        supplied=Status.OK,
        signature=Status.OK,
        required=Status.OK,
        changed=("records.bin",),
        missing=(),
        unexpected=(),
        stale=(),
        why="the artifact directory is not what the seal says it was",
    )
    monkeypatch.setattr(cli.seal, "verify", lambda out_dir, source_dir: changed)
    assert cli.main(["verify", "out", "src"]) == ExitCode.STOP
    printed = capsys.readouterr().out.splitlines()
    assert printed[0] == changed.why
    assert json.loads(printed[-1])["changed"] == ["records.bin"]


def test_a_directory_nobody_sealed_is_status_2_not_the_engine_failing(tmp_path, capsys):
    assert cli.main(["verify", str(tmp_path), str(tmp_path)]) == ExitCode.STOP
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "has been sealed" in captured.err and "Traceback" not in captured.err


def test_any_crash_is_status_3_with_the_message_last(monkeypatch, capsys):
    def crash():
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(cli.doctor, "doctor", crash)
    assert cli.main(["doctor"]) == ExitCode.INTERNAL
    last = capsys.readouterr().err.strip().splitlines()[-1]
    assert last == "weaveprof: internal error: RuntimeError: disk on fire"


@pytest.mark.parametrize(
    "argv",
    [
        ["profile", "src", "input"],
        ["profile", "src", "input", "--hardware", "auto"],
        ["plan", "src"],
        ["plan", "src", "input", "--unknown"],
        ["doctor", "--no-sudo"],
        ["hook", "--agent", "qwen"],
        ["trace", "out"],
        ["trace", "out", "--sm", "1", "--cta", "2"],
        ["install", "--agent", "other"],
        [],
    ],
    ids=[
        "no-hardware",
        "bad-hardware",
        "plan-missing-input",
        "plan-unknown-flag",
        "removed-no-sudo",
        "removed-hook",
        "trace-nothing",
        "trace-both",
        "bad-agent",
        "empty",
    ],
)
def test_bad_arguments_exit_outside_the_result_codes(argv, capsys):
    with pytest.raises(SystemExit) as exit_:
        cli.main(argv)
    assert exit_.value.code == cli.USAGE_ERROR == 64
    assert exit_.value.code not in set(ExitCode)
    assert "usage: weaveprof" in capsys.readouterr().err


def test_the_real_process_exits_with_these_statuses():
    def status(*argv):
        code = "import sys; from weaveprof.integrations.cli import main; sys.exit(main())"
        return subprocess.run([sys.executable, "-c", code, *argv], capture_output=True).returncode

    assert status("--help") == 0
    assert status("verify", "out", "src") == 2  # nothing there has been sealed
    assert status("trace", "out", "--sm", "3") == 2  # nothing there kept any records
    assert status("profile", "src") == 64
    assert status("plan", "src") == 64


def test_doctor_prints_the_facts_as_one_line(monkeypatch, capsys):
    monkeypatch.setattr(cli.doctor, "doctor", lambda: {"schema": 1, "ok": True})
    assert cli.main(["doctor"]) == ExitCode.PASS
    printed = capsys.readouterr().out.splitlines()
    assert printed == [json.dumps({"schema": 1, "ok": True}, separators=(",", ":"))]


def test_mcp_serves_until_the_host_closes_it():
    from weaveprof.integrations import mcp_server

    served = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(mcp_server, "serve", lambda: served.append(1))
        assert cli.main(["mcp"]) == ExitCode.PASS
    assert served == [1]


def test_clean_says_how_much_it_freed(monkeypatch, capsys):
    monkeypatch.setattr(cli.pipeline, "clean", lambda: (4096, None))
    assert cli.main(["clean"]) == ExitCode.PASS
    assert capsys.readouterr().out.strip() == "4096 bytes freed"


def test_clean_that_was_refused_says_why_and_stops(monkeypatch, capsys):
    monkeypatch.setattr(cli.pipeline, "clean", lambda: (0, "a call is running"))
    assert cli.main(["clean"]) == ExitCode.STOP
    printed = capsys.readouterr()
    assert printed.out == "" and printed.err.strip() == "a call is running"


AS_ON_THAT_MACHINE = '''# Simulate running off PYTHONPATH without MCP SDK or weaveprof metadata.
import importlib.metadata as metadata
import sys

sys.modules["mcp"] = None


def gone(name, *rest):
    raise metadata.PackageNotFoundError(name)


if "--no-metadata" in sys.argv:
    sys.argv.remove("--no-metadata")
    metadata.version = metadata.distribution = gone

from weaveprof.integrations.cli import main  # noqa: E402 - after the two are hidden

sys.exit(main())
'''


@pytest.mark.parametrize("argv, expected", [(["doctor"], 0), (["mcp"], 2)], ids=["doctor", "mcp"])
@pytest.mark.parametrize("hide_metadata", [False, True], ids=["no-sdk", "and-no-metadata"])
def test_the_command_line_works_where_nothing_is_installed(
    argv, expected, hide_metadata, tmp_path
):
    """CLI commands work even when weaveprof is only on PYTHONPATH without metadata or MCP SDK."""
    home = tmp_path / "home"
    home.mkdir()
    driver = tmp_path / "as_on_that_machine.py"
    driver.write_text(AS_ON_THAT_MACHINE)
    done = subprocess.run(
        [sys.executable, str(driver), *argv, *(["--no-metadata"] if hide_metadata else [])],
        capture_output=True,
        text=True,
        env={"PATH": os.environ.get("PATH", ""), "HOME": str(home), "XDG_CACHE_HOME": str(home)},
    )
    assert done.returncode == expected, done.stderr[-2000:]
    if argv == ["mcp"]:
        assert "cannot be served here" in done.stderr
        assert "weaveprof[mcp]" in done.stderr
        assert "Traceback" not in done.stderr


def test_python_m_weaveprof_is_the_same_command_line():
    done = subprocess.run(
        [sys.executable, "-m", "weaveprof", "--version"], capture_output=True, text=True
    )
    assert done.returncode == 0 and done.stdout.strip()


def test_the_version_is_said_to_be_unknown_where_the_engine_is_not_installed(monkeypatch):
    def missing(name):
        raise cli.PackageNotFoundError(name)

    monkeypatch.setattr(cli, "version", missing)
    said = cli._version()
    assert "unknown" in said and "PYTHONPATH" in said
    with pytest.raises(SystemExit) as exit_:
        cli.main(["--version"])
    assert exit_.value.code == 0


def test_trace_refuses_out_inside_sealed_artifact_directory(tmp_path, monkeypatch, capsys):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    summary = artifacts / "summary.json"
    summary.write_text('{"sealed": true}\n', encoding="utf-8")
    link_file = tmp_path / "link-summary.gz"
    link_file.symlink_to(summary)
    link_dir = tmp_path / "link-dir"
    link_dir.symlink_to(artifacts)

    monkeypatch.chdir(tmp_path)
    called = []
    monkeypatch.setattr(cli.pipeline, "export_trace", lambda *a: called.append(a) or {})

    for bad_out in (
        "artifacts/summary.json",
        str(link_file),
        str(link_dir / "new.perfetto-trace.gz"),
    ):
        assert cli.main(["trace", "artifacts", "--sm", "3", "--out", bad_out]) == ExitCode.STOP
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "sealed artifact directory" in captured.err
    assert called == []
    assert summary.read_text(encoding="utf-8") == '{"sealed": true}\n'


def test_trace_default_out_refused_inside_artifacts_and_allowed_outside(
    tmp_path, monkeypatch, capsys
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
    monkeypatch.setattr(cli.pipeline, "export_trace", lambda *a: called.append(a) or made)

    # CWD inside artifact directory (root and nested) is refused when --out is omitted.
    monkeypatch.chdir(artifacts)
    assert cli.main(["trace", ".", "--sm", "3"]) == ExitCode.STOP
    assert "sealed artifact directory" in capsys.readouterr().err
    monkeypatch.chdir(nested)
    assert cli.main(["trace", "..", "--sm", "3"]) == ExitCode.STOP
    assert "sealed artifact directory" in capsys.readouterr().err
    assert called == []

    # CWD outside, but default filename in CWD is a symlink into artifacts.
    monkeypatch.chdir(outside)
    default_link = outside / "trace.gpu0.sm3.perfetto-trace.gz"
    default_link.symlink_to(summary)
    assert cli.main(["trace", str(artifacts), "--sm", "3"]) == ExitCode.STOP
    assert "sealed artifact directory" in capsys.readouterr().err
    assert called == []
    assert summary.read_text(encoding="utf-8") == '{"sealed": true}\n'

    # Clean CWD outside artifacts succeeds and forwards out=None.
    default_link.unlink()
    assert cli.main(["trace", str(artifacts), "--sm", "3"]) == ExitCode.PASS
    capsys.readouterr()
    assert called == [(artifacts, 0, cli.Selection(sms=(3,), ctas=None), None)]


def _tree_snapshot(root: Path) -> dict[str, str]:
    """Map every relative file path under `root` to its SHA-256 hex digest."""
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def test_plan_offline_succeeds_without_and_with_diff_and_never_writes_inputs(capsys):
    example = ROOT / "examples" / "quickstart-gemm"
    src = example / "src"
    inp = example / "input"
    before_src = _tree_snapshot(src)
    before_inp = _tree_snapshot(inp)

    assert cli.main(["plan", str(src), str(inp)]) == ExitCode.PASS
    captured = capsys.readouterr()
    assert captured.err == ""
    lines = captured.out.splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["schema"] == 1 and payload["code"] == 0
    assert payload["kernel"] == "tiled_gemm" and payload["frontend"] == "cuda_cpp"
    assert len(payload["sites"]) == 6 and len(payload["scopes"]) == 1
    assert "diff" not in payload

    assert cli.main(["plan", str(src), str(inp), "--diff"]) == ExitCode.PASS
    captured_diff = capsys.readouterr()
    assert captured_diff.err == ""
    diff_lines = captured_diff.out.splitlines()
    assert len(diff_lines) == 1
    diff_payload = json.loads(diff_lines[0])
    assert diff_payload["code"] == 0 and isinstance(diff_payload["diff"], str)
    assert "WP_KERNEL_SCOPE" in diff_payload["diff"]

    assert _tree_snapshot(src) == before_src
    assert _tree_snapshot(inp) == before_inp


def test_plan_rejected_agent_problem_exits_1_with_feedback_json(tmp_path, capsys):
    src = tmp_path / "src"
    inp = tmp_path / "inp"
    src.mkdir()
    inp.mkdir()
    (src / "kernel.cu").write_text("__global__ void k() {}\n", encoding="utf-8")
    (inp / "probe.json").write_text("{not valid json", encoding="utf-8")

    assert cli.main(["plan", str(src), str(inp)]) == ExitCode.AGENT_CAN_FIX
    captured = capsys.readouterr()
    assert captured.err == ""
    lines = captured.out.splitlines()
    assert len(lines) == 1
    feedback = json.loads(lines[0])
    assert feedback["schema"] == 1 and feedback["code"] == 1
    assert feedback["problems"] and all(p["who"] == "agent" for p in feedback["problems"])
    assert feedback["next"]


def test_plan_rejected_user_problem_exits_2_with_feedback_json(tmp_path, monkeypatch, capsys):
    def refuse(_src, _inp, *, include_diff=False):
        raise Rejected(
            [
                Problem(
                    check=Check.ENVIRONMENT,
                    what="refusing to write offline plan diff inside source_dir",
                    where="TMPDIR",
                    action=Action.NONE,
                    who="user",
                )
            ],
            "Point TMPDIR outside source_dir and input_dir and try again.",
        )

    monkeypatch.setattr(cli.pipeline, "plan_inputs", refuse)
    assert cli.main(["plan", str(tmp_path / "src"), str(tmp_path / "inp"), "--diff"]) == (
        ExitCode.STOP
    )
    captured = capsys.readouterr()
    assert captured.err == ""
    lines = captured.out.splitlines()
    assert len(lines) == 1
    feedback = json.loads(lines[0])
    assert feedback["schema"] == 1 and feedback["code"] == 2
    assert feedback["problems"][0]["who"] == "user"
    assert "TMPDIR" in feedback["next"]


def test_plan_real_process_exits_with_0_1_and_64(tmp_path):
    example = ROOT / "examples" / "quickstart-gemm"
    ok = subprocess.run(
        [sys.executable, "-m", "weaveprof", "plan", str(example / "src"), str(example / "input")],
        capture_output=True,
        text=True,
    )
    assert ok.returncode == 0 and ok.stderr == ""
    ok_lines = ok.stdout.splitlines()
    assert len(ok_lines) == 1 and json.loads(ok_lines[0])["code"] == 0

    src = tmp_path / "src"
    inp = tmp_path / "inp"
    src.mkdir()
    inp.mkdir()
    (src / "k.cu").write_text("__global__ void k() {}\n", encoding="utf-8")
    (inp / "probe.json").write_text("{}", encoding="utf-8")
    bad_input = subprocess.run(
        [sys.executable, "-m", "weaveprof", "plan", str(src), str(inp)],
        capture_output=True,
        text=True,
    )
    assert bad_input.returncode == 1 and bad_input.stderr == ""
    bad_lines = bad_input.stdout.splitlines()
    assert len(bad_lines) == 1 and json.loads(bad_lines[0])["code"] == 1

    bad_args = subprocess.run(
        [sys.executable, "-m", "weaveprof", "plan", str(src)],
        capture_output=True,
        text=True,
    )
    assert bad_args.returncode == 64
