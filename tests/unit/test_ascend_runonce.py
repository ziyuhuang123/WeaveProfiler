"""Unit tests for the ACL run-once C core (`wp_runonce_acl.c`) and `runonce.build('acl')`."""

import os
import subprocess
from pathlib import Path

import pytest

from weaveprof import runonce

DATA = Path(__file__).parents[1] / "data" / "runonce"
ACL_SRC = Path(runonce.__file__).parent / "backends" / "runtimes" / "ascend_c" / "wp_runonce_acl.c"


def _compiler() -> str:
    cc = runonce.c_compiler()
    if cc is None:
        pytest.skip("no C compiler available")
    return cc


def test_runonce_builds_acl_core_without_vendor_headers(tmp_path: Path):
    _compiler()
    so = runonce.build(tmp_path, backend="acl")
    assert so.is_file()
    assert runonce.build(tmp_path, backend="acl") == so


def test_acl_core_unwind_fork_guard_and_oob_refusal(tmp_path: Path):
    cc = _compiler()
    fake_so = tmp_path / "libascendcl.so"
    subprocess.run(
        [cc, "-O2", "-shared", "-fPIC", str(DATA / "fake_ascendcl.c"), "-o", str(fake_so)],
        check=True,
    )
    runner = tmp_path / "try_acl"
    subprocess.run(
        [cc, "-O2", "-std=gnu99", str(DATA / "try_acl.c"), str(ACL_SRC), "-ldl", "-o", str(runner)],
        check=True,
    )
    env = {
        **os.environ,
        "LD_LIBRARY_PATH": f"{tmp_path}:{os.environ.get('LD_LIBRARY_PATH', '')}",
        "ASCEND_RT_VISIBLE_DEVICES": "5",
    }
    done = subprocess.run([str(runner)], env=env, capture_output=True, text=True, check=True)
    out = done.stdout
    assert "open=0 ordinal=0 uuid=ascend-5" in out
    assert "map_fail=5 msg=aclrtMemset returned 5" in out
    assert "[fake runtime] free" in done.stderr
    assert "map_retry=0 base_nonzero=1 size=4096" in out
    assert "child_zero=1 msg=the device mapping belongs to process" in out
    assert "child_read=1" in out
    assert "child_unmap=1" in out
    assert "child_base_zero=1" in out
    assert "parent_zero=0 base_nonzero=1" in out
    assert "read_oob=1 msg=read outside the record buffer" in out
    assert "unmap=0 base_zero=1" in out


@pytest.mark.parametrize(
    ("vis", "rt_vis", "ordinal", "expected"),
    [
        (None, None, 2, "ascend-2"),
        (None, "4,7", 1, "ascend-7"),
        ("4,7", None, 1, "ascend-7"),
        ("4,7", "1,0", 0, "ascend-7"),
        ("4,7", "1,0", 1, "ascend-4"),
        ("4,7", "1,0", 2, "ascend-unknown-2"),
        (" , ", "3", 0, "ascend-3"),
    ],
)
def test_acl_card_uuid_four_quadrant_rule(
    tmp_path: Path, vis: str | None, rt_vis: str | None, ordinal: int, expected: str
):
    cc = _compiler()
    exe = tmp_path / "card_uuid"
    subprocess.run(
        [cc, "-O2", "-std=gnu99", str(DATA / "card_uuid.c"), str(ACL_SRC), "-ldl", "-o", str(exe)],
        check=True,
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("ASCEND_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES")
    }
    if vis is not None:
        env["ASCEND_VISIBLE_DEVICES"] = vis
    if rt_vis is not None:
        env["ASCEND_RT_VISIBLE_DEVICES"] = rt_vis
    done = subprocess.run(
        [str(exe), str(ordinal)], env=env, capture_output=True, text=True, check=True
    )
    assert done.stdout.strip() == expected
