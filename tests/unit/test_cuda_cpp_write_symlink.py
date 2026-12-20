"""CudaCpp.write() must refuse any touched file that resolves outside copy_dir on
its own: the engine promises original sources are never modified, and write() is the
call that actually writes, so it enforces containment independently of runner.make_copy.
"""

from pathlib import Path

import pytest

from weaveprof.engine.formats.feedback import Rejected
from weaveprof.engine.frontends.base import InjectionPlan, RecorderConstants
from weaveprof.engine.frontends.cuda_cpp import CudaCpp

FINAL = RecorderConstants(counting=False, n_segments=8, launch=0, segment_log2=4, warps_per_cta=1)


def _plan(touched: str) -> InjectionPlan:
    # No sites and no scopes: instrument.files() still has something to write
    # for `touched` (the recorder's text), which is all this needs.
    return InjectionPlan("cuda_cpp", (), (), {touched: b"#pragma once\nint x;\n"})


def test_write_rejects_a_touched_file_that_resolves_outside_copy_dir(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    real = outside / "real.cu"
    original = b"// the user's real file: must never change\n"
    real.write_bytes(original)

    copy_dir = tmp_path / "copy"
    copy_dir.mkdir()
    (copy_dir / "foo.cu").symlink_to(real)

    with pytest.raises(Rejected) as caught:
        CudaCpp().write(_plan("foo.cu"), copy_dir, FINAL)
    (problem,) = caught.value.problems
    assert problem.where == "foo.cu" and problem.who == "user"
    # The byte-exact check, not just "it raised": a rejection moved to run only
    # after the write would still pass a test that stopped at the line above.
    assert real.read_bytes() == original


def test_write_rejects_a_file_reached_through_a_linked_directory_above_it(tmp_path):
    """The name itself (`sub/foo.cu`) never leaves the tree in text; `sub` being
    a symlink is what carries it out, and only the resolved path shows that."""
    outside = tmp_path / "outside"
    outside.mkdir()
    real = outside / "foo.cu"
    original = b"// reached only through a linked directory\n"
    real.write_bytes(original)

    copy_dir = tmp_path / "copy"
    copy_dir.mkdir()
    (copy_dir / "sub").symlink_to(outside)

    with pytest.raises(Rejected) as caught:
        CudaCpp().write(_plan("sub/foo.cu"), copy_dir, FINAL)
    (problem,) = caught.value.problems
    assert problem.where == "sub/foo.cu" and problem.who == "user"
    assert real.read_bytes() == original


def test_write_accepts_a_relative_symlink_that_stays_inside_copy_dir(tmp_path):
    """`third-party/x -> ../x`, left inside the copy, must go on working: the
    rule is "escapes the copy", not "is a symlink"."""
    copy_dir = tmp_path / "copy"
    (copy_dir / "x").mkdir(parents=True)
    (copy_dir / "third-party").mkdir()
    (copy_dir / "third-party" / "x.cu").symlink_to(Path("../x/x.cu"))

    CudaCpp().write(_plan("third-party/x.cu"), copy_dir, FINAL)
    written = (copy_dir / "third-party" / "x.cu").read_bytes()
    assert written.startswith(b"#pragma once\n") and b"int x;" in written
