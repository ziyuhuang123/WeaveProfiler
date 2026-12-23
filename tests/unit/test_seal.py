"""What `verify` says about an artifact directory, and what it refuses to say."""

import hashlib
import json
from types import SimpleNamespace

import pytest

import weaveprof
from weaveprof.engine import seal
from weaveprof.engine.formats import artifacts
from weaveprof.engine.formats import run as run_format
from weaveprof.engine.formats.feedback import Rejected
from weaveprof.engine.formats.seal import Dependency, SealFile, Status
from weaveprof.engine.formats.vocab import ExitCode

SOURCE = "matmul.cu"
KERNEL = "__global__ void gemm() {}\n"


def sha256(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def probe_json(source_text: str = KERNEL) -> str:
    return json.dumps(
        {
            "kernel": "gemm",
            "sources": {SOURCE: sha256(source_text.encode())},
            "regions": [],
        }
    )


def run_json(tolerance: dict | None = None) -> str:
    """run.json as the copy inside the artifacts holds it. `_tolerance` reads it from
    there rather than from its caller: the copy is what the call actually ran with."""
    body: dict = {"build": [], "command": ["./a.out"]}
    if tolerance is not None:
        body["tolerance"] = tolerance
    return json.dumps(body)


def summary_json(files: dict[str, str]) -> str:
    """A summary shaped like a passing call's in the two places a seal reads it: how the
    call was made, and what it produced. The real one lists every file but itself and
    the seal, because `pipeline._files` runs before either of those is written."""
    return json.dumps(
        {
            "env": {"hardware": {"mode": "off"}},
            "per_gpu": [],
            "files": {name: len(text.encode()) for name, text in files.items()},
        }
    )


@pytest.fixture
def sealed(tmp_path):
    """A directory shaped like a passing call's, with a seal that matches it.

    The seal is hand-built, down to a signature that is not one: these tests ask what
    `compare` and `verify` say about a field being wrong, and a hand-built seal is the
    only way to put a wrong field there. The tests that need a seal this engine really
    wrote call `seal.seal` on the directory instead.

    `missing_together` is the one case neither half can see on its own: a file deleted
    along with its own line in the seal.
    """

    def make(
        files: dict[str, str] | None = None,
        summary: str | None = None,
        tolerance: dict | None = None,
        missing_together: tuple[str, ...] = (),
    ):
        out = tmp_path / "out"
        (out / artifacts.INPUT).mkdir(parents=True)
        besides = {
            artifacts.DIFF: "--- a\n+++ b\n",
            artifacts.FIGURE: "not a real png, but it hashes like one\n",
            f"{artifacts.INPUT}/probe.json": probe_json(),
            f"{artifacts.INPUT}/{run_format.FILE_NAME}": run_json(tolerance),
            **(files or {}),
        }
        written = {
            artifacts.SUMMARY: summary if summary is not None else summary_json(besides),
            **besides,
        }
        for name, text in written.items():
            (out / name).write_text(text)
        recorded = {name: sha256(text.encode()) for name, text in written.items()}
        for name in missing_together:
            del recorded[name]
            (out / name).unlink()
        (out / artifacts.SEAL).write_text(
            json.dumps(
                {
                    "version": seal.VERSION,
                    "algorithm": "hmac-sha256",
                    "signature": "not a real signature",
                    "files": recorded,
                    "engine": sha256(b"engine"),
                    "python": "3.12.16",
                    "dependencies": [{"name": "numpy", "found": "2.5.5", "tested": True}],
                    "hardware": "off",
                    "tolerance": tolerance,
                }
            )
        )
        source_dir = tmp_path / "src"
        source_dir.mkdir()
        (source_dir / SOURCE).write_text(KERNEL)
        return out, source_dir

    return make

def test_what_compare_answers_is_two_halves_and_so_is_never_a_pass(sealed):
    """Both halves match here, and the answer still is not a pass.

    `compare` is asked for the halves and nothing else, so it leaves the signature and
    the required set NOT_CHECKED - and no result is a pass while any field is
    NOT_CHECKED, because a check nobody made must not read like one that passed. That
    is the whole reason `verify` is a second function rather than a flag: a caller that
    wanted the halves cannot end up holding something that looks like the whole claim.
    """
    out, source_dir = sealed()
    answer = seal.compare(out, source_dir)
    assert (answer.produced, answer.supplied) == (Status.OK, Status.OK)
    assert answer.signature is Status.NOT_CHECKED
    assert answer.required is Status.NOT_CHECKED
    assert not (answer.changed or answer.missing or answer.unexpected or answer.stale)
    assert "signature was not checked" in answer.why
    assert "must produce was not checked on this call" in answer.why
    assert answer.code == ExitCode.STOP  # never 0 while a field is NOT_CHECKED


def test_no_source_directory_leaves_the_supplied_half_unchecked_not_unchanged(sealed):
    """The library may be asked about the produced half alone; the answer then
    says the sources were not looked at. It does not say they are unchanged,
    which is the whole point of having a third state."""
    out, _ = sealed()
    answer = seal.compare(out)
    assert answer.produced is Status.OK
    assert answer.supplied is Status.NOT_CHECKED
    assert "no source directory was given" in answer.why


def test_one_changed_byte_inside_the_directory_is_found(sealed):
    out, source_dir = sealed()
    (out / artifacts.SUMMARY).write_text('{"per_gpu": [] }')
    answer = seal.compare(out, source_dir)
    assert answer.produced is Status.DIFFERS
    assert answer.changed == (artifacts.SUMMARY,)


def test_a_file_the_seal_lists_and_that_is_gone_is_found(sealed):
    out, source_dir = sealed()
    (out / artifacts.DIFF).unlink()
    answer = seal.compare(out, source_dir)
    assert answer.produced is Status.DIFFERS
    assert answer.missing == (artifacts.DIFF,)


def test_a_file_the_seal_does_not_list_is_found_too(sealed):
    """Checked in both directions on purpose: adding a file is not a change to
    any file, so "nothing listed changed" would miss it entirely."""
    out, source_dir = sealed()
    (out / "extra.txt").write_text("x")
    answer = seal.compare(out, source_dir)
    assert answer.produced is Status.DIFFERS
    assert answer.unexpected == ("extra.txt",)


def test_a_symlink_in_place_of_a_listed_file_is_not_that_file(sealed):
    """Even with the same bytes. The hash cannot see the difference, and a
    name that resolves somewhere else is not the file that was sealed."""
    out, source_dir = sealed()
    elsewhere = out.parent / "elsewhere.diff"
    elsewhere.write_text("--- a\n+++ b\n")
    (out / artifacts.DIFF).unlink()
    (out / artifacts.DIFF).symlink_to(elsewhere)
    answer = seal.compare(out, source_dir)
    assert answer.produced is Status.DIFFERS
    assert answer.missing == (artifacts.DIFF,)


def test_an_edited_source_is_the_ordinary_case_and_says_so(sealed):
    """The supplied half differing is what happens every time a person edits
    the kernel and runs again, so the answer names it as "no longer vouches
    for them, run again" rather than as something being wrong."""
    out, source_dir = sealed()
    (source_dir / SOURCE).write_text(KERNEL + "// one more line\n")
    answer = seal.compare(out, source_dir)
    assert answer.produced is Status.OK
    assert answer.supplied is Status.DIFFERS
    assert answer.stale == (f"probe.json:/sources/{SOURCE}",)
    assert "run again" in answer.why


def test_a_missing_source_is_told_apart_from_a_changed_one(sealed):
    out, source_dir = sealed()
    (source_dir / SOURCE).unlink()
    answer = seal.compare(out, source_dir)
    assert answer.supplied is Status.DIFFERS
    assert answer.stale == (f"probe.json:/sources/{SOURCE}",)


def test_a_seal_of_another_version_is_refused_rather_than_answered(sealed):
    """Not "it does not match": this engine cannot say either way, and saying
    "does not match" would read as a finding about the artifacts."""
    out, source_dir = sealed()
    document = json.loads((out / artifacts.SEAL).read_text())
    document["version"] = seal.VERSION + 1
    (out / artifacts.SEAL).write_text(json.dumps(document))
    with pytest.raises(Rejected, match="cannot say whether"):
        seal.compare(out, source_dir)


def test_the_message_names_the_likely_cause_of_a_wholly_missing_file(sealed):
    """A copy brought back from the machine that ran the call is missing the
    records and the trace by design (UI 4.1 keeps them where they were
    written). Reporting that as "the evidence was altered" would turn a
    misuse into an accusation; the code is still 2, the words are not."""
    out, source_dir = sealed(files={artifacts.RECORDS: "records"})
    (out / artifacts.RECORDS).unlink()
    answer = seal.compare(out, source_dir)
    assert answer.missing == (artifacts.RECORDS,)
    assert "brought back from the machine" in answer.why


def test_seal_itself_is_not_one_of_the_files_it_covers(sealed):
    """A seal cannot hash itself, so it is left out of both directions - and
    out of `unexpected` as well, which is the easy half to forget."""
    out, source_dir = sealed()
    answer = seal.compare(out, source_dir)
    assert artifacts.SEAL not in answer.unexpected
    assert artifacts.SEAL not in answer.changed


def test_a_directory_that_was_never_sealed_is_refused_not_reported_as_a_fault(sealed):
    """Every artifact directory looks like this before it passes, so this is the ordinary
    state and not an error of the engine's. An uncaught FileNotFoundError here would
    surface as code 3 - "the engine itself failed" - for a directory that is perfectly
    normal, which is the ordinary case reported as a fault."""
    out, source_dir = sealed()
    (out / artifacts.SEAL).unlink()
    with pytest.raises(Rejected, match="holds no seal.json"):
        seal.compare(out, source_dir)


def test_a_seal_that_cannot_be_read_is_told_apart_from_one_that_is_not_there(sealed):
    """A damaged seal is not the absence of a seal. Reading it as absence would hide the
    damage behind a state everybody expects to see, and the problem it reports has to say
    which of the two it found."""
    out, source_dir = sealed()
    (out / artifacts.SEAL).write_text("{ not json")
    with pytest.raises(Rejected) as refused:
        seal.compare(out, source_dir)
    said = "; ".join(one.what for one in refused.value.problems)
    assert "holds no" not in said
    assert artifacts.SEAL in said


def test_a_symlink_to_a_directory_hides_nothing(sealed):
    """`rglob` does not walk into one and `is_file()` is false for it, so without taking
    symlinks in their own right both the link and everything under it would be invisible
    to the check whose whole purpose is to look both ways."""
    out, source_dir = sealed()
    planted = out.parent / "planted"
    planted.mkdir()
    (planted / "a.txt").write_text("a")
    (planted / "b.txt").write_text("b")
    (out / "extra").symlink_to(planted)
    answer = seal.compare(out, source_dir)
    assert answer.produced is Status.DIFFERS
    assert answer.unexpected == ("extra",)


def test_both_halves_matching_is_still_not_a_pass_when_the_signature_is_not_ours(sealed):
    """On a machine that has a sealing key, a seal carrying a signature not computed
    with this machine's key reports `signature == Status.DIFFERS` and is not a pass."""
    seal.ensure_key()
    out, source_dir = sealed()
    answer = seal.verify(out, source_dir)
    assert (answer.produced, answer.supplied) == (Status.OK, Status.OK)
    assert answer.signature is Status.DIFFERS
    assert answer.required is Status.OK
    assert Status.NOT_CHECKED not in (
        answer.produced,
        answer.supplied,
        answer.signature,
        answer.required,
    )
    assert "the seal's own signature does not match it" in answer.why
    assert answer.code == ExitCode.STOP


def test_verify_without_a_key_returns_not_checked_and_creates_no_key(sealed, private_key):
    """On a machine with no sealing key, `verify()` must remain strictly read-only:
    it never calls `ensure_key()`, leaves `seal.key` absent, and reports
    `signature == Status.NOT_CHECKED` rather than accusing the seal of tampering."""
    out, source_dir = sealed()
    assert not private_key.exists()
    answer = seal.verify(out, source_dir)
    assert not private_key.exists()
    assert not private_key.parent.exists()
    assert (answer.produced, answer.supplied) == (Status.OK, Status.OK)
    assert answer.required is Status.OK
    assert answer.signature is Status.NOT_CHECKED
    assert "signature was not checked" in answer.why
    assert answer.code == ExitCode.STOP


def test_a_seal_this_engine_wrote_is_read_back_by_verify_as_a_pass(sealed):
    """A seal written by this engine verifies end to end as a pass.

    Code 0 is only sayable because nothing in the answer is NOT_CHECKED. The tolerance
    goes in as a number and comes back as one: it is read from the input copy inside the
    directory, which is what the call ran with, not from this test's argument list.
    """
    out, source_dir = sealed(tolerance={"rtol": 1e-5, "atol": 1e-8})
    (out / artifacts.SEAL).unlink()  # the directory as it is the moment before sealing
    assert seal.seal(out, source_dir) is None
    answer = seal.verify(out, source_dir)
    assert (answer.produced, answer.supplied) == (Status.OK, Status.OK)
    assert (answer.signature, answer.required) == (Status.OK, Status.OK)
    assert answer.why is None and answer.code == ExitCode.PASS
    written = json.loads((out / artifacts.SEAL).read_text())
    assert written["algorithm"] == seal.ALGORITHM and written["hardware"] == "off"
    assert written["tolerance"] == {"rtol": 1e-5, "atol": 1e-8}
    assert artifacts.SEAL not in written["files"]  # a seal cannot hash itself
    assert set(artifacts.REQUIRED_ON_PASS) <= set(written["files"])


def test_a_run_off_pythonpath_with_no_dist_info_is_still_sealed(sealed, monkeypatch):
    """Missing packaging metadata is not a reason to leave a passing call unsealed: the
    engine's own version and the installed packages' versions are recorded, and the seal
    verifies end to end exactly as an installed run's does."""
    out, source_dir = sealed()
    (out / artifacts.SEAL).unlink()

    real_distribution = seal.metadata.distribution

    def missing(name, *args, **kwargs):
        if name == "weaveprof":
            raise seal.metadata.PackageNotFoundError(name)
        return real_distribution(name, *args, **kwargs)

    monkeypatch.setattr(seal.metadata, "distribution", missing)
    assert seal.seal(out, source_dir) is None
    written = json.loads((out / artifacts.SEAL).read_text())
    recorded = {d["name"]: d["found"] for d in written["dependencies"]}
    assert recorded["weaveprof"] == weaveprof.__version__
    assert recorded["numpy"] == seal.metadata.version("numpy")
    assert all(d["tested"] is False for d in written["dependencies"])
    answer = seal.verify(out, source_dir)
    assert (answer.produced, answer.supplied) == (Status.OK, Status.OK)
    assert (answer.signature, answer.required) == (Status.OK, Status.OK)
    assert answer.why is None and answer.code == ExitCode.PASS


@pytest.mark.parametrize(
    ("requires", "said"),
    [(["!!!"], "InvalidRequirement"), ([], "no dependency version")],
    ids=["broken-requires-dist", "empty-requires-dist"],
)
def test_unreadable_or_empty_dependency_metadata_refuses_the_seal_without_raising(
    sealed, monkeypatch, requires, said
):
    """Astra P1-F: `Requires-Dist: !!!` raises while the requirements are parsed, not while
    the distribution is found, so the one handler has to cover the parse as well: a reason
    back and no seal, never an exception that turns a call that passed into code 3. A
    distribution that names no dependency version cannot say what the call ran with either.
    """
    out, source_dir = sealed()
    (out / artifacts.SEAL).unlink()
    dist = SimpleNamespace(metadata=SimpleNamespace(get_all=lambda _key: []), requires=requires)
    monkeypatch.setattr(seal.metadata, "distribution", lambda _name: dist)
    why = seal.seal(out, source_dir)
    assert why is not None and said in why and "nothing was sealed" in why
    assert not (out / artifacts.SEAL).exists()


def test_an_edited_source_is_code_1_and_an_edited_artifact_is_code_2(sealed):
    """On a seal this engine wrote: an edited source is code 1 (ordinary rerun case),
    an edited artifact is code 2 (evidence moved), and both at once reads as code 2."""
    out, source_dir = sealed()
    (out / artifacts.SEAL).unlink()
    assert seal.seal(out, source_dir) is None

    (source_dir / SOURCE).write_text(KERNEL + "// one more line\n")
    edited_source = seal.verify(out, source_dir)
    assert (edited_source.produced, edited_source.supplied) == (Status.OK, Status.DIFFERS)
    assert edited_source.stale == (f"probe.json:/sources/{SOURCE}",)  # named where it is
    assert edited_source.code == ExitCode.AGENT_CAN_FIX

    (out / artifacts.DIFF).write_text("--- a\n+++ b\n// and one here\n")
    both = seal.verify(out, source_dir)
    assert (both.produced, both.supplied) == (Status.DIFFERS, Status.DIFFERS)
    assert both.changed == (artifacts.DIFF,) and both.code == ExitCode.STOP


def test_with_no_usable_key_not_one_byte_of_a_seal_is_written(sealed, monkeypatch, tmp_path):
    """A file called seal.json that proves nothing is worse than no file at all,
    so the one thing that must not happen here is an unsigned seal written anyway.
    The reason comes back for the caller to put where a person reads it."""
    out, source_dir = sealed()
    (out / artifacts.SEAL).unlink()
    in_the_way = tmp_path / "engine" / "seal.key"
    in_the_way.mkdir(parents=True)  # something else in the key's place is never replaced
    monkeypatch.setattr(seal.paths, "seal_key", lambda: in_the_way)
    why = seal.seal(out, source_dir)
    assert why is not None and str(in_the_way) in why
    assert not (out / artifacts.SEAL).exists()


def test_a_source_edited_while_the_call_ran_gets_no_seal(sealed):
    """The sources are checked against what the call recorded before anything is signed.
    Otherwise the seal would vouch for files that are not the ones that were measured,
    and it would verify - the edit happened before the hashes were taken."""
    out, source_dir = sealed()
    (out / artifacts.SEAL).unlink()
    (source_dir / SOURCE).write_text(KERNEL + "// edited while the call was running\n")
    why = seal.seal(out, source_dir)
    assert why is not None and SOURCE in why
    assert not (out / artifacts.SEAL).exists()


def test_a_directory_missing_what_a_seal_must_read_gets_a_reason_not_an_exception(sealed):
    """Nothing in sealing raises: it runs after every check of a call that passed, so an
    exception here makes the seal the step that fails the call - which is measured, not
    imagined. Against the pipeline's own stand-in for a call, which writes no summary,
    the `Rejected` from reading the input copy reached `profile`'s handler and the call
    came back as status 1 until `seal` answered with a reason instead.
    """
    out, source_dir = sealed()
    (out / artifacts.SEAL).unlink()
    (out / artifacts.INPUT / "probe.json").unlink()
    why = seal.seal(out, source_dir)
    assert why is not None and "cannot be read" in why
    assert not (out / artifacts.SEAL).exists()


def test_a_summary_that_does_not_say_how_the_call_was_made_is_not_sealed(sealed):
    """How the call was made is asked of the summary, so that the seal cannot say one
    thing while the summary beside it says another. A summary without it is not a
    passing call's: a reason back, and no seal - not a crash, which would turn a call
    that passed into "the engine itself failed" over the seal alone."""
    out, source_dir = sealed(summary='{"per_gpu": []}')
    (out / artifacts.SEAL).unlink()
    why = seal.seal(out, source_dir)
    assert why is not None and "env.hardware.mode" in why
    assert not (out / artifacts.SEAL).exists()


def test_a_file_deleted_with_its_own_line_in_the_seal_is_what_required_is_for(sealed):
    """The hole neither half can see: a file removed together with its line in the seal.
    Both halves match (nothing listed is missing, nothing unlisted is present), while
    the summary inside the sealed half still names the deleted file."""
    out, source_dir = sealed(
        files={artifacts.RECORDS: "records"}, missing_together=(artifacts.RECORDS,)
    )
    answer = seal.verify(out, source_dir)
    assert (answer.produced, answer.supplied) == (Status.OK, Status.OK)
    assert not (answer.changed or answer.missing or answer.unexpected)
    assert answer.required is Status.DIFFERS
    assert "does not list everything a passing call produces" in answer.why
    assert answer.code == ExitCode.STOP


# Where each field of a seal gets its content, and nothing in it is free text a caller
# wrote. This is what makes `seal.json` safe to write after the value-scan rather than
# before it - see the test below, which is the gate on this table.
WRITTEN_FROM = {
    "version": "a constant of this module",
    "algorithm": "a constant of this module",
    "signature": "hex, computed here",
    "files": "the artifact directory's own paths, with hashes of their bytes",
    "engine": "a hash of the engine's own source files",
    "python": "the interpreter's version, from the standard library",
    "dependencies": "names and versions of the packages the call ran with",
    "hardware": "one of three members of an enum",
    "tolerance": "two numbers out of run.json, or null",
    "runtime_manifests": "the engine's own run names, kept paths, hashes, pids and device UUIDs",
}


def test_a_seal_has_no_field_that_could_carry_a_secret(sealed):
    """`seal.json` is the one artifact written **after** the call's value-scan, and that
    order is deliberate: the seal must be the last thing that touches the directory
    (`pipeline._seal_if_it_passed`), while the scan *edits* files when it finds
    something. So nothing scans the seal - and what makes that safe is not a scan but
    the shape of the file.

    Every field is written from the engine's own facts (`WRITTEN_FROM` above), and the
    one content in a seal that comes from outside the engine is the **paths** in `files`,
    whose keys include `input/` - the copies of what the caller put in its input
    directory, under the caller's own file names. That is the only way a secret can
    reach a seal: by being in the name of a file the caller made. UI 4.4 says so.

    What this test is for: the field set, so that a field added later cannot arrive
    without someone saying where its content comes from. A free-text field - a message, a
    comment, an echo of a command line - would make the order above unsafe, and this is
    where that shows up.
    """
    assert set(SealFile.model_fields) == set(WRITTEN_FROM)
    assert set(Dependency.model_fields) == {"name", "found", "tested"}
    # And the one path named above is real: a seal of a directory whose input copy holds
    # an oddly named file carries that name.
    out, source_dir = sealed(files={f"{artifacts.INPUT}/SOME_API_KEY-s3cr3t.txt": "x"})
    (out / artifacts.SEAL).unlink()
    assert seal.seal(out, source_dir) is None
    written = json.loads((out / artifacts.SEAL).read_text())
    assert f"{artifacts.INPUT}/SOME_API_KEY-s3cr3t.txt" in written["files"]


def test_the_key_is_made_once_readable_by_its_owner_only(tmp_path):
    """Made on first use, and the bits are set as the file is created.

    Written and then chmod'ed would leave a moment where anyone on the machine can
    read it, and a secret that was briefly readable is readable. The second call
    returns the same bytes: a key that rotated itself would make every seal written
    before it unverifiable, and nothing would say why.
    """
    where = tmp_path / "engine" / "seal.key"
    assert seal.ensure_key(where) == where
    first = where.read_bytes()
    assert len(first) == seal.KEY_BYTES
    assert where.stat().st_mode & 0o777 == 0o600
    assert (tmp_path / "engine").stat().st_mode & 0o777 == 0o700
    assert seal.ensure_key(where) == where and where.read_bytes() == first
    assert seal.key_problem(where) is None


@pytest.mark.parametrize("kind", ["directory", "wrong length", "symlink"])
def test_something_else_in_the_key_s_place_is_reported_and_never_replaced(tmp_path, kind):
    """A key this engine did not write is not overwritten: whatever it is, replacing it
    is a decision about somebody else's file, and the one thing a profiler must not do
    is write over a file it did not make (Spec 1.3). So it says it cannot seal instead,
    and `seal` writes nothing."""
    where = tmp_path / "seal.key"
    if kind == "directory":
        where.mkdir()
    elif kind == "wrong length":
        where.write_bytes(b"short")
    else:
        (tmp_path / "elsewhere").write_bytes(b"x" * seal.KEY_BYTES)
        where.symlink_to(tmp_path / "elsewhere")
    before = where.is_dir() or where.read_bytes()
    assert seal.ensure_key(where) is None
    assert "could not be made or read" in (seal.key_problem(where) or "")
    assert (where.is_dir() or where.read_bytes()) == before


def test_what_the_key_proves_is_written_down_where_it_is_made():
    """The word "signature" invites the stronger reading, and the engine cannot make
    that claim: a keyed hash says the bytes have not changed since something holding
    this key sealed them, not who held it. Anyone who can read the file can re-seal
    changed artifacts, which is why the hooks refuse writes to it (Spec 6) and why
    Spec 5.3 says the isolation is only as good as the machine."""
    assert "not who sealed them" in seal.KEY_IS_SYMMETRIC
    assert "keyed hash" in seal.KEY_IS_SYMMETRIC


def test_engine_hash_covers_py_cuh_c_cpp_and_json_assets(tmp_path):
    """`_engine_hash()` hashes Python and native engine sources plus JSON assets (excluding
    `__pycache__`), so changing recorder code, runtime helpers or platform calibrations
    changes the engine hash."""
    real_hash = seal._engine_hash()
    assert real_hash.startswith("sha256:") and len(real_hash) == len("sha256:") + 64

    pkg = tmp_path / "pkg"
    (pkg / "__pycache__").mkdir(parents=True)
    (pkg / "recorders").mkdir()
    (pkg / "runonce").mkdir()
    (pkg / "platforms").mkdir()
    py_file = pkg / "mod.py"
    cuh_file = pkg / "recorders" / "rec.cuh"
    hpp_file = pkg / "recorders" / "rec.hpp"
    c_file = pkg / "runonce" / "helper.c"
    cpp_file = pkg / "runonce" / "wp_rocm_dcs.cpp"
    json_file = pkg / "platforms" / "gpu.json"
    cache_file = pkg / "__pycache__" / "mod.cpython-312.pyc"
    md_file = pkg / "notes.md"

    py_file.write_text("x = 1\n", encoding="utf-8")
    cuh_file.write_text("#define WP 1\n", encoding="utf-8")
    hpp_file.write_text("#define WP_HPP 1\n", encoding="utf-8")
    c_file.write_text("int f(void) { return 0; }\n", encoding="utf-8")
    cpp_file.write_text("int dcs() { return 0; }\n", encoding="utf-8")
    json_file.write_text('{"warp_size": 32}\n', encoding="utf-8")
    cache_file.write_bytes(b"pyc-v1")
    md_file.write_text("# doc\n", encoding="utf-8")

    baseline = seal._engine_hash(pkg)

    # Modifying non-engine files or __pycache__ does not change the hash
    cache_file.write_bytes(b"pyc-v2")
    md_file.write_text("# updated doc\n", encoding="utf-8")
    assert seal._engine_hash(pkg) == baseline

    # Modifying each tracked asset type must change the hash. In particular, a change
    # confined to the device-counter .cpp cannot escape the seal's engine binding.
    for target, mutated in (
        (py_file, "x = 2\n"),
        (cuh_file, "#define WP 2\n"),
        (hpp_file, "#define WP_HPP 2\n"),
        (c_file, "int f(void) { return 1; }\n"),
        (cpp_file, "int dcs() { return 1; }\n"),
        (json_file, '{"warp_size": 64}\n'),
    ):
        original = target.read_text(encoding="utf-8")
        target.write_text(mutated, encoding="utf-8")
        assert seal._engine_hash(pkg) != baseline, f"changing {target.suffix} did not change hash"
        target.write_text(original, encoding="utf-8")
        assert seal._engine_hash(pkg) == baseline

def test_engine_hash_includes_all_installed_packages():
    from pathlib import Path

    import weaveprof

    root = Path(weaveprof.__file__).resolve().parent
    assert seal._engine_hash() == seal._engine_hash(root)
    assert seal._engine_hash() != seal._engine_hash(root / "engine")


def test_verify_exposes_authenticated_summary_digest_only_on_full_pass(sealed):
    """`VerifyResult.summary_sha256` binds callers to the verified seal snapshot without
    changing the public JSON output or leaking an unauthenticated digest on failure."""
    out, source_dir = sealed()
    (out / artifacts.SEAL).unlink()
    assert seal.seal(out, source_dir) is None
    expected = sha256((out / artifacts.SUMMARY).read_bytes())

    passed = seal.verify(out, source_dir)
    assert passed.summary_sha256 == expected
    assert "summary_sha256" not in json.loads(passed.model_dump_json())

    # compare() does not check signature/required -> must never expose a digest
    assert seal.compare(out, source_dir).summary_sha256 is None

    # Tampered summary -> produced differs -> digest withheld
    (out / artifacts.SUMMARY).write_text('{"env":{"hardware":{"mode":"off"}},"per_gpu":[]}')
    assert seal.verify(out, source_dir).summary_sha256 is None
