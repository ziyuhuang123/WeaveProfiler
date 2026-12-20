"""The five vocabularies: what they render as, and what they put in a file.

They are `StrEnum` rather than a `str` and an `Enum`, and the five changed together.
Those are two different properties and this file holds both, because the change moved
one of them on purpose and must not have moved the other:

  rendered   formatted into a sentence a person reads, a member now reads as its value
             (`off`), not as its name (`HardwareMode.OFF`)
  on disk    what `json.dumps` writes, and what it compares equal to, is the value -
             and that was already true, so no artifact's shape changed

[measured] on 3.12.16 and 3.14.10, before the change: `str()`, an f-string, `%s` and
`format()` of a `class X(str, Enum)` member all gave `X.OK`, while `json.dumps` gave
`"ok"` and `== "ok"` was true. After it, the first four give `ok` and the last two are
unchanged. The one place in the engine where that difference is visible to a person is
the sentence `nvidia.available` returns for a mode it does not know, and
`test_descriptions.py` holds that sentence.
"""

import json

import pytest

from weaveprof.engine.formats.seal import Status
from weaveprof.engine.formats.vocab import Action, Check, ExitCode, HardwareMode
from weaveprof.engine.frontends.base import SiteKind

# One member of each, with the value its own file declares.
MEMBERS = [
    (HardwareMode.OFF, "off"),
    (Check.OVERHEAD, "overhead"),
    (Action.WIDEN, "widen"),
    (Status.NOT_CHECKED, "not_checked"),
    (SiteKind.REGION_BEGIN, "region_begin"),
]


@pytest.mark.parametrize(("member", "value"), MEMBERS, ids=lambda part: str(part))
def test_a_member_in_a_sentence_reads_as_its_value(member, value):
    """What changed, pinned: a sentence that holds one of these now shows what the
    caller wrote, not the name of the class it lives in. Four ways of making a string,
    because a reader of one of them should not have to know which the code used."""
    assert str(member) == value
    assert f"{member}" == value
    assert "%s" % member == value  # noqa: UP031 - the point is that this spelling too
    assert format(member) == value
    assert f"the mode is {member}" == f"the mode is {value}"


@pytest.mark.parametrize(("member", "value"), MEMBERS, ids=lambda part: str(part))
def test_what_lands_in_a_file_did_not_change(member, value):
    """What must not change, pinned beside it: these are what `feedback.json` carries as
    `check` and `action`, `summary.json` as `probes[].kind`, and `seal.json`'s three
    states. All of it is the value, and all of it was the value before - a reader of the
    commit that changed the base class should find that claim held by a test rather than
    by the commit message."""
    assert json.dumps(member) == f'"{value}"'
    assert member == value and value == member
    assert json.loads(json.dumps({"k": member})) == {"k": value}


def test_the_exit_codes_are_numbers_and_were_not_touched():
    """`ExitCode` is an `IntEnum` and stays one: it is a process's exit status (UI 3.2),
    so what it has to be is a number. Here so that "the vocabularies became StrEnum"
    cannot be read as covering this one."""
    assert ExitCode.STOP == 2 and int(ExitCode.STOP) == 2
    assert json.dumps(ExitCode.STOP) == "2"
