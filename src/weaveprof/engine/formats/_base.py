"""Base class shared by the file-format models (Spec 11, UI 4.3).

Spec 11 asks for no fallback paths and for an error to be said rather than
worked around; UI 4.3 is where such an error comes out, as `feedback.json`'s
`where` - a path to the field that was wrong. Both of those are what the
configuration below buys: a misspelt key is an error with a field path, not a
value quietly ignored.
"""

from pydantic import BaseModel, ConfigDict


class Strict(BaseModel):
    """A JSON object: unknown keys are errors, fields cannot be reassigned.

    Unknown keys are rejected so that a misspelt field is reported instead of
    being silently ignored. A few keys are not valid Python names ("async",
    "pass", "schema"); those fields have another name in Python and the key
    as their alias. Code may use either. A file may only use the key: files
    are parsed with `by_name=False` (see feedback.read_input).
    """

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)
