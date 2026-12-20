"""`python -m weaveprof`: the command line without the engine being installed.

For the second way of reaching a GPU machine (UI 7, design note 38): the
engine's files are put there as a directory on PYTHONPATH and run with the
Python that machine already has, because a real cluster often allows nothing
to be installed. There is no distribution to ask for a version there, and the
MCP SDK is not there either; `profile` and `doctor` do not need either.
"""

import sys

from weaveprof.integrations.cli import main

if __name__ == "__main__":
    sys.exit(main())
