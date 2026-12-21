"""Keep a single module identity across the intermediate layout changes."""

import sys
from importlib import import_module


def redirect(old: str, new: str, children: str = "") -> None:
    module = import_module(new)
    for child in children.split():
        import_module(f"{new}.{child}")
    for name, value in sys.modules.copy().items():
        if name.startswith(new + "."):
            sys.modules[old + name[len(new):]] = value
    sys.modules[old] = module
