"""Two of the three structure rules of Spec 9, checked on the source text.

- Capability modules do not call each other: a module imports only from
  layers below its own, and capability modules do not import each other.
- Capability and orchestration modules name no device, vendor or frontend.

The third rule, one implementation per concept, cannot be checked by a
test; it is a matter for review.
"""

import ast
import re
import sys
from pathlib import Path

import pytest

import weaveprof
from weaveprof.engine.formats import artifacts

ROOT = Path(weaveprof.__file__).parent

DESCRIPTIONS = {"formats", "model", "frontends", "backends", "hosts"}
CAPABILITIES = {"inject", "runner", "capture", "decode", "checks", "export", "seal", "diagnose"}
ORCHESTRATION = {"pipeline", "doctor"}
ACCESS = {"cli", "mcp_server", "install"}
IN_KERNEL = {"runtimes", "runonce"}

# Names of devices, vendors, vendor tools and kernel languages: the ones in
# use now and the ones on the roadmap (Spec 4.2). Short ones match as words.
SPECIFIC_NAMES = re.compile(
    r"cuda|cupti|cuobjdump|nvidia|nvcc|nvdisasm|nsys|h20|b300|sm_90|hgmma|qgmma|tree.?sitter"
    r"|triton|cutedsl|rocm|rocprof|mi308|\b(amd|hip|ptx|sass|ppu|asys)\b"
    r"|\bzw[-_]?m890p\b|\bt[- ]?head\b"
    r"|\bascend\b|msprof|bisheng|\bcann\b|\bnpu[-_]?smi\b|davinci|\b910b[0-9]?\b",
    re.IGNORECASE,
)


def _component(parts: list[str]) -> str:
    """Resolve a qualified name to the component whose import rules apply."""
    if parts[0] in {"engine", "integrations"}:
        return parts[1] if len(parts) > 1 else parts[0]
    if parts[:2] == ["backends", "runtimes"]:
        return "runtimes"
    return parts[0]


def _imported(path: Path) -> set[str]:
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"relative import in {path}"
            names = [f"{node.module}.{alias.name}" for alias in node.names]
        elif isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        else:
            continue
        for name in names:
            root, *parts = name.split(".")
            if root == "weaveprof" and parts:
                found.add(_component(parts))
    return found


def _owner(path: Path) -> str:
    return _component(list(path.relative_to(ROOT).with_suffix("").parts))


def _files(layer: set[str]) -> list[Path]:
    return sorted(p for p in ROOT.rglob("*.py") if _owner(p) in layer)


def test_no_module_silently_overwrites_a_function():
    for path in ROOT.rglob("*.py"):
        names = set()
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if any(isinstance(d, ast.Name) and d.id == "overload" for d in node.decorator_list):
                    continue
                assert node.name not in names, f"{path}:{node.lineno} redefines {node.name}"
                names.add(node.name)


def test_every_module_belongs_to_a_layer():
    def public(directory):
        # Switching branches can leave a cache in a directory Git no longer tracks.
        return {
            p.stem for p in directory.iterdir()
            if not p.name.startswith("_") and p.name != "AGENTS.md"
            and not (p.is_dir() and {c.name for c in p.iterdir()} == {"__pycache__"})
        }

    assert public(ROOT) == {"engine", "integrations", "backends", "runonce"}
    assert public(ROOT / "integrations") == ACCESS | {"hosts"}
    assert public(ROOT / "engine") == ORCHESTRATION | CAPABILITIES | {
        "model", "frontends", "formats"
    }
    backends = ROOT / "backends"
    vendors = {p.parent.name for p in backends.glob("*/backend.py")}
    assert public(backends) == {"base", "runtimes"} | vendors
    owners = {_owner(p) for p in ROOT.rglob("*.py") if p.parent != ROOT or p.stem == "runonce"}
    assert owners == (
        DESCRIPTIONS | CAPABILITIES | ORCHESTRATION | ACCESS | IN_KERNEL | {"__init__"}
    )


@pytest.mark.parametrize("path", _files(DESCRIPTIONS), ids=lambda p: str(p.relative_to(ROOT)))
def test_descriptions_import_only_descriptions_and_the_layer_below(path):
    assert _imported(path) <= DESCRIPTIONS | IN_KERNEL


@pytest.mark.parametrize("path", _files(CAPABILITIES), ids=lambda p: p.stem)
def test_capabilities_do_not_import_each_other(path):
    own_package = _owner(path)
    assert _imported(path) - {own_package} <= DESCRIPTIONS


@pytest.mark.parametrize("path", _files(ORCHESTRATION), ids=lambda p: p.stem)
def test_orchestration_does_not_import_access(path):
    assert _imported(path) <= DESCRIPTIONS | CAPABILITIES


# ACCESS is in this list: 0 hits across `cli`, `mcp_server` and `install`.
#
# IN_KERNEL is deliberately outside, and that is a fact about the layer rather than an
# exemption: it is CUDA source and the PTX it needs, so the names this pattern bans are
# the names that layer is written in - [measured] 28 hits there (`cuda` 23, `nvcc` 5),
# every one of them in a legitimate place. A ban that fires where the code is right
# teaches the next person to silence it.
#
# And `b300` is already in the pattern above: the next device's name cannot reach these
# layers without this test going red, so nothing needs adding here when it arrives.
@pytest.mark.parametrize(
    "path",
    _files(CAPABILITIES | ORCHESTRATION | ACCESS | {"model"}),
    ids=lambda p: str(p.relative_to(ROOT)),
)
def test_no_device_or_frontend_names_above_the_descriptions(path):
    # The whole match of each hit, not `findall`: the pattern has a group in it, so
    # `findall` returns that group and a hit outside it comes back as an empty string -
    # [measured] the failure then read `assert [''] == []` and named nothing, leaving
    # whoever hit it to go and read the pattern. A gate that fires without saying what
    # it found costs the reader the trip this layer exists to save them.
    found = sorted({match.group(0) for match in SPECIFIC_NAMES.finditer(path.read_text())})
    assert found == [], f"{path.relative_to(ROOT)} names {found}"


@pytest.mark.parametrize(
    "path", _files(IN_KERNEL), ids=lambda p: str(p.relative_to(ROOT))
)
def test_in_kernel_layer_imports_nothing_of_weaveprof(path):
    """The lowest layer: nothing below it to take from."""
    assert _imported(path) == set()


def test_the_helper_library_and_the_engine_spell_the_records_file_the_same():
    """The one artifact name that cannot come from a constant, held equal by a test.

    The helper library writes `records.bin` in its run directory and the engine reads it
    from there and copies it into the artifacts, so the two must agree. They cannot share
    the constant: the helper runs inside the program under test and may import nothing of
    weaveprof, which the test below pins. So the agreement is checked here instead, and
    this is the test that fails if either side is renamed alone.
    """
    source = (ROOT / "runonce.py").read_text()
    assert f'"{artifacts.RECORDS}"' in source, (
        f"the helper library no longer writes {artifacts.RECORDS}; the engine reads that "
        "name from its run directory and cannot ask it for the name"
    )


def test_helper_library_uses_only_the_standard_library():
    tree = ast.parse((ROOT / "runonce.py").read_text())
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            modules.add(node.module.split(".")[0])
        elif isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
    assert modules <= sys.stdlib_module_names
