"""Consistency gates for docs/, pyproject.toml, skill bundle, and quickstart example."""

import re
import sys
from pathlib import Path

from packaging.requirements import Requirement

import weaveprof
from weaveprof import inject
from weaveprof.formats import probe as probe_format
from weaveprof.formats import run as run_format

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

ROOT = Path(__file__).parents[2]
CODE = Path(weaveprof.__file__).parent
DOCS = {"UI": "ui.md"}
REFERENCE = re.compile(r"\b(UI) (\d+(?:\.\d+)?)")
HEADING = re.compile(r"^#{2,3} (\d+(?:\.\d+)?)[. ]", re.MULTILINE)
TABLE = "### 引擎的依赖"
NAMED = re.compile(r"`([A-Za-z0-9][A-Za-z0-9._-]*)`")

# Constructed from fragments so this test module does not embed banned literals.
_FORBIDDEN_TOKENS = (
    "heng" + "feng",
    "NEB" + "ULA",
    "h20-" + "mail",
    "b300-" + "mail",
    "gpu" + "lock",
    "L20" + "D",
    "nsight-systems/" + "2026.1.3",
    "监" + "工",
    "主" + "设计",
    "/Us" + "ers/",
    "/Volumes/" + "Kioxia",
)
_REPO_FORBIDDEN_PATTERN = re.compile(
    "|".join(
        [
            *(re.escape(tok) for tok in _FORBIDDEN_TOKENS),
            r"agent[_-]mail",
            r"约定\s*\d+",
            r"\breview\s+\d+",
            r"\bappendix\s+(?:item\s+)?\d+",
        ]
    ),
    re.IGNORECASE,
)
_FORBIDDEN_PATTERN = re.compile(
    _REPO_FORBIDDEN_PATTERN.pattern + r"|\bconvention\s+\d+",
    re.IGNORECASE,
)


def _named_in_the_table(ui: str) -> set[str]:
    """Extract backticked package names from the first column of the dependency table."""
    start = ui.index(TABLE)
    rest = ui[start + len(TABLE) :]
    after = re.search(r"^#{2,4} ", rest, re.MULTILINE)
    found: set[str] = set()
    for line in rest[: after.start() if after else len(rest)].splitlines():
        if not line.startswith("|") or set(line.strip()) <= set("|-: "):
            continue
        found.update(NAMED.findall(line.split("|")[1]))
    return found


def test_every_cited_section_exists():
    """Every `UI N` section reference in source docstrings exists in docs/ui.md."""
    docs = ROOT / "docs"
    sections = {
        doc: set(HEADING.findall((docs / name).read_text(encoding="utf-8")))
        for doc, name in DOCS.items()
    }
    cited = {
        (doc, number, str(path.relative_to(CODE)))
        for path in CODE.rglob("*.py")
        for doc, number in REFERENCE.findall(path.read_text(encoding="utf-8"))
    }
    assert len(cited) > 20
    assert sorted(c for c in cited if c[1] not in sections[c[0]]) == []


def test_the_dependency_table_names_exactly_what_the_engine_depends_on():
    """`docs/ui.md`'s dependency table matches `pyproject.toml` in both directions."""
    document = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = document["project"]
    declared = {Requirement(raw).name for raw in project["dependencies"]}
    for wants in (project.get("optional-dependencies") or {}).values():
        declared |= {Requirement(raw).name for raw in wants}
    listed = _named_in_the_table((ROOT / "docs" / DOCS["UI"]).read_text(encoding="utf-8"))
    assert listed, "no backticked name in docs/ui.md dependency table"
    missing = sorted(declared - listed)
    unknown = sorted(listed - declared)
    assert not missing and not unknown, (
        f"docs/ui.md dependency table and pyproject.toml disagree - "
        f"missing: {missing}; unknown: {unknown}"
    )


def test_quickstart_gemm_example_validates_and_plans():
    """Bundled quickstart example uses -arch=native, matches SHA-256, and AST-plans cleanly."""
    example = ROOT / "examples" / "quickstart-gemm"
    src = example / "src"
    inp = example / "input"
    run_spec = run_format.load(inp)
    assert run_spec.build and run_spec.run
    assert any("-arch=native" in cmd for cmd in run_spec.build)
    probe_spec = probe_format.load(inp, src)
    assert probe_spec.kernel == "tiled_gemm" and len(probe_spec.regions) == 3
    assert [r.name for r in probe_spec.regions] == [
        "init_accum",
        "gemm_stage",
        "store",
    ]
    assert probe_spec.regions[1].role == "gemm"
    plan = inject.plan(probe_spec, src)
    assert plan.frontend == "cuda_cpp" and len(plan.sites) == 6 and len(plan.scopes) == 1


def test_open_source_docs_and_skill_contain_no_private_or_internal_jargon():
    """Public docs, READMEs, skill bundle, and examples contain zero internal/private terms."""
    targets: list[Path] = [ROOT / "README.md", ROOT / "README_EN.md"]
    targets += sorted((ROOT / "docs").rglob("*.md"))
    targets += sorted((CODE / "install" / "skill").rglob("*.md"))
    targets += [p for p in sorted((ROOT / "examples").rglob("*")) if p.is_file()]
    hits: list[str] = []
    for path in targets:
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            match = _FORBIDDEN_PATTERN.search(line)
            if match:
                hits.append(f"{path.relative_to(ROOT)}:{lineno}: {match.group(0)!r}")
    assert hits == [], "forbidden internal terms found:\n" + "\n".join(hits)


def test_repo_has_no_internal_review_or_appendix_references():
    """Code, tests, and docs (excluding uv.lock) contain no internal numbering."""
    text_suffixes = {".py", ".md", ".json", ".toml", ".yml", ".yaml", ".cu", ".cuh", ".c", ".h"}
    roots = [
        ROOT / "src",
        ROOT / "tests",
        ROOT / "docs",
        ROOT / "examples",
        ROOT / ".github",
    ]
    targets: list[Path] = [ROOT / "README.md", ROOT / "README_EN.md", ROOT / "pyproject.toml"]
    for base in roots:
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            rel = path.relative_to(ROOT).as_posix()
            if rel == "uv.lock" or path.suffix not in text_suffixes:
                continue
            targets.append(path)
    hits: list[str] = []
    for path in targets:
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            match = _REPO_FORBIDDEN_PATTERN.search(line)
            if match:
                hits.append(f"{path.relative_to(ROOT)}:{lineno}: {match.group(0)!r}")
    assert hits == [], "forbidden internal references found:\n" + "\n".join(hits)
