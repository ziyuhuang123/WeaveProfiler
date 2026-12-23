"""Consistency gates for docs/, pyproject.toml, skill bundle, and quickstart example."""

import re
import stat
import sys
from pathlib import Path
from urllib.parse import unquote

from packaging.requirements import Requirement
from PIL import Image

import weaveprof
from weaveprof.engine import inject
from weaveprof.engine.formats import probe as probe_format
from weaveprof.engine.formats import run as run_format
from weaveprof.integrations import install

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

ROOT = Path(__file__).parents[2]
CODE = Path(weaveprof.__file__).parent
DOCS = {"UI": "ui.md"}
REFERENCE = re.compile(r"\b(UI)[ \t]+(\d+(?:\.\d+)*)\b")
HEADING = re.compile(r"^#{2,3} (\d+(?:\.\d+)?)[. ]", re.MULTILINE)
TABLE = "### 引擎的依赖"
NAMED = re.compile(r"`([A-Za-z0-9][A-Za-z0-9._-]*)`")

_SPEC_DOC = "spec" + ".md"
_INLINE_CODE = re.compile(r"(`+)([^`\n]+?)\1")
_INLINE_LINK = re.compile(r"!?\[[^\]]*\]\(([^)\n]*)\)")
_REF_LINK = re.compile(r"^[ \t]{0,3}\[([^\]]+)\]:[ \t]*(.*)$", re.MULTILINE)
_MD_HEADING = re.compile(r"^#{1,6}[ \t]+(.+?)[ \t]*#*[ \t]*$", re.MULTILINE)
_MD_INLINE_LABEL = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")

# Constructed from fragments so this test module does not embed banned literals.
_FORBIDDEN_TOKENS = (
    "heng" + "feng",
    "NEB" + "ULA",
    "h20-" + "mail",
    "b200-" + "mail",
    "b300-" + "mail",
    "gpu" + "lock",
    "L20" + "A",
    "L20" + "D",
    "01a2" + "748e",
    "2f0c" + "cb8a",
    "阿里" + "百炼",
    "oss/" + "v" + "2",
    "hooks" + ".py",
    "nsight-systems/" + "2026.1.3",
    "监" + "工",
    "主" + "设计",
    "/Us" + "ers/",
    "/Volumes/" + "Kioxia",
)
_PUBLIC_DOC_EXTRA_TOKENS = (
    "Spec " + "§",
    "Final " + "Polish",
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
    "|".join(
        [
            _REPO_FORBIDDEN_PATTERN.pattern,
            *(re.escape(tok) for tok in _PUBLIC_DOC_EXTRA_TOKENS),
            r"(?<!<)\b" + "v" + r"[012]\b",
            r"\bre" + r"write\b",
            r"\b" + re.escape(_SPEC_DOC) + r"\b",
            r"\bSp" + r"ec[ \t]+\d+(?:\.\d+)?\b",
            r"\bW" + r"ave[ \t]+\d+\b",
            r"\bconvention\s+\d+",
        ]
    ),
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


def _strip_fences(text: str) -> str:
    """Drop lines inside fenced code blocks (``` or ~~~), including empty fences."""
    kept: list[str] = []
    fence_char = ""
    fence_len = 0
    for line in text.splitlines():
        stripped = line.lstrip(" \t")
        indent = len(line) - len(stripped)
        if not fence_char:
            if indent <= 3 and stripped and stripped[0] in ("`", "~"):
                run = len(stripped) - len(stripped.lstrip(stripped[0]))
                if run >= 3 and (stripped[0] != "`" or "`" not in stripped[run:]):
                    fence_char, fence_len = stripped[0], run
                    continue
            kept.append(line)
        elif indent <= 3 and stripped.startswith(fence_char * fence_len):
            if not stripped.lstrip(fence_char).strip():
                fence_char, fence_len = "", 0
    return "\n".join(kept)


def _strip_code(text: str) -> str:
    """Remove fenced code blocks and inline code spans before scanning Markdown links."""
    return _INLINE_CODE.sub("", _strip_fences(text))


def _extract_link_targets(text: str) -> list[str]:
    """Extract raw targets from inline `[...](target)` and reference `[id]: target` links."""
    cleaned = _strip_code(text)
    targets: list[str] = []
    for raw in _INLINE_LINK.findall(cleaned):
        stripped = raw.strip()
        if not stripped:
            targets.append("")
        elif stripped.startswith("<") and ">" in stripped:
            targets.append(stripped[1 : stripped.index(">")].strip())
        else:
            targets.append(stripped.split()[0])
    for _label, rest in _REF_LINK.findall(cleaned):
        stripped = rest.strip()
        if not stripped:
            targets.append("")
        elif stripped.startswith("<") and ">" in stripped:
            targets.append(stripped[1 : stripped.index(">")].strip())
        else:
            targets.append(stripped.split()[0])
    return targets


def _heading_slugs(path: Path) -> set[str]:
    """Compute GitHub-style heading anchor slugs for a Markdown file."""
    cleaned = _strip_fences(path.read_text(encoding="utf-8"))
    seen: dict[str, int] = {}
    slugs: set[str] = set()
    for raw_title in _MD_HEADING.findall(cleaned):
        title = _MD_INLINE_LABEL.sub(r"\1", raw_title)
        title = re.sub(r"[`*~]", "", title).strip().lower()
        base = re.sub(r"[^\w\s-]", "", title)
        base = re.sub(r"[ \t]+", "-", base)
        count = seen.get(base, 0)
        seen[base] = count + 1
        slugs.add(base if count == 0 else f"{base}-{count}")
    return slugs


def _validate_png_asset(asset: Path) -> None:
    """Verify a PNG asset is a regular 0644 file that Pillow both verifies and decodes."""
    assert not asset.is_symlink(), f"{asset.name} must not be a symlink"
    assert asset.is_file(), f"missing asset: {asset}"
    mode = stat.S_IMODE(asset.stat().st_mode)
    assert mode == 0o644, f"{asset.name} permissions must be 0644, got {mode:04o}"
    with Image.open(asset) as img:
        assert img.format == "PNG", f"{asset.name} format is {img.format!r}, expected 'PNG'"
        img.verify()
    with Image.open(asset) as img:
        img.load()
        assert img.size[0] > 0 and img.size[1] > 0, f"{asset.name} has empty dimensions {img.size}"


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
    """Public docs, READMEs, AGENTS.md, skill bundle, and examples contain zero internal terms."""
    targets: list[Path] = [ROOT / "README.md", ROOT / "README_EN.md"]
    targets += [p for p in sorted((ROOT / "docs").rglob("*.md")) if p.name != _SPEC_DOC]
    targets += [
        p
        for p in sorted(ROOT.rglob("AGENTS.md"))
        if ".git" not in p.parts and ".venv" not in p.parts
    ]
    targets += sorted(install.SKILL_SOURCE.rglob("*.md"))
    targets += [p for p in sorted((ROOT / "examples").rglob("*")) if p.is_file()]
    hits: list[str] = []
    for path in targets:
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            match = _FORBIDDEN_PATTERN.search(line)
            if match:
                hits.append(f"{path.relative_to(ROOT)}:{lineno}: {match.group(0)!r}")
    assert hits == [], "forbidden internal terms found:\n" + "\n".join(hits)


def test_readme_and_docs_assets_and_local_links_exist():
    """All local links, anchors, and PNG assets in public docs and AGENTS.md are valid."""
    repo_root = ROOT.resolve()
    checked_docs = [
        ROOT / "README.md",
        ROOT / "README_EN.md",
        ROOT / "AGENTS.md",
        ROOT / "docs" / "cli-advanced.md",
    ]
    assets_seen: set[Path] = set()
    problems: list[str] = []
    slug_cache: dict[Path, set[str]] = {}

    for doc in checked_docs:
        assert doc.is_file(), f"missing doc: {doc}"
        doc_rel = doc.relative_to(ROOT).as_posix()
        for raw in _extract_link_targets(doc.read_text(encoding="utf-8")):
            if not raw:
                problems.append(f"{doc_rel}: empty link target")
                continue
            if raw.startswith(("http://", "https://", "mailto:")):
                continue
            path_part, _, fragment = raw.partition("#")
            target_path = doc if not path_part else (doc.parent / path_part)
            resolved = target_path.resolve()
            if not resolved.is_relative_to(repo_root):
                problems.append(f"{doc_rel} -> {raw}: escapes repository root")
                continue
            if not resolved.exists():
                problems.append(f"{doc_rel} -> {raw}: target does not exist")
                continue
            if fragment:
                if resolved.suffix.lower() != ".md":
                    problems.append(f"{doc_rel} -> {raw}: anchor on non-markdown target")
                    continue
                slugs = slug_cache.setdefault(resolved, _heading_slugs(resolved))
                want = unquote(fragment).strip().lower()
                if want not in slugs:
                    problems.append(f"{doc_rel} -> {raw}: missing heading anchor #{want}")
            if resolved.suffix.lower() == ".png":
                assets_seen.add(resolved)

    assert problems == [], "invalid local links in public docs:\n" + "\n".join(problems)

    expected_assets = {
        (repo_root / "docs" / "assets" / name)
        for name in (
            "architecture_zh.png",
            "architecture_en.png",
            "benchmark_4b_models.png",
            "benchmark_4c_kernels.png",
            "benchmark_4d_hardware.png",
            "benchmark_4e_effort.png",
            "example_b300_cublas_power.png",
            "example_amd_mi308x.png",
            "example_ascend_910b1_power.png",
            "example_ppu_zwm890p.png",
        )
    }
    assert expected_assets <= assets_seen
    for asset in sorted(expected_assets | set((repo_root / "docs" / "assets").glob("*.png"))):
        _validate_png_asset(asset)


def test_doc_gate_helpers_enforce_reference_forbidden_and_link_rules():
    """Sanity-check regex boundaries, code stripping, and forbidden-token matching."""
    assert REFERENCE.findall("see UI 1.2.999 and UI  999") == [("UI", "1.2.999"), ("UI", "999")]
    assert _FORBIDDEN_PATTERN.search("dtype='<V2'") is None
    for sample in (
        "v" + "0",
        "v" + "1",
        "v" + "2",
        "re" + "write",
        _SPEC_DOC,
        "Sp" + "ec 5.3",
        "W" + "ave 7",
    ):
        assert _FORBIDDEN_PATTERN.search(sample) is not None, f"failed to catch {sample!r}"
    md = "```md\n[ignored](nope.md)\n```\n`[inline](nope.md)` [ok](a.md) [empty]( )\n[ref]: b.md\n"
    assert _extract_link_targets(md) == ["a.md", "", "b.md"]
    assert _extract_link_targets("```\n```\n[broken](missing.md)\n") == ["missing.md"]
    assert "11-run_oncepy" in _heading_slugs(ROOT / "docs" / "ui.md")


def test_repo_has_no_internal_review_or_appendix_references():
    """Code, tests, and docs (excluding internal design spec and uv.lock) stay clean."""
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
            if rel in {f"docs/{_SPEC_DOC}", "uv.lock"} or path.suffix not in text_suffixes:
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
