"""Offline unit tests for `.github/scripts/check_pr_hygiene.py`."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).parents[2]
SCRIPT = ROOT / ".github" / "scripts" / "check_pr_hygiene.py"


def _load():
    spec = importlib.util.spec_from_file_location("check_pr_hygiene", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_parse_numstat_handles_text_and_binary_entries():
    mod = _load()
    raw = "12\t4\tsrc/weaveprof/cli.py\n-\t-\tdocs/assets/example.png\n80\t0\tuv.lock\n"
    stats = mod.parse_numstat(raw)
    assert [(s.path, s.added, s.deleted, s.binary) for s in stats] == [
        ("src/weaveprof/cli.py", 12, 4, False),
        ("docs/assets/example.png", 0, 0, True),
        ("uv.lock", 80, 0, False),
    ]


def test_evaluate_pr_passes_focused_pr_and_ignores_lockfile_and_binary():
    mod = _load()
    stats = [
        mod.FileStat("src/weaveprof/export/figure.py", 240, 80, False),
        mod.FileStat("tests/unit/test_figure.py", 250, 5, False),
        mod.FileStat("uv.lock", 1200, 900, False),
        mod.FileStat("docs/assets/overview.png", 0, 0, True),
    ]
    errors, metrics = mod.evaluate_pr(
        stats,
        title="fix(export): separate individual SM rows in Panel B",
        body="Adds white horizontal row separators for dense multi-SM waterfalls.",
    )
    assert errors == []
    assert metrics == {
        "files": 2,
        "src_lines": 320,
        "test_lines": 255,
        "total_lines": 575,
        "ignored_files": 2,
    }


def test_evaluate_pr_blocks_oversized_or_undescribed_prs_and_supports_bypass():
    mod = _load()
    many_files = [mod.FileStat(f"src/weaveprof/m{i}.py", 60, 0, False) for i in range(12)]
    errors, _ = mod.evaluate_pr(many_files, title="wip", body="fix")
    assert len(errors) == 4  # short title, short body, >10 files, >500 src lines

    # Maintainer opt-out label bypasses size limits while still enforcing title/body quality
    bypass_errors, _ = mod.evaluate_pr(
        many_files,
        title="refactor: rename internal schema types across layers",
        body="Approved mechanical rename verified offline and on hardware.",
        bypass_size=True,
    )
    assert bypass_errors == []
