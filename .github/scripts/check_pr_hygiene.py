#!/usr/bin/env python3
"""Enforce industrial small-PR hygiene gates on pull requests.

Limits (excluding lockfiles and binary assets):
  - At most MAX_FILES (10) changed files
  - At most MAX_SRC_LINES (500) changed lines (add + del) outside tests/
  - At most MAX_TOTAL_LINES (800) changed lines including tests/
  - Non-empty PR title (>= 10 chars) and description (>= 20 chars)

Maintainers can explicitly bypass size limits on justified refactors by
applying the `large-pr-approved` label.
"""

from __future__ import annotations

import argparse
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

MAX_FILES = 10
MAX_SRC_LINES = 500
MAX_TOTAL_LINES = 800
MIN_TITLE_CHARS = 10
MIN_BODY_CHARS = 20

IGNORED_LOCKFILES = frozenset({"uv.lock"})


@dataclass(frozen=True)
class FileStat:
    path: str
    added: int
    deleted: int
    binary: bool

    @property
    def total(self) -> int:
        return self.added + self.deleted


def parse_numstat(output: str) -> list[FileStat]:
    """Parse `git diff --numstat` output into structured per-file counts."""
    stats: list[FileStat] = []
    for raw in output.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split("\t", 2)
        if len(parts) != 3:
            continue
        add_s, del_s, path = parts
        if add_s == "-" or del_s == "-":
            stats.append(FileStat(path=path, added=0, deleted=0, binary=True))
        else:
            stats.append(FileStat(path=path, added=int(add_s), deleted=int(del_s), binary=False))
    return stats


def evaluate_pr(
    stats: list[FileStat],
    *,
    title: str,
    body: str,
    bypass_size: bool = False,
    max_files: int = MAX_FILES,
    max_src_lines: int = MAX_SRC_LINES,
    max_total_lines: int = MAX_TOTAL_LINES,
) -> tuple[list[str], dict[str, int]]:
    """Return `(errors, metrics)` for a pull request."""
    counted = [
        f for f in stats if not f.binary and Path(f.path).name not in IGNORED_LOCKFILES
    ]
    n_files = len(counted)
    src_lines = sum(f.total for f in counted if not f.path.startswith("tests/"))
    test_lines = sum(f.total for f in counted if f.path.startswith("tests/"))
    total_lines = src_lines + test_lines

    errors: list[str] = []
    if len(title.strip()) < MIN_TITLE_CHARS:
        errors.append(
            f"PR title is too short ({len(title.strip())} chars; minimum {MIN_TITLE_CHARS})."
        )
    if len(body.strip()) < MIN_BODY_CHARS:
        errors.append(
            f"PR description is too short ({len(body.strip())} chars; minimum {MIN_BODY_CHARS})."
        )
    if not bypass_size:
        if n_files > max_files:
            errors.append(
                f"Too many changed files: {n_files} > {max_files} "
                "(split unrelated changes into separate PRs, or request `large-pr-approved`)."
            )
        if src_lines > max_src_lines:
            errors.append(
                f"Too many non-test changed lines: {src_lines} > {max_src_lines} "
                "(keep each PR focused under 500 non-test lines, or request `large-pr-approved`)."
            )
        if total_lines > max_total_lines:
            errors.append(
                f"Too many total changed lines: {total_lines} > {max_total_lines} "
                "(split into smaller atomic PRs, or request `large-pr-approved`)."
            )

    metrics = {
        "files": n_files,
        "src_lines": src_lines,
        "test_lines": test_lines,
        "total_lines": total_lines,
        "ignored_files": len(stats) - n_files,
    }
    return errors, metrics


def _write_summary(
    metrics: dict[str, int],
    errors: list[str],
    *,
    bypass_size: bool,
    stats: list[FileStat],
) -> None:
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    lines = [
        "### PR Hygiene Check",
        "",
        "| Metric | Measured | Limit |",
        "| --- | ---: | ---: |",
        f"| Changed files (excl. lock/binary) | {metrics['files']} | <= {MAX_FILES} |",
        f"| Non-test changed lines | {metrics['src_lines']} | <= {MAX_SRC_LINES} |",
        f"| Test changed lines | {metrics['test_lines']} | — |",
        f"| Total changed lines | {metrics['total_lines']} | <= {MAX_TOTAL_LINES} |",
        "",
    ]
    if bypass_size:
        lines.append("> Size limits bypassed via `large-pr-approved` label.")
        lines.append("")
    if errors:
        lines.append("**Failures:**")
        lines.extend(f"- {err}" for err in errors)
    else:
        lines.append("**Status:** PASS")
    if stats:
        lines.extend(["", "<details><summary>Per-file diff breakdown</summary>", ""])
        for f in stats:
            delta = "binary" if f.binary else f"+{f.added}/-{f.deleted}"
            lines.append(f"- `{f.path}` ({delta})")
        lines.append("</details>")
    text = "\n".join(lines) + "\n"
    print(text)
    if summary_path:
        with Path(summary_path).open("a", encoding="utf-8") as fh:
            fh.write(text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check pull request size and metadata hygiene.")
    parser.add_argument("--base", required=True, help="Base commit SHA")
    parser.add_argument("--head", required=True, help="Head commit SHA")
    parser.add_argument("--title", default=os.environ.get("PR_TITLE", ""))
    parser.add_argument("--body", default=os.environ.get("PR_BODY", ""))
    parser.add_argument("--bypass-size", action="store_true")
    args = parser.parse_args(argv)

    diff_out = subprocess.check_output(
        ["git", "diff", "--numstat", f"{args.base}...{args.head}"],
        text=True,
        encoding="utf-8",
    )
    stats = parse_numstat(diff_out)
    errors, metrics = evaluate_pr(
        stats,
        title=args.title,
        body=args.body,
        bypass_size=args.bypass_size,
    )
    _write_summary(metrics, errors, bypass_size=args.bypass_size, stats=stats)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
