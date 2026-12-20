# Install & Bundled Skill (`src/weaveprof/integrations/install/`)

This package belongs to the **L1 Access** layer (`__init__.py`, `_files.py`, `_hosts.py`, and the bundled skill under `skill/`). It registers WeaveProfiler's skill and—only when a local GPU is present—its MCP server with user-level agent hosts, and attempts to ensure the local sealing key exists and reports a diagnostic if key creation fails.

## User-Level Installation Invariants

- **Refuse `--system`**: `install(agent, system=True)` must raise `Refused` (exit code 2). WeaveProfiler writes strictly user-level agent registrations.
- **Zero shell or hook side effects**: Never edit shell startup files, never modify `PATH`, never elevate privileges, and never install host interceptor hooks.
- **Safe atomic writes (`_files.py`)**: Refuse symlinks at target paths, write via a sibling temporary file plus atomic rename, preserve a `.weaveprof-backup-*` copy before replacing any host-owned config file, and refuse malformed JSON or conflicting non-WeaveProfiler entries rather than overwriting them.
- **Failure progress & sealing key**: Top-level steps finished before a refusal (for example, after the full skill bundle finishes copying and a later pointer or MCP step fails) are preserved on `Refused.done`, whereas a mid-copy failure inside `_bundle()` does not record per-file partial progress. Sealing-key creation (`_sealing_key()` / `seal.ensure_key()`) returns an explicit diagnostic line on failure rather than raising `Refused`.

## Critical Directory Boundary: Never Place `AGENTS.md` Inside `skill/`

- Keep maintainer instructions at `src/weaveprof/integrations/install/AGENTS.md`.
- **Never** add `AGENTS.md` or internal notes inside `src/weaveprof/integrations/install/skill/`: `_hosts._bundle()` copies the entire `SKILL_SOURCE` (`install/skill/`) directory into user host directories, and `tests/unit/test_skill.py` counts **every** file under `install/skill/` toward strict line budgets and link checks.

## Bundled Skill Authoring Rules (`skill/SKILL.md` & `skill/references/*.md`)

- **Audience & tone**: Write concisely for external coding agents on arbitrary Linux GPU machines. Avoid cluster-specific assumptions, environment-specific shortcuts, and internal jargon. Keep one host-agnostic text (host names may appear only on lines listing `--agent` options).
- **Strict line budgets** (enforced by `tests/unit/test_skill.py`):
  - `skill/SKILL.md` `<= 150` lines (`MOST_SKILL_LINES`)
  - `skill/references/remote.md` `<= 80` lines (`MOST_REMOTE_LINES`)
  - Entire `skill/` bundle `<= 560` lines (`MOST_BUNDLE_LINES`)
- **Automated gates in `tests/unit/test_skill.py`**:
  - YAML front matter must declare `name: weaveprof` and a `description` longer than 40 characters.
  - Every `weaveprof ...` invocation in inline code or fenced blocks is parsed against `cli._parser()`.
  - Every `uv ...` command is checked against `uv` (skipped when `uv` is not found on `PATH`).
  - The preset `TOOL_NAMES` set (`profile`, `doctor`, `verify`, `export_trace`) must all be cited in `SKILL.md` and be a subset of the tools exposed by `mcp_server.server()`.
  - Every `` `references/*.md` `` link and `pitfalls.md item N` pointer must resolve to an existing file or numbered heading.

## Host Registration Modes & Adding a New Agent Host

| Mechanism | Handled by `_hosts.py` |
| --- | --- |
| Skill placement | Copies `SKILL_SOURCE` into `skill_dir/weaveprof/`, or copies under root and writes a marked pointer block in `instructions` (refusing if `instructions_override` exists) |
| MCP registration | Writes JSON `config` (preserving unknown keys + backup), runs host `mcp_cli`, or prints manual TOML entry (`format == "toml"`) without writing |

1. Add a pure-data description JSON at `src/weaveprof/integrations/hosts/<name>.json` matching `hosts.base.Host` (built-in hosts: `antigravity`, `claude-code`, `codex`, `qwen`).
2. Update `install/_hosts.py` only when a host introduces a new config or skill mechanism beyond the modes above.
3. Add regression coverage in `tests/unit/test_descriptions.py` and `tests/unit/test_install.py`.

## Verification

```bash
.venv/bin/pytest -q tests/unit/test_install.py tests/unit/test_skill.py tests/unit/test_layering.py
```
