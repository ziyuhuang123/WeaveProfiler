# Seals and `verify`

Every passing `profile` call writes `seal.json` into its artifact directory.
Check whether an artifact directory still matches its seal with:

```
weaveprof verify <artifact dir> <source dir>
```

Or via MCP tool `verify(out_dir, source_dir)`. Both arguments are required so
that `code == 0` always means both artifacts and source files were checked.

## Four independent statuses

| field | what it checks |
|---|---|
| `produced` | every file inside `<artifact dir>` matches its sealed SHA-256 (no edits, deletions, or unexpected extra files) |
| `supplied` | every source file named in `input/probe.json` matches its recorded SHA-256 |
| `signature` | HMAC-SHA256 signature over `seal.json` using this machine's key |
| `required` | `seal.json` covers every required passing artifact listed in `summary.json` |

Each field is `ok`, `differs`, or `not_checked`. Any `not_checked` prevents
`code == 0`.

## Read-only key handling

`verify` is strictly read-only: if this machine does not have a sealing key
(`~/.weaveprof/seal.key`), `verify` **never** creates one — it returns
`signature: "not_checked"` and `code: 2`. Because keys are per-machine, run
`verify` on the machine that generated the artifacts.

## Exit codes

| `code` | meaning | action |
|---|---|---|
| `0` | matches its seal | safe to report results (see wording below) |
| `1` | source files changed since sealing | normal after kernel edits; rerun `profile` |
| `2` | artifacts altered, missing seal, bad signature, or unchecked field | stop and tell the user |

## Wording

Say **"matches its seal"**, not "verified". A symmetric HMAC seal proves that
the bytes have not changed since they were sealed with this machine's key; it
does not independently prove how those bytes were produced.
