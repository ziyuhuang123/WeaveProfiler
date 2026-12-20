# Seals and `verify`

`profile` writes `seal.json` when `code == 0` and a signing key is available; with no
key it writes a notice and `code == 0` stands. Check it with `weaveprof verify <artifact
dir> <source dir>` or MCP `verify(out_dir, source_dir)`; both arguments are required.

## Four independent statuses

| field | what it checks |
|---|---|
| `produced` | every file inside `<artifact dir>` matches its sealed SHA-256 (no edits, deletions, or unexpected extra files) |
| `supplied` | every source file named in `input/probe.json` matches its recorded SHA-256 |
| `signature` | HMAC-SHA256 signature over `seal.json` using this machine's key |
| `required` | `seal.json` covers every required passing artifact listed in `summary.json`, plus any runtime-injection manifest it names |

Each field is `ok`, `differs`, or `not_checked`; any `not_checked` prevents `code == 0`.

## Runtime-injection evidence

A `.sass` call also seals `runtime_manifests` (per run/device: `run`, `name`,
`sha256`, `pid`, `gpu_uuid`), kept and re-hashed in the artifact directory;
`verify` holds them to the same rule as `files`, and an empty list is a
build-time call, not a checked claim. All instrumented runs must agree on
identity, devices, sites and recorded code; after a run 6 retry the instances
are rebuilt from the FINAL manifest so the gates and the seal judge one byte set.

## Read-only key handling

`verify` is read-only and **never** creates a key: without `~/.weaveprof/seal.key` it
returns `signature: "not_checked"`, `code: 2`. Keys are per-machine; verify where produced.

## Exit codes

| `code` | meaning | action |
|---|---|---|
| `0` | matches its seal | safe to report results (see wording below) |
| `1` | source files changed since sealing | normal after kernel edits; rerun `profile` |
| `2` | artifacts altered, missing seal, bad signature, or unchecked field | stop and tell the user |

## Wording

Say **"matches its seal"**, not "verified". A symmetric HMAC seal proves the bytes have
not changed since sealing with this machine's key, not how they were produced.
