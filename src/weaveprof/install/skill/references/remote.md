# Remote GPU hosts

WeaveProfiler does not manage SSH, containers, job schedulers, file transfers,
or package installation. How you reach the GPU host and install `weaveprof`
(`pip`, `uv`, conda, or a prebuilt image) is up to you and the user.

wp exposes three simple contracts for any remote workflow:

## 1. Non-interactive CLI with single-line JSON output

Run the same commands on the GPU host without an interactive TTY:

```
weaveprof doctor
weaveprof profile <source dir> <input dir> --hardware <mode>
weaveprof verify <artifact dir> <source dir>
weaveprof trace <artifact dir> --sm 3,17 --gpu 0
```

- `doctor` prints one compact JSON object on stdout.
- `profile`, `verify`, and `trace` print their machine-readable JSON result as
  the **last line** of stdout and exit with `code` (`0`, `1`, `2`, `3`, or `64`
  for CLI usage errors). Parse the last line rather than scraping earlier logs;
  during multi-minute builds and runs, the CLI stays quiet until that final JSON
  line is printed at exit.

## 2. Synchronize source and the three input files

Keep the kernel source tree and your separate input directory (`run_once.py`,
`run.json`, `probe.json`) on the GPU host.

- `probe.json` records the SHA-256 hash of every declared source file. If the
  remote copy differs from the copy you read, wp stops and reports the exact
  file and hash mismatch instead of silently instrumenting wrong line numbers.
- Put cluster-specific GPU selection, locks, or job wrappers in `run.json`'s
  `wrap` and `env` fields. Do not wrap the entire `profile` invocation in a GPU
  lock — `wrap` already surrounds each GPU run while keeping compilation and
  decoding outside the lock.

## 3. Keep large artifacts on the GPU host

Check `files` in the final JSON line (sizes in bytes):

| category | files | handling |
|---|---|---|
| Small | `summary.json`, `feedback.json`, `overview.png`, `injected.diff`, `seal.json` | read directly or fetch back to review with the user |
| Large | `trace.perfetto-trace.gz`, `records.bin` | leave on the GPU host; give the user `host` and exact path |

Run `verify` and `trace` directly on the GPU host where `records.bin` and the
machine's sealing key live (see `references/seal.md` and `references/trace.md`).
Point `WEAVEPROF_HOME` and `--out` to a spacious local disk when `$HOME` has
tight inode quotas or when running independent single-GPU jobs concurrently.
