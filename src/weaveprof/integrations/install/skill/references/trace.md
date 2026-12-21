# Perfetto traces (`trace.perfetto-trace.gz`)

Every passing `profile` call writes `trace.perfetto-trace.gz` in `<artifact dir>`.
Users open it locally at `ui.perfetto.dev` (in-browser; nothing is uploaded).
**Do not copy the file** — traces are tens to hundreds of megabytes, so keep
them on the GPU host and hand the user `host` and the file path.

## Track layout

- One group per GPU with hardware counter tracks (when collected)
- One track per SM showing every CTA execution slice
- One track per warp showing nested region slices plus async waits (slices) and
  async issues (instant events)

All tracks share the same aligned time axis as `overview.png` and `summary.json`.

## Slice budget and re-exporting specific SMs or CTAs

`profile` exports warp-level detail across all SMs by default up to a 5 million
slice budget across all GPUs (decoupled from the single-CTA view in
`overview.png`). Read `files.trace_covers` in `summary.json` to see how many
slices and which SMs are covered without opening the file.

To inspect SMs or CTAs left out of the default budget, re-export from kept
`records.bin` using the CLI or MCP `export_trace`:

```
weaveprof trace <artifact dir> --sm 3,17 --gpu 0
weaveprof trace <artifact dir> --cta 0,4 --gpu 0 --out /tmp/cta0-4.perfetto-trace.gz
```

MCP `export_trace(out_dir, sm=..., cta=..., gpu=0, out=...)` accepts the same
options:
- Pass **exactly one** non-empty `sm` or `cta` list (passing neither, both, or
  an empty list is rejected).
- The output file must land **outside** `<artifact dir>` (both explicit `out`
  and omitted default paths inside `<artifact dir>` are refused so the sealed
  artifact directory is never modified).
- Failed `profile` runs do not keep `records.bin`, so re-exporting from them is
  refused rather than writing an empty trace.
