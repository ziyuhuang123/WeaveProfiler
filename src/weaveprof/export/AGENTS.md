# Export (`src/weaveprof/export/`)

L3 Capability package converting decoded `Timeline` and aligned `CaptureData` into human-facing artifacts:

- `__init__.py`: shared `Selection`, `CtaFeatures`, `cta_features()`, `select()`, `cta_spans()`, `warp_roles_of()`, and `warp_roles_by_cta()`.
- `figure.py`: static multi-panel overview figure (`overview.png`) — public entry points, Panel C, metadata and composition; re-exports every name its internal modules own.
- `_colors.py`: region family classification and the publication palette.
- `_typography.py`: duration/row-label formatting, ticks, margin measurement and rescue, legend fitting.
- `_async.py`: issue/wait pairing, in-flight depth segments, async strip and rail data.
- `_panel_b.py`: `Panel`/overview dataclasses and bar/tick primitives, the continuous-interval engine, Panel B and the multi-GPU overview.
- `_power.py`: Panel A curves, clock and board-power strips, hardware summary card.
- `_zoom.py`: warp-panel rendering, Panel D, micro-zoom window choice.
- `trace.py`: native Perfetto trace writer (`trace.perfetto-trace.gz`).

The internal modules form an acyclic graph (`_colors`/`_typography`/`_async` at the bottom, then `_panel_b`, then `_power`/`_zoom`, then `figure.py`); only `figure.py` composes them.

## Layering & Isolation Rules

- **Strict L3 boundary**: modules in `export/` may import ONLY from `weaveprof.export.*` and L4 Descriptions (`formats/`, `model.py`).
- NEVER import sibling L3 capabilities (`inject`, `runner`, `capture`, `decode`, `checks`, `seal`), L1/L2, or L5.
- **Zero vendor/tool leakage**: NEVER embed hardware vendor, GPU SKU, vendor-tool, or kernel-language strings in `export/*.py` (`test_layering.py`). Device names and hardware metadata arrive as opaque strings or `CaptureData`.

## Three-Way Consistency (`overview.png` <-> `summary.json` <-> `trace.perfetto-trace.gz`)

- **Shared detail selection (`select()`, `cta_features()`)**: when `asked.ctas` is given without `asked.sms`, resolve the requested CTA(s)' physical SM(s) directly from `timeline`. When neither is specified, extract per-CTA features, detect bimodal empty-path regions so near-zero empty-branch CTAs (e.g. cluster followers) do not count as effective coverage, filter to the reliable mainstream group maximizing `(len(effective_regions), active_warp_count)`, trim extreme duration outliers, and pick median SM busy time and median CTA duration.
- Both `figure.py` and `trace.py` consume this `Selection`, ensuring the SM enlarged in `overview.png` is prioritized in `trace.perfetto-trace.gz` and recorded in `summary.json["shown_in_figure"]`.
- **Shared five-state warp-role resolution**: `warp_roles_of()` and `warp_roles_by_cta()` delegate to `formats.probe.resolve_warp_roles()` with observed/unreliable warp sets and async wait participation (distinguishing active roles, explicit `idle`, `unobserved`, `inactive_path`, and `missing`, without `"/"`-joining multiple roles on uniform kernels). Presentation scopes still differ by view: Panel C aggregates roles per SM slot across CTAs sharing that slot (combining distinct roles such as `producer/consumer`) and may truncate long labels, whereas Panel D and Perfetto tracks label each `(cta, warp)` individually.

## Overview Figure Contracts (`figure.py`)

- **Pure layout vs rendering**: keep `layout()` pure-data (tested without drawing) and `write()` at 260 DPI across four panels plus a bottom hardware summary card:
  - Panel A: aligned hardware utilization curves (never synthesize curves when hardware samples are absent or unaligned).
  - Panel B (multi-GPU only, `multi_gpu_layout()` when `len(timelines) > 1`, shifting SMs/Warps/Zoom to C/D/E): chronological per-GPU timeline anchored at `shown_gpu`'s launch (`t=0`) on the shared X-axis (`shared_clock=True` when verified same-execution launch windows cover all GPUs, else local `t=0`), with exclusive stage binning, per-warp wait union, skew stats, compact grouping (`n_gpus > 16`), and `panel_gpus` metadata.
  - Panel B (1 GPU) / Panel C (multi-GPU): all-SM stage waterfall (`PANEL_B_IMG_W = 2000`) with white horizontal per-SM row separators (and slightly wider tick-group breaks) rendered above the raster so dense multi-SM plots keep every physical SM visually distinct while preserving `panel.raster.shape == (n_sms, PANEL_B_IMG_W, 3)`.
  - Panel C: representative SM timeline across three explicit regimes:
    1. Unfolded per-warp rows when `cta_count <= places` and `places * warps_per_cta <= PANEL_C_FOLD_THRESHOLD` (`24`), prefixed with real CTA IDs (`CTA {id} · Wxx` / `CTA {id}+ · Wxx`) when multiple CTAs concur on one SM, with role labels and async depth strips.
    2. Folded per-CTA staircase (`scope="per_cta_summary"`, `CTA {id}`, 1 CTA per row sorted by `(start, end, cta)`) when `cta_count <= places`, `places * warps_per_cta > 24` and the CTAs are genuinely concurrent (`places == cta_count <= PANEL_C_PER_CTA_MAX`, `16`), making concurrent CTAs visually unmistakable without collapsing rows.
    3. One representative CTA unfolded (`scope="single_cta"`, title `(C) SM {sm} · CTA {cta} — {n} warps`). `_panel_c_single_cta()` decides multi-wave FIRST: `len(on_sm) > places` (more CTAs than concurrent places) always unfolds one representative CTA, before any warp-row threshold is consulted; only when `cta_count <= places` do the row budget (`places * warps_per_cta > 24`) and non-concurrency (`places != cta_count`, or more than `PANEL_C_PER_CTA_MAX` CTAs) decide. `_representative_cta()` prefers Panel D's `zoom_cta` when it ran on this SM, else takes the median-duration CTA of the steady state when `len(waves) >= 3` (first and last busy stretches dropped as warm-up/tail, reason `steady-state CTA`); with one or two waves it takes the median-duration CTA over every CTA of the SM (reason `median-duration CTA`), never the first wave alone. `_cta_waves()` groups CTAs by the transitive closure of interval overlap into continuously busy stretches, not strictly simultaneous residency. Every real warp of that CTA is drawn (`W00..W{n-1}`), bars stay strictly inside its own interval, and `x_label` says how many CTAs the SM ran. `Panel.panel_cta` records the CTA actually drawn so `panel_c` metadata never names a CTA that is not on the page.
    4. NEVER pack waves into shared lane rows: there is no `per_lane` mode and no `Lane {p} · {k} CTAs` label — a packed row hides which warp did what.
  - Panel D: deterministic micro-zoom triggered when dense (`ZOOM_TRIGGER_DELTA_PX = 32.0`), when folded/high-concurrency, when repeated inner sub-phases are crushed (`ZOOM_SUBPHASE_CRUSH_PX = 6.0` with `ZOOM_CRUSHED_MIN_ITERS = 6`, slicing a 2–3 iter window covering the crushed sub-phase), or via an explicit caller-supplied `zoom_window`.
  - Top stage legend: keeps all declared regions when `<= LEGEND_FILTER_MIN_REGIONS` (`6`); when `> 6` regions are declared, always keeps `flagged` regions (taking precedence even over 0-event hiding) and every region reaching `>= LEGEND_MIN_VISIBLE_SHARE` (`1.5%`, with `1e-9` float tolerance) of Panel B painted pixels or any displayed Panel C/D row, hides unexecuted `0`-event regions (returning empty rather than showing dead branches if nothing ran), keeps a sole minor executed stage directly (no `+1 minor`), caps all-minor fallbacks to `<= 6` (`5` + `+2 minor` for 7 minors), and summarizes `>= 2` minor executed regions with a distinct dot-marker `+N minor (<1.5%)` entry (while leaving `summary.json`, Perfetto, and rendered panel bars lossless).
- **Panel D micro-zoom synchronization**: `Panel` stores `zoom_cta` and `zoom_reason`; `figure.write()` returns `{"zoom_cta": int, "zoom_reason": str | None}` when Panel D renders (or `{}` when omitted). `pipeline.py` writes `zoom_cta` into top-level `summary.json["shown_in_figure"]` and omits `zoom_reason` when empty/falsy (standard zoom paths produce a non-empty reason).
- **Local per-(op, CTA) async depth strips**: while `decode` aggregates `in_flight` per consumer group, `figure.py`'s `_reconstruct_async_strips()` filters locally per `(op_ref, cta)` using the full-pairing criterion—omitting depth strips only for CTAs where waiting warps do not cover every issue of that operation while valid sibling CTAs continue rendering normally (suppressing the `d=0` rail/legend only when no valid strips remain).
- **Hardware alignment omission**: when `decode.align_hardware()` rejects curves (relative duration mismatch exceeding `decode.ALIGN_RELAXED_LIMIT_PCT` (3%), or exceeding both `decode.ALIGN_LIMIT_PCT` (1%) and the short-kernel sampling-period slack), curves are omitted (never stretched); `pipeline.py` appends per-GPU omission entries to `summary.json["notices"]`.
- **No figure without the requested Panel A**: when the caller asked for hardware (any mode but an explicit `--hardware off`) and the chosen display GPU has no aligned curve (`hw_aligned is None`), `pipeline.py` NEVER calls `figure.write()`. It removes any `overview.png` an earlier call left in the directory, records the reason in `notices` and in a `who="user"` `Check.ENVIRONMENT` problem (exit 2), and points at `--hardware off` for the software-only picture. A half-empty Panel A reads like a measurement that saw no hardware activity, so it is refused rather than drawn.

## Perfetto Trace Contracts (`trace.py`)

- **Zero runtime protobuf/network dependency**: hand-encode `TracePacket`, `TrackDescriptor`, and `TrackEvent` protobuf wire bytes directly using stdlib (`gzip`, `struct`) alongside NumPy timeline arrays; stream and release one SM at a time into `.perfetto-trace.gz`.
- **Track hierarchy**: emit one group track per GPU holding hardware counter tracks, one summary track per SM (`SM {sm}`), and detailed warp tracks (`CTA {cta} ...`) mounted directly as **siblings** under that GPU group (never nested inside SM tracks), linked by SM and CTA numbers.
- **Slice budget & multi-GPU accounting**: default cap is `BUDGET = 5_000_000` warp-detail slices across all GPUs/SMs (counter and per-SM summary tracks stay complete).
  - When total slices exceed `BUDGET`, full-call export (`only_selected=False`) splits budget evenly per GPU (`share = budget // n_gpus`), tries `shown.sms` first within each GPU's share (recording any priority SM exceeding its GPU share in `omitted_by_budget["figure_sms_omitted"]`), then iterates remaining SMs via evenly spaced `_spread()` order and stops early at the first ordinary SM exceeding the remaining share.
  - Returned metadata populates `summary.json["files"]["trace_covers"]`; `sms_chosen_for_detail` and `omitted_by_budget["sms"]` MUST remain strictly disjoint, and any SM exported on one GPU yet omitted on another MUST be listed separately in `omitted_by_budget["partially_omitted_sms"]`.
- **Post-hoc export & sealed-directory guard**: `trace.cost(timeline, shown)` returns `(asked, whole)`; post-hoc `pipeline.export_trace()` (`only_selected=True`) compares only `asked` against `BUDGET` (refusing over-budget selections rather than silently truncating). The sealed-directory guard (`paths.is_inside(effective, out_dir)`) rejecting writes inside `<out_dir>` lives in `cli.py` (default output is in the current working directory).

## Verification

```bash
uv run pytest -q tests/unit/test_figure.py tests/unit/test_trace.py tests/unit/test_layering.py
```
