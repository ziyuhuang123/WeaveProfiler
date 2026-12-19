# Platforms (`src/weaveprof/platforms/`)

This package belongs to the **L4 Descriptions** layer. It defines the pure-data `Platform` schema and `Vendor` protocol (`base.py`), built-in GPU SKU presets (`b200.json`, `b300.json`, `h20.json`), and vendor implementations (`nvidia.py`).

`tests/unit/test_layering.py::test_no_device_or_frontend_names_above_the_descriptions` enforces zero vendor, device, and frontend names across L1–L3 (`CAPABILITIES | ORCHESTRATION | ACCESS`) **plus `model.py`** (even though `model` sits in L4). L5 In-Kernel (`recorders`, `runonce`) is intentionally outside that gate because it holds device-side code. Keep vendor/collector specifics inside `platforms/` and never let them enter `model.py` or L1–L3.

## Platform Detection & Precedence

`platforms.detect()` never elevates privileges. Resolution order:

1. **External override (`WEAVEPROF_PLATFORM_FILE`)**: `load_file(path)` validates the JSON against `Platform` and checks `vendor_of(platform)`; `OSError` and validation `ValueError` return `platform=None` with an explanation in `why`. Its explicit `compute_units` is kept verbatim and never overwritten by the driver.
2. **Built-in SKU presets**: `Vendor.platform_name(gpus, descriptions)` matches whole words of GPU model names reported by the vendor listing. Ambiguous multi-matches are refused rather than guessed.
3. **Generic architecture fallback**: When no preset matches, `Vendor.fallback_platform(gpus)` queries homogeneous `compute_cap` via `nvidia-smi --query-gpu=compute_cap` and selects a `_GENERIC_ARCHS` template. Mixed or unsupported compute capabilities return `platform=None`.

## Metric-Set Mapping & Validation

| Target | Built-in / Fallback | `metric_set` | Primary Rate | Secondary Rate |
| --- | --- | --- | --- | --- |
| SM 8.0 | `SM80` | `ga100` | `100000` Hz | `20000` Hz |
| SM 8.6 / 8.7 | `SM86` / `SM87` | `ga10x` | `100000` Hz | `20000` Hz |
| SM 8.9 | `SM89` | `ad10x` | `100000` Hz | `20000` Hz |
| SM 9.0 / H20 | `SM90` / `h20.json` | `gh100` | `100000` / `200000` Hz | `20000` Hz |
| SM 10.0 / 10.1 / B200 | `SM100` / `SM101` / `b200.json` | **`gb10x`** | `100000` Hz | `20000` Hz |
| SM 10.3 / B300 | `SM103` / `b300.json` | **`gb11x`** | `100000` Hz | `20000` Hz |

- `_parse_metric_sets(output)` only parses help output into a tuple of exact whole-token identifiers (returning `()` when none parse): it avoids substring hits (`gb10` vs `gb10x`), recognizes `--gpu-metrics-set` option prefixes while skipping other `--<opt>` lines—where a trailing `:` starts temporary suppression that resets on a subsequent affirmative header (such as `Possible values:`) or top-level non-option header after a blank line, without guaranteeing exclusion across arbitrary mixed multi-option help text—skips `WARNING`/`ERROR`/`FATAL` alert lines, tracks negative sections/rows (`unsupported`/`unavailable`/`not supported`), and strips parenthetical or semicolon exclusions.
- `Nvidia.check_metric_set(platform)` (exposed above L4 via `capture.check_metric_set(platform)`) runs `[nsys, "profile", "--gpu-metrics-set=help"]` in an isolated temporary `TMPDIR` with `ASK_TIMEOUT_S` timeout (**never `sudo`**), and converts missing binary, timeout, non-zero exit, temp-dir `OSError`, decode error, or an empty parse result into `{"name": ..., "supported": None, "why": ...}`.

## Dynamic SM-Count Override

- `Vendor.override_compute_units(platform, gpus)` queries live physical SM count via read-only `libcuda.so.1` (`cuDeviceGetAttribute(..., _CU_ATTR_MULTIPROCESSOR_COUNT=16)`) without creating a CUDA context.
- For both built-in JSON matches and generic fallbacks, a positive driver SM count overrides static `compute_units`; when the driver is unavailable, static `compute_units` remains the default.
- `platforms.detect()` guards the call via `getattr(vendor, "override_compute_units", None)` so minimal test doubles stay compatible.

## Hardware PMU Sampling Defaults

- **`WEAVEPROF_HW_DEVICES` defaults to `first`**: `_select_hardware_devices()` samples only the primary visible GPU at full `metric_frequency_hz`. In multi-GPU runs where `first_only` is active and at least one GPU matched collected metrics, unmatched sibling GPUs are marked `skipped_first: true` in `summary.json`.
- **Explicit `WEAVEPROF_HW_DEVICES=all`**: Samples every visible GPU at budgeted rate `min(metric_frequency_hz, max(metric_frequency_secondary_hz, metric_frequency_hz // n))`.
- **`WEAVEPROF_HW_FREQ_HZ` / `WEAVEPROF_NSYS`**: Override sampling frequency and `nsys` binary lookup respectively. `collector_command()` always passes `--wait=primary`.
- **One-shot low-frequency retry**: `pipeline.py` retries once at `metric_frequency_secondary_hz` (`20000` Hz on built-in presets) only when hardware mode is not `off`, no earlier hardware error occurred, at least one GPU has retryable `not_collected`, and the previous frequency is known and strictly greater than a positive secondary frequency.

## Ascend Device Identity & Binary Evidence (`ascend.py`)

- **One physical identity per card**: `DeviceIdentity` carries `runtime_ordinal`, `physical_device_id`, `collector_device_id`, `pci_bus` and `serial`. `_device_identities()` and `runonce/wp_runonce_acl.c::physical_card()` apply one four-quadrant rule: with a container card list (`ASCEND_VISIBLE_DEVICES`) the selection (`ASCEND_RT_VISIBLE_DEVICES`) indexes it **by position** — ordinal `n` is card `visible[selected[n]]`, or `visible[n]` when nothing selects; without a card list the selection names the physical cards themselves, and with neither variable the runtime ordinal is the physical card. Reading the two lists the other way round swaps the cards under an unsorted selection (`1,0` over `4,7`); an index past either list is `-1`, never card 0. Every key a measurement is matched on is `ascend-{physical_device_id}` (or `ascend-unknown-{ordinal}` when the ordinal names no card) — never the per-process ordinal, which two runs on different cards both call 0. `power_sampler()` uses the same mapping in both `first` and `all` scopes, and the C core spells the same uuid (`wp_card_uuid`) so the target's reported uuid matches the power samples byte for byte.
- **The target's chosen device is kept**: `wp_open` calls `aclrtGetDevice` first and only sets device 0 when no device is chosen yet, so a run that selected another card is never moved.
- **Per-function binary evidence**: `read_binaries()` cuts each function at its ELF symbol's `[st_value, st_value + st_size)` bounds and scans probe tags **inside that slice only**. An image without function symbols yields no instance, so `compiled_kernel` rejects the run instead of guessing. Instruction counts and `code` come from the toolchain's `llvm-objdump -d`; a target it cannot decode (`<not available>`, alone or after the raw machine-code column) gets empty ones and `structure` reports `instruction_evidence="unavailable"` rather than a measured zero.
- **Unmeasured resources are `None`**: the dav-c220 image exposes no per-thread register allocation or on-chip reservation, so `registers`/`shared` are `None` and `occupancy` discloses that residency rests on the architecture's thread/CTA limits.
- **Missing counters stay NaN**: `_pipe_samples()` keeps a PMU register the collection never sampled as NaN and computes a ratio only when numerator and denominator were both really counted. The HBM sensor counts on the device clock: without `time.db`'s mapping its samples are refused, never shifted by a guessed zero offset.

## Extending Platforms or Vendors

- **New GPU SKU**: Add `src/weaveprof/platforms/<sku>.json` matching `Platform`, including `curves[].label` and `curves[].short` so `export/figure.py` renders readable legends without vendor knowledge.
- **New vendor backend**: Implement `Vendor` (`base.py`) in `src/weaveprof/platforms/<vendor>.py` and register it in `VENDORS` (`__init__.py`), keeping all vendor terms out of `model.py` and L1–L3.

## Verification

```bash
.venv/bin/pytest -q tests/unit/test_descriptions.py tests/unit/test_doctor.py tests/unit/test_layering.py
```
