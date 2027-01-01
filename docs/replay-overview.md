# Replay resource overview

Call `figure.write` with validated single-device measurements and an output
path outside the sealed recording. Use integer nanoseconds from the first
software tick.

* A shows independent hardware intervals. Optional `residency` rows share
  the axis and integrate time per pixel, including waits. Keep idle slots.
* B–D show a single launch. Pass its controller events separately. B and C
  include clock uncertainty. A replay average cannot resolve launch phases.

This synthetic example assumes a decoded launch at the start of the replay.

```python
from pathlib import Path
from weaveprof.engine.export import figure

event = figure.align_event(
    0, 13_000, 16_000, before=(-10_200, -9_800), after=(-10_100, -9_700)
)
overview = figure.Replay(
    start_ns=0,
    end_ns=60_000_000,
    metrics=(
        figure.Metric("HBM bandwidth", (
            (0, 20_000_000, 24.0), (40_000_000, 60_000_000, 27.0)
        ), complete_only=True),
        figure.Metric("Compute", ((0, 60_000_000, 2.4),)),
        figure.Metric("Comm out", ((0, 60_000_000, 8.0),)),
        figure.Metric("Comm in", ((0, 60_000_000, 6.0),), dashed=True),
    ),
    controller=figure.Controller("AICPU", capacity=6, events=(event,)),
    residency=(
        figure.Metric("AICPU 0", ((event[1], event[2], 100.0),)),
        *(figure.Metric(f"AICPU {i}", (), "idle") for i in range(1, 6)),
        figure.Metric("AIC ×32", ((0, 60_000_000, 83.0),)),
        figure.Metric("AIV ×64", ((0, 60_000_000, 91.0),)),
    ),
)
metadata = figure.write(
    [timeline], probe, None, selection, Path("replay.png"), replay=overview,
    sm_count=96, unit_name="Core group", block_name="Block",
    unit_groups=(("AIC", 32, 0), ("AIV", 64, 32)),
    lane_names=("AIC", "AIV0", "AIV1"), lane_group_name="Subcore",
)
print(metadata["replay"])
```

## Validity

Bracket controller reads with software-clock reads. Convert ticks before
subtracting timestamps. Disjoint offset bounds cannot establish alignment.
Use independently checked offsets for hardware. Never project hardware
averages onto a shorter software phase. By default, the renderer clips
intervals at the window edges. Set `complete_only=True` to reject partial bins.
Only measured time contributes to each metric's mean. Coverage is separate.

Normalize operation counts by precision-specific peak rate and elapsed time.
HBM uses read plus write bytes. Check units, direction, port coverage and
counter resets before aggregating communication. Use a documented flit size
or a measured reference and describe it in `reference_note`. Leave rejected
bins out. When a series has no valid observation, supply its label, empty
intervals and the reason. Preserve genuine zero readings.
