# Replay resource overview

Use the optional `replay` argument to `figure.write` for **one recorded device** when the
hardware sampling period is longer than a kernel launch. Keep the original recording
and its integrity checks intact. Write the extra figure outside the sealed directory.

* A shows the selected replay window in milliseconds. Give each percentage series its
  own explicit start and end times. The plot clips bins to the window, leaves gaps
  blank and weights the mean by measured duration. The returned metadata reports
  sample counts, coverage and reasons for unavailable metrics.
* B and C show the single captured launch in microseconds. B reserves controller
  slots above the software rows, including empty slots. Slot indices indicate
  occupancy, not a physical processor ID. Endpoint bars indicate alignment uncertainty.
  B and C share limits including controller activity before the first software tick.
* C retains individual events instead of aggregating dense intervals into ribbons.
  The normal zoom selection still drives D.

## Example with a decoded timeline

The example numbers below are synthetic. All times are integer nanoseconds relative
to the first software tick in the **same recording**. The replay window can start
after the software capture. Its curves cannot resolve individual events in B–D.

```python
from pathlib import Path

from weaveprof.engine.export import figure

event = figure.align_event(
    0, 3_000, 6_000, before=(-10_200, -9_800), after=(-10_100, -9_700)
)
overview = figure.Replay(
    start_ns=20_000_000,
    end_ns=60_000_000,
    metrics=(
        figure.Metric("AIC compute", ((20_000_000, 60_000_000, 2.4),)),
        figure.Metric("HBM read + write", (
            (20_000_000, 40_000_000, 24.0),
            (40_000_000, 60_000_000, 27.0),
        )),
        figure.Metric("Comm TX (out)", (
            (20_000_000, 40_000_000, 8.0),
            (40_000_000, 60_000_000, 12.0),
        )),
        figure.Metric("Comm RX (in)", (
            (20_000_000, 40_000_000, 6.0),
            (40_000_000, 60_000_000, 10.0),
        ), dashed=True),
    ),
    controller=figure.Controller("AICPU", capacity=6, events=(event,)),
    reference_note=(
        "AIC and HBM use device peaks. Communication uses a measured "
        "per-direction AllToAll reference."
    ),
)
metadata = figure.write(
    [timeline], probe, None, shown, Path("replay.png"),
    replay=overview, sm_count=96, unit_name="Core group", block_name="Block",
    unit_groups=(("AIC", 32, 0), ("AIV", 64, 32)),
    lane_names=("AIC", "AIV0", "AIV1"), lane_group_name="Subcore",
)
print(metadata["replay"])
```

If no outbound counter is valid, pass
`figure.Metric("Comm TX (out)", (), "No valid port counters")`.

Pass `events=()` for an empty controller track. Offset bounds come from bracketing
clock handshakes. Convert ticks to nanoseconds before calling `align_event`. For
each handshake subtract the sampled controller time from the preceding and following
software-clock reads. Intersect the resulting ranges on each side of the event.
Disjoint bounds cannot establish alignment. Do not move an event to make it fit.

## Preparing metrics

The caller validates provenance, selects the steady window and supplies percentages.
For useful compute, sum the operation counts divided by their precision-specific
peak rates, then divide by elapsed time and multiply by 100. For memory use the
measured read plus write bytes divided by elapsed time and peak bandwidth.

TX means outbound and RX means inbound at the selected device. Give the RX metric
`dashed=True` to keep overlapping directions visible. If measured rates are used as
denominators, pass a short `reference_note` identifying them in the footer.

For device TX and RX, check successful reads and port coverage for each direction.
Use the matching peak and units for that direction. A flit counter needs a verified
flit-rate reference or a documented byte conversion. A payload estimate or a failed
counter read cannot establish a device rate. Reject reset, incomplete or invalid
intervals upstream and retain the reasons in the capture audit. A valid zero belongs
in a measured interval. When a whole series is unavailable, supply its reason and
no intervals. This renderer does not collect counters or change CLI profiling gates.
