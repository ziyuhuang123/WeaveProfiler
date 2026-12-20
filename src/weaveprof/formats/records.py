"""The record buffer: what the recorder writes on the device, as the host reads
it back (Spec 4.1 item 2).

That clause is the one this layout answers to: one segment per warp, one clock
read and one write per record. This module is the host's side of it, and the
constants here mirror the recorder's header - a test compares the two, because
a layout spelled twice is a layout that can drift (Spec 9).

Responsible for: the layout of the buffer (segments, their headers, records,
tags) and splitting a buffer read back from one GPU into those parts.
Not responsible for: what the records add up to (decode); getting the
buffer from the device (runonce).

The layout is the recorder's: the constants here mirror those in its header,
and a test compares the two.

    segment s            starts at byte s * 16 * 2**segment_log2; one per warp
      record 0           the header: four u32: state and flags, count, launches, lost
      record 1..         16 bytes each: u64 clock, u32 tag, u32 aux
    after the segments   ten u32: grid x y z, block x y z, dynamic shared memory (bytes),
                         launch flags, then the 64-bit launch-owner token (lo, hi)

The launch-owner token is the buffer-wide admission guard: the first wave that wins a
segment ticket claims the whole buffer for its own dispatch, and a winner from a different
dispatch sets FLAG_MIXED_LAUNCH instead of recording. Two overlapping launches must never
splice one timeline out of two, so the reader refuses a flagged buffer outright.

What the header asks of whoever builds and reads the buffer (written out at
the top of wp_recorder.cuh):

- a segment of 2**segment_log2 records holds at most 2**segment_log2 - 1 of
  them, its header included, so 2**segment_log2 must be at least the count of
  the counting build plus one;
- a probe's id, without TAG_END, is below TAG_CLOSE (0x0800_0000): the bits
  above are the recorder's own tags;
- `grid` and `block` are the size of the recorded launch: compare them with
  the constants of the build, or warps that were not counted, or two warps
  sharing a segment, go unnoticed. `dynamic_shared` is the shared memory the
  launch added per CTA: the occupancy check's, which no compiled file holds.
"""

from dataclasses import dataclass

import numpy as np

BASE = 0x6000_0000_0000  # device address of segment 0

RECORD = np.dtype([("clock", "<u8"), ("tag", "<u4"), ("aux", "<u4")])

STATE_OPEN = 1  # the profiled launch was still running
STATE_CLOSED = 2  # it returned; `count` is final
FLAG_UNWRAPPED = 4  # in the state word: a function with probes was entered by a call not wrapped
FLAG_STALE = 8  # in the state word: a caller wrote with its cursor while it was handed over
HANDED = 0x8000_0000  # in the count word: the cursor was left in the header, not held
FLAG_MIXED_LAUNCH = 1  # in the launch-flags word: two overlapping launches claimed this buffer

TAG_END = 0x8000_0000  # set by the injector in the id of a probe that ends something
TAG_OPEN = 0x4000_0000  # entry anchor: clock is the global timer in ns, aux the SM
TAG_CLOSE = 0x0800_0000  # exit anchor: the same
TAG_CLOCK = 0x1000_0000  # follows each anchor: the cycle counter at that moment

# In an entry anchor's aux word: the remaining bits are a sparse physical unit ID.
# The raw hardware coordinate is preserved as the unit's stable identity; the display row
# comes from a mapping that does not depend on which units this run happened to observe.
# Backends with already-dense IDs leave the marker clear.
AUX_SPARSE_PHYSICAL = 0x8000_0000

_INFO_WORDS = 10


def buffer_bytes(segment_log2: int, n_segments: int) -> int:
    """How much the host maps: the segments, then the launch's sizes, shared memory,
    launch flags and the 64-bit launch-owner token."""
    return (n_segments * 16 << segment_log2) + 4 * _INFO_WORDS


@dataclass(frozen=True)
class Buffer:
    """One GPU's buffer after a run, by segment."""

    state: np.ndarray  # per segment: STATE_OPEN, STATE_CLOSED, or 0 if never opened
    unwrapped: np.ndarray  # per segment: a call to a function with probes was not wrapped
    stale: np.ndarray  # per segment: a caller wrote while a callee held its cursor
    count: np.ndarray  # per segment: records in the segment, the header included
    launches: np.ndarray  # per segment: launches of the kernel this warp saw
    lost: np.ndarray  # per segment: records that did not fit
    records: np.ndarray  # [segment, index] of RECORD; index 0 is the header's place
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    dynamic_shared: int  # bytes of shared memory the launch added per CTA
    mixed_launch: bool = False  # two overlapping launches claimed this buffer: refuse it
    launch_owner: int = 0  # the dispatch token that claimed the buffer (0: none claimed it)


def split(raw: bytes, segment_log2: int, n_segments: int) -> Buffer:
    """Take apart a buffer read back from the device. In the counting build
    `segment_log2` is 0: a segment is its header alone."""
    size = buffer_bytes(segment_log2, n_segments)
    segments = np.frombuffer(raw, dtype=np.uint8, count=size - 4 * _INFO_WORDS)
    headers = segments.reshape(n_segments, -1)[:, :16].copy().view("<u4")
    info = np.frombuffer(raw, dtype="<u4", count=_INFO_WORDS, offset=size - 4 * _INFO_WORDS)
    return Buffer(
        state=headers[:, 0] & (STATE_OPEN | STATE_CLOSED),
        unwrapped=(headers[:, 0] & FLAG_UNWRAPPED) != 0,
        stale=(headers[:, 0] & FLAG_STALE) != 0,
        count=headers[:, 1] & ~np.uint32(HANDED),
        launches=headers[:, 2],
        lost=headers[:, 3],
        records=segments.view(RECORD).reshape(n_segments, 1 << segment_log2),
        grid=tuple(int(n) for n in info[0:3]),
        block=tuple(int(n) for n in info[3:6]),
        dynamic_shared=int(info[6]),
        mixed_launch=(int(info[7]) & FLAG_MIXED_LAUNCH) != 0,
        launch_owner=int(info[8]) | (int(info[9]) << 32),
    )
