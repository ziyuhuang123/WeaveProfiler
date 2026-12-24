"""Ascend NPU vendor backend (completed in follow-up backend registration PR)."""

from __future__ import annotations


class Ascend:
    """Placeholder owner module for `backends/ascend/` prior to full Vendor registration."""

    name = "ascend"
    devices_variable = "ASCEND_RT_VISIBLE_DEVICES"
    runonce_backend = "acl"
