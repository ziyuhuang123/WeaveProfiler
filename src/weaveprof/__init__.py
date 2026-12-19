"""WeaveProfiler: in-kernel timelines for GPU kernels.

Given kernel source, a way to run it once, and a list of places to probe, the
engine builds an instrumented copy, runs both versions, checks that the
instrumented one still behaves like the original, and writes a figure, a
numeric summary and a Perfetto trace.

Layers. Dependencies flow strictly top-down (no upward imports). Within a layer,
`access` and `descriptions` allow intra-layer imports, `capabilities` modules
never import sibling capability modules, and `in-kernel` imports no `weaveprof`
modules:

    access         cli, mcp_server, install
    orchestration  pipeline, doctor
    capabilities   inject, runner, capture, decode, checks, export, seal
    descriptions   formats, model, frontends, platforms, hosts
    in-kernel      recorders, runonce

Docstrings cite the interface reference by section: "UI N" is section N of
docs/ui.md (the definition of the user interfaces and schemas).
"""

# The version this source tree is, for a run off PYTHONPATH with no `.dist-info` to ask.
# Mirrors `version` in pyproject.toml.
__version__ = "0.1.0"
