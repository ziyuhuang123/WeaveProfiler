"""WeaveProfiler: in-kernel timelines for GPU kernels.

Given kernel source, a way to run it once, and a list of places to probe, the
engine builds an instrumented copy, runs both versions, checks that the
instrumented one still behaves like the original, and writes a figure, a
numeric summary and a Perfetto trace.

Layers. A module imports only from layers below its own, and the
capability modules do not import each other:

    access         cli, mcp_server, install
    orchestration  pipeline, doctor
    capabilities   inject, runner, capture, decode, checks, export, seal
    descriptions   formats, model, frontends, platforms, hosts
    in-kernel      recorders, runonce

Docstrings cite the interface specification by section: "UI N" is section N of
docs/ui.md (the definition of the user interfaces).
"""
