"""WeaveProfiler: in-kernel timelines for GPU kernels.

Given kernel source, a way to run it once, and a list of places to probe, the
engine builds an instrumented copy, runs both versions, checks that the
instrumented one still behaves like the original, and writes a figure, a
numeric summary and a Perfetto trace.

Package layout:
    integrations   CLI, MCP, installer and host descriptors
    engine         profiling protocol, source frontends, analysis and export
    backends       per-vendor profiles and collectors, shared device runtimes
    runonce        standard-library entry point for the target process

The dependency rules across these components are in docs/architecture.md.

Docstrings cite the interface reference by section: "UI N" is section N of
docs/ui.md (the definition of the user interfaces and schemas).
"""

# The version this source tree is, for a run off PYTHONPATH with no `.dist-info` to ask.
# Mirrors `version` in pyproject.toml.
__version__ = "0.1.0"
