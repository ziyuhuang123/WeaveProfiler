"""Shared helpers for the tests."""

import json
from pathlib import Path

import pytest

DATA = Path(__file__).parent / "data"
EXAMPLES = sorted((DATA / "examples").iterdir())


@pytest.fixture(params=EXAMPLES, ids=lambda path: path.name)
def example_dir(request) -> Path:
    """Each of the three example input directories in turn."""
    return request.param


@pytest.fixture
def write_input(tmp_path):
    """Write a dict as `<tmp>/<name>` and return the directory."""

    def write(name: str, content: dict) -> Path:
        (tmp_path / name).write_text(json.dumps(content), encoding="utf-8")
        return tmp_path

    return write


@pytest.fixture(autouse=True)
def no_real_sudo(monkeypatch):
    """Ensure tests never invoke the system `/usr/bin/sudo` by default."""
    from weaveprof.backends.nvidia import backend as nvidia

    monkeypatch.setattr(nvidia, "SUDO", "/nonexistent/sudo-in-tests")  # a test's own fake, or none


@pytest.fixture(autouse=True)
def private_home(tmp_path_factory, monkeypatch) -> Path:
    """Give each test a clean temporary HOME and clear host-root override variables so
    no test reads or writes the user's real `~/.claude.json`, `~/.qwen`, `~/.gemini`,
    `~/.codex`, or `~/.weaveprof` directories.
    """
    from weaveprof.engine.formats import paths

    home = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("HOME", str(home))
    for moved in ("QWEN_HOME", "CODEX_HOME", paths.ENGINE_HOME_ENV):
        monkeypatch.delenv(moved, raising=False)
    return home


@pytest.fixture
def private_runs() -> Path:
    """The default run directory of this test under `private_home`."""
    from weaveprof.engine.formats import paths

    return paths.runs()


@pytest.fixture
def private_key() -> Path:
    """The sealing key path of this test under `private_home`."""
    from weaveprof.engine.formats import paths

    return paths.seal_key()


def _real_sudo():
    from weaveprof.backends.nvidia import backend as nvidia

    return nvidia.SUDO


REAL_SUDO = _real_sudo()  # the engine's, before any test changes it
