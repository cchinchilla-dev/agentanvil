"""Portability invariant: without the ``agentloom`` extra the backend module imports.

Creating `AgentLoomBackend` is what fails, with an `ImportError` that names the
extra. The subprocess hides AgentLoom even where the extra is installed.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from agentanvil.backends import agentloom as agentloom_backend

_WITHOUT_AGENTLOOM = """
import sys
sys.modules["agentloom"] = None
import agentanvil.backends.agentloom as backend
assert backend._AGENTLOOM_AVAILABLE is False
try:
    backend.AgentLoomBackend(gateway=None)
except ImportError as exc:
    print(exc)
"""


def test_agentloom_backend_module_imports_without_extra() -> None:
    result = subprocess.run(
        [sys.executable, "-c", _WITHOUT_AGENTLOOM], capture_output=True, text=True, check=True
    )

    assert "pip install 'agentanvil[agentloom]'" in result.stdout


def test_agentloom_backend_without_extra_raises_importerror_on_instantiation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(agentloom_backend, "_AGENTLOOM_AVAILABLE", False)

    with pytest.raises(ImportError, match=r"agentanvil\[agentloom\]"):
        agentloom_backend.AgentLoomBackend(gateway=None)  # type: ignore[arg-type]
