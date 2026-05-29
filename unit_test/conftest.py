"""Pytest conftest: put repo root on sys.path so top-level packages are importable."""
from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve().parent.parent
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))


def pytest_configure(config):
    """Register custom markers used by the test suite."""
    config.addinivalue_line(
        "markers", "slow: marks tests that load the full model (deselect with -m 'not slow')"
    )
