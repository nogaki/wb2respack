"""wb2respack: WannierBerri SAWF -> RESPACK dir-wan/dir-model for QE spin=0."""

import os
import sys
import tempfile
import types
from pathlib import Path


def ensure_gpaw_stub():
    """Register a tiny gpaw.rotation stub when gpaw is absent (irrep imports it)."""
    try:
        import gpaw.rotation  # noqa: F401
    except ImportError:
        g = types.ModuleType("gpaw")
        r = types.ModuleType("gpaw.rotation")

        def rotation(*a, **k):
            raise ImportError("gpaw not installed")

        r.rotation = rotation
        g.rotation = r
        sys.modules["gpaw"] = g
        sys.modules["gpaw.rotation"] = r


def ensure_numba_cache():
    """Use a writable NUMBA_CACHE_DIR before importing wannierberri/numba."""
    if os.environ.get("NUMBA_CACHE_DIR"):
        return
    try:
        (Path.home() / ".cache" / "numba").mkdir(parents=True, exist_ok=True)
    except OSError:
        os.environ["NUMBA_CACHE_DIR"] = str(Path(tempfile.gettempdir()) / "wb2respack-numba-cache")
