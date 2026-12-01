"""Locate the medaka-3d checkout that the scripts under ``analyses/`` run against.

The analyses here use the ``medaka3d`` package, its ``configs/paths.local.toml`` and its
unmodified analysis folders (for example ``analyses/20261031_p11_identity_evaluation``), so
they need a medaka-3d checkout and its virtual environment. The checkout is

1. ``$MEDAKA3D_ROOT`` if set, otherwise
2. ``medaka-3d`` next to this repository (the same default as
   ``scripts/reconstruction_3d/medaka3d_chain.py``).

Nothing falls back silently: a missing checkout, package or interpreter raises.

``require_medaka3d_python()`` re-runs the calling script under medaka-3d's interpreter when
it was started with another one, so ``python analyses/<folder>/<script>.py`` works from this
repository with any Python.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
ANALYSES = PIPELINE_ROOT / "analyses"


def _root() -> Path:
    env = os.environ.get("MEDAKA3D_ROOT")
    root = Path(env).resolve() if env else (PIPELINE_ROOT.parent / "medaka-3d").resolve()
    if not (root / "src" / "medaka3d" / "__init__.py").is_file():
        raise FileNotFoundError(
            f"medaka-3d checkout {root} has no src/medaka3d; clone it there or set MEDAKA3D_ROOT"
        )
    return root


def _python(root: Path) -> Path:
    for candidate in (root / ".venv" / "Scripts" / "python.exe", root / ".venv" / "bin" / "python"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"medaka-3d checkout {root} has no .venv; run `uv sync --locked` there first"
    )


MEDAKA3D = _root()
PY = _python(MEDAKA3D)
#: Unmodified analysis folder of medaka-3d that the appearance runs and the study call.
P11_ANALYSIS = MEDAKA3D / "analyses" / "20261031_p11_identity_evaluation"
#: The six-recording study, with this repository's changes (observed-position gate,
#: any-group recording names, explicit ``--analysis-start-s`` on the S/G export).
STUDY = ANALYSES / "20261108_six_recording_identity"


def require_medaka3d_python() -> None:
    """Re-run the current script under medaka-3d's interpreter unless already in it."""
    if Path(sys.prefix).resolve() == (MEDAKA3D / ".venv").resolve():
        return
    result = subprocess.run([str(PY), *sys.argv], check=False)
    raise SystemExit(result.returncode)
