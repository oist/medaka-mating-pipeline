"""Run the six-recording study's reference, scoring and report scripts on this folder's config.

The scripts in ``analyses/20261108_six_recording_identity`` read ``config.toml`` from their own
folder (module-level ``HERE``). They are imported unchanged and pointed at this folder instead,
so K_1, P_1, E_1, G_1 and O_1 are scored with exactly the registered framework.

    .venv\\Scripts\\python.exe analyses/20261127_identity_scoring_60s/run_scoring.py references
    .venv\\Scripts\\python.exe analyses/20261127_identity_scoring_60s/run_scoring.py score \\
        --variant per_recording --candidates A0 N_carry S G
    .venv\\Scripts\\python.exe analyses/20261127_identity_scoring_60s/run_scoring.py report \\
        --tags per_recording_A0-N_carry-S-G

Needs ``configs/paths.local.toml`` whose ``raw_data_dir`` parent holds ``work/``,
``review_packages/`` and ``reconstruction_3d/`` (the bucket layout).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
# this repository's copy of the study; it uses medaka-3d (analyses/medaka3d_checkout.py)
from medaka3d_checkout import STUDY, require_medaka3d_python  # noqa: E402
STEPS = {"references": "build_references", "score": "score_candidates", "report": "report_study"}


def load(name: str):
    spec = importlib.util.spec_from_file_location(f"six_{name}", STUDY / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(STUDY))
    spec.loader.exec_module(module)
    module.HERE = HERE  # read this folder's config.toml
    return module


def main() -> None:
    require_medaka3d_python()
    if len(sys.argv) < 2 or sys.argv[1] not in STEPS:
        raise SystemExit(f"usage: run_scoring.py {{{'|'.join(STEPS)}}} [arguments of that script]")
    module = load(STEPS[sys.argv[1]])
    args = sys.argv[2:]
    if sys.argv[1] == "references":
        if args:
            raise SystemExit("build_references takes no arguments")
        module.main()
    else:
        module.main(args)


if __name__ == "__main__":
    main()
