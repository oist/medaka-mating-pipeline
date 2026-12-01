"""Export S as the experimental default, preserving every withheld identity."""

import sys
from pathlib import Path

# The S/G export with the explicit --analysis-start-s (moved from medaka-3d's
# src/medaka3d/identity_candidate_export.py, which upstream still fixes 300 s).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from identity_candidate_export import export_cli  # noqa: E402

if __name__ == "__main__":
    export_cli("S")
