"""Copy Ready markers from ready_pass.boris into medaka_behavior.boris.

Only events with code "Ready" are copied. Other events in the Ready-pass project
are compared with the main project and any difference is reported, never
merged. An observation is skipped if it has no Ready yet, and the run stops if
one has more than one Ready or already has a different Ready in the main
project. The main project is backed up next to itself before it is rewritten.
Close BORIS before running this.

Usage:
    .venv\\Scripts\\python.exe analyses\\20261209_boris_ethogram_merge\\merge_ready_back.py ^
        --media-root G:\\medaka-3D-data
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

from cleanup_main_project import convert


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--media-root", type=Path, required=True)
    ap.add_argument("--project", default="medaka_behavior.boris")
    ap.add_argument("--ready-pass", default="ready_pass.boris")
    a = ap.parse_args()
    main_path, rp_path = a.media_root / a.project, a.media_root / a.ready_pass
    main_p = json.loads(main_path.read_text(encoding="ascii"))
    rp = json.loads(rp_path.read_text(encoding="ascii"))
    # ready_pass.boris predates the 2026-12-13 clean-up; apply it before comparing.
    rp, _, problems = convert(rp)
    if problems:
        raise SystemExit(f"Clean-up of {rp_path.name} failed: {problems}")

    added, not_done, already, other_diffs = [], [], [], []
    for oid, o in rp["observations"].items():
        target = main_p["observations"][oid]
        ready = [e for e in o["events"] if e[2] == "Ready"]
        have = [e for e in target["events"] if e[2] == "Ready"]
        rest_rp = sorted((e for e in o["events"] if e[2] != "Ready"), key=json.dumps)
        rest_main = sorted((e for e in target["events"] if e[2] != "Ready"), key=json.dumps)
        if rest_rp != rest_main:
            other_diffs.append(oid)
        if not ready:
            not_done.append(oid)
            continue
        if len(ready) > 1:
            raise SystemExit(f"{oid}: {len(ready)} Ready events in {rp_path.name}; keep one")
        if have:
            if [e[0] for e in have] == [ready[0][0]]:
                already.append(oid)
                continue
            raise SystemExit(f"{oid}: main project already has Ready at {[e[0] for e in have]}, "
                             f"Ready pass has {ready[0][0]}")
        target["events"] = sorted(target["events"] + ready, key=lambda e: e[0])
        added.append((oid, ready[0][0]))

    if added:
        backup = main_path.with_name(f"{main_path.stem}.before_ready_merge_{datetime.now():%Y%m%d_%H%M%S}.boris")
        shutil.copy2(main_path, backup)
        main_path.write_text(json.dumps(main_p), encoding="ascii")
        print(f"backup: {backup}")
    for oid, t in added:
        print(f"added Ready {t:9.3f} s  {oid}")
    print(f"already present: {already}")
    print(f"no Ready yet: {not_done}")
    if other_diffs:
        print(f"WARNING: non-Ready events differ between the projects (not merged): {other_diffs}")


if __name__ == "__main__":
    main()
