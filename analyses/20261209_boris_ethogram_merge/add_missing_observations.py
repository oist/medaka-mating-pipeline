"""Add an empty observation to medaka_behavior.boris for every experiment folder
under <media-root>/medaka_202512 that has none yet.

Each new observation copies the settings of an existing one (--template), with
no events and the folder's three camera videos (top, side1, side2) at relative
paths. Length and fps come from ffprobe. The project is backed up next to
itself first. Close the project in BORIS before running this.

Usage:
    .venv\\Scripts\\python.exe analyses\\20261209_boris_ethogram_merge\\add_missing_observations.py ^
        --media-root G:\\medaka-3D-data --ffprobe <path to ffprobe.exe>
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

PREFIX = "medaka_202512"
CAMS = [("top_cam", "cam0_top.mp4"), ("side1_cam", "cam1_side.mp4"), ("side2_cam", "cam2_side.mp4")]
FOLDER = re.compile(r"^\d{8}_[A-Z]_\d_\d_FCMC(_P2)?$")
# 2026-12-13 user: N_2_3 data lost in an accident during the experiment; the _P2
# second recordings are not used.
EXCLUDE = {"20260115_N_2_3_FCMC", "20260106_E_2_1_FCMC_P2", "20260113_M_1_2_FCMC_P2"}


def probe(ffprobe: Path, video: Path) -> tuple[float, float]:
    r = subprocess.run([str(ffprobe), "-v", "error", "-select_streams", "v:0",
                        "-show_entries", "stream=r_frame_rate:format=duration", "-of", "json", str(video)],
                       capture_output=True, text=True, check=True)
    j = json.loads(r.stdout)
    num, den = j["streams"][0]["r_frame_rate"].split("/")
    return float(j["format"]["duration"]), float(num) / float(den)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--media-root", type=Path, required=True)
    ap.add_argument("--project", default="medaka_behavior.boris")
    ap.add_argument("--template", default="20260118_P_2_2_FCMC")
    ap.add_argument("--ffprobe", type=Path, required=True)
    a = ap.parse_args()
    path = a.media_root / a.project
    project = json.loads(path.read_text(encoding="ascii"))
    tmpl = project["observations"][a.template]

    folders = sorted(d.name for d in (a.media_root / PREFIX).iterdir() if d.is_dir() and FOLDER.match(d.name))
    missing = [f for f in folders if f not in project["observations"] and f not in EXCLUDE]
    today = datetime.now().strftime("%Y-%m-%d")
    unreadable = {}
    for rec in list(missing):
        bad = [c for c, n in CAMS if subprocess.run(
            [str(a.ffprobe), "-v", "error", str(a.media_root / PREFIX / rec / c / n)],
            capture_output=True).returncode != 0]
        if bad:
            unreadable[rec] = bad
            missing.remove(rec)
    for rec, bad in unreadable.items():
        print(f"SKIPPED {rec}: unreadable video in {bad}")
    for rec in missing:
        new = copy.deepcopy(tmpl)
        new["events"] = []
        new["date"] = datetime.now().isoformat(timespec="seconds")
        new["description"] = f"Added {today}; not annotated yet."
        rel = [f"{PREFIX}\\{rec}\\{cam}\\{name}" for cam, name in CAMS]
        for r in rel:
            if not (a.media_root / r).exists():
                raise FileNotFoundError(a.media_root / r)
        new["file"] = {str(i): ([rel[i - 1]] if i <= 3 else []) for i in range(1, 9)}
        info = {r: probe(a.ffprobe, a.media_root / r) for r in rel}
        new["media_info"] = {
            "length": {r: d for r, (d, _) in info.items()},
            "fps": {r: f for r, (_, f) in info.items()},
            "hasVideo": {r: True for r in rel},
            "hasAudio": {r: False for r in rel},
            "offset": {"1": 0.0, "2": 0.0, "3": 0.0},
        }
        project["observations"][rec] = new
        print(f"added {rec}: " + ", ".join(f"{d:.1f} s @ {f:g} fps" for d, f in info.values()))

    if not missing:
        print("nothing to add")
        return
    backup = path.with_name(f"{path.stem}.before_add_obs_{datetime.now():%Y%m%d_%H%M%S}.boris")
    shutil.copy2(path, backup)
    path.write_text(json.dumps(project), encoding="ascii")
    print(f"{len(missing)} added; {len(project['observations'])} observations; backup {backup}")


if __name__ == "__main__":
    main()
