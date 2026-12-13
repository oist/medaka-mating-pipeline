"""Make short, light proxy videos and a BORIS project for the Ready pass.

The full videos (3 x HEVC 1200x1200, 166 fps, a keyframe every 250 frames) make
BORIS slow to seek. Ready lies in the first minutes, so for every p2 observation
that has events but no Ready marker this writes, per camera, the first
--seconds of video at half size as H.264 with a keyframe every 10 frames. Frame
timestamps are passed through unchanged, and each proxy is checked to have
exactly the original's packet timestamps over that span, so a time read in the
proxy project is the time in the full video.

Outputs, under --media-root (the folder that holds medaka_behavior.boris):
    ready_proxy/<rec>/<cam>/<file>.mp4
    ready_pass.boris        only the selected observations, relative proxy paths
    ready_proxy/proxy_manifest.csv

Only Ready events are taken back from ready_pass.boris (merge_ready_back.py).

Usage:
    .venv\\Scripts\\python.exe analyses\\20261209_boris_ethogram_merge\\make_ready_proxies.py ^
        --media-root G:\\medaka-3D-data --ffmpeg-dir <folder with ffmpeg.exe and ffprobe.exe>
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROXY_DIR = "ready_proxy"
SRC_PREFIX = "medaka_202512\\"


def pts_list(ffprobe: Path, video: Path, seconds: float) -> list[str]:
    r = subprocess.run(
        [str(ffprobe), "-v", "error", "-select_streams", "v:0", "-read_intervals", f"%+{seconds + 1}",
         "-show_entries", "packet=pts_time", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True, check=True)
    return [t for t in r.stdout.split() if float(t) < seconds]


def make_one(ffmpeg: Path, ffprobe: Path, src: Path, dst: Path, seconds: float) -> dict:
    want = pts_list(ffprobe, src, seconds)
    if not (dst.exists() and pts_list(ffprobe, dst, seconds + 1) == want):
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".part.mp4")
        subprocess.run(
            [str(ffmpeg), "-hide_banner", "-loglevel", "error", "-y",
             "-hwaccel", "cuda", "-hwaccel_output_format", "cuda", "-t", str(seconds), "-i", str(src),
             "-vf", "scale_cuda=600:600", "-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "28",
             "-g", "10", "-bf", "0", "-fps_mode", "passthrough", "-an", "-map_metadata", "-1",
             "-movflags", "+faststart", str(tmp)], check=True)
        tmp.replace(dst)
    got = pts_list(ffprobe, dst, seconds + 1)
    if got != want:
        raise RuntimeError(f"Timestamps differ from the original: {dst} ({len(got)} vs {len(want)} frames)")
    return {"proxy": str(dst), "source": str(src), "frames": len(got),
            "last_pts": got[-1], "bytes": dst.stat().st_size}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--media-root", type=Path, required=True)
    ap.add_argument("--project", default="medaka_behavior.boris")
    ap.add_argument("--out-project", default="ready_pass.boris")
    ap.add_argument("--ffmpeg-dir", type=Path, required=True)
    ap.add_argument("--seconds", type=float, default=300.0)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    ffmpeg, ffprobe = a.ffmpeg_dir / "ffmpeg.exe", a.ffmpeg_dir / "ffprobe.exe"
    for exe in (ffmpeg, ffprobe):
        if not exe.exists():
            raise FileNotFoundError(exe)

    project = json.loads((a.media_root / a.project).read_text(encoding="ascii"))
    selected = {
        oid: o for oid, o in project["observations"].items()
        if o["events"] and "v1 annotation" not in o.get("description", "")
        and not any(e[2] == "Ready" for e in o["events"])
    }
    print(f"{len(selected)} observations selected")

    jobs = []
    for o in selected.values():
        for paths in o["file"].values():
            for p in paths:
                if not p.startswith(SRC_PREFIX):
                    raise ValueError(f"Unexpected media path {p}")
                jobs.append((a.media_root / p, a.media_root / PROXY_DIR / p[len(SRC_PREFIX):]))
    with ThreadPoolExecutor(a.workers) as pool:
        rows = list(pool.map(lambda j: make_one(ffmpeg, ffprobe, *j, a.seconds), jobs))
    for r in rows:
        print(r["frames"], r["proxy"])

    out = copy.deepcopy(project)
    out["observations"] = {}
    for oid, o in selected.items():
        new = copy.deepcopy(o)
        rename = {p: PROXY_DIR + "\\" + p[len(SRC_PREFIX):] for v in o["file"].values() for p in v}
        new["file"] = {k: [rename[p] for p in v] for k, v in o["file"].items()}
        mi = new["media_info"]
        for key in ("length", "fps", "hasVideo", "hasAudio", "display"):
            if key in mi:
                mi[key] = {rename[p]: val for p, val in mi[key].items() if p in rename}
        mi["length"] = {q: a.seconds for q in rename.values()}
        new["description"] = (o.get("description", "") + f" READY PASS: first {a.seconds:g} s proxy videos; "
                              "only Ready events are merged back.").strip()
        out["observations"][oid] = new
    out["project_name"] = Path(a.out_project).stem
    out["project_description"] = (f"Ready pass on proxy videos made from {a.project}. "
                                  "Only Ready events are merged back by merge_ready_back.py.")
    # ASCII-only: BORIS reads project files with the system code page.
    (a.media_root / a.out_project).write_text(json.dumps(out), encoding="ascii")

    man = a.media_root / PROXY_DIR / "proxy_manifest.csv"
    with man.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    total = sum(r["bytes"] for r in rows)
    print(f"{len(rows)} proxies, {total / 1e9:.1f} GB; project {a.media_root / a.out_project}")


if __name__ == "__main__":
    main()
