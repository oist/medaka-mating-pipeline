"""Export one review package's 3D tracks named F / M1 / M2 by an ID-pass ledger.

``python -m scripts.review.export_named <package> [--ledger-dir <package>/appearance_pass_S]``

Reads ``review_data.npz`` (the cleaned 3D body nodes the review GUI draws) and a ledger folder
(default ``<package>/id_pass``; or an appearance pass seeded by ``scripts.review.appearance_pass``).
Names come from the ledger's ``label`` and ``swap`` events, replayed in frame order, exactly as the
ID-pass GUI shows them. Writes ``<package>/exports/<ledger folder name>/named_3d.csv.gz`` and
``named_3d.json`` there (never into the ledger folder, which holds human-made data).

One row per frame and fish (``label`` F/M1/M2), columns:

* ``frame``, ``time_s`` (frame / package fps), ``package_id`` (ID_1..ID_3 of the package);
* ``X/Y/Z`` the package's 3D centroid; ``<node>_X/Y/Z`` every body node (``nodes3d_filled``) and
  ``<node>_source`` (0 triangulated, 1 one view + body model, 2 body model only, 3 spike replaced,
  -1 missing; as in ``review_data``);
* ``is_interpolated`` (centroid filled across a chain gap by the export);
* ``usable`` - inside a segment of the ledger's ``id_segments.csv`` (written by the GUI on closing:
  watched, after the analysis start, not in an X range, not in a danger run holding a name change);
  this is the human-checked identity; ``False`` everywhere when the ledger has not been reviewed;
* ``x_marked`` - inside an X (unusable) range, ``x_by`` ``human``, ``seed`` or ``none`` (a seeded appearance
  pass marks the stretches where the run names nobody);
* ``pose_bad`` - inside a B (wrong pose) range of this fish.

For analysis take ``usable & ~pose_bad``. Positions are the reconstruction's; only identity is
human-checked.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = ("F", "M1", "M2")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def owners(events: pd.DataFrame, n: int, fish_ids: list[str]) -> np.ndarray:
    """``(n, 3)`` label index of each package id per frame from label + swap events (-1 before naming)."""
    lab = events[events["kind"] == "label"]
    if lab.empty:
        raise SystemExit("the ledger names no fish (no label events)")
    first = int(lab["frame"].astype(int).min())
    cur = np.full(len(fish_ids), -1, np.int8)
    for r in lab.itertuples():
        cur[fish_ids.index(str(r.fish))] = LABELS.index(str(r.value))
    out = np.full((n, len(fish_ids)), -1, np.int8)
    sw = events[events["kind"] == "swap"].copy()
    sw["f"] = sw["frame"].astype(int)
    sw = sw.reset_index().sort_values(["f", "index"], kind="stable")
    cursor = first
    for r in sw.itertuples():
        out[cursor: r.f] = cur
        a, b = (fish_ids.index(x) for x in str(r.fish).split("|"))
        cur[a], cur[b] = cur[b], cur[a]
        cursor = max(cursor, r.f)
    out[cursor:] = cur
    return out


def ranges(events: pd.DataFrame, kind: str):
    e = events[events["kind"] == kind]
    for r in e.itertuples():
        a, b = int(r.frame), int(r.frame_end) if str(r.frame_end) not in ("", "nan") else int(r.frame)
        yield min(a, b), max(a, b), str(r.fish), str(r.session)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("package", type=Path, help="<review_root>/<exp>/<package>")
    ap.add_argument("--ledger-dir", type=Path, default=None, help="default <package>/id_pass")
    args = ap.parse_args(argv)
    ledger = args.ledger_dir or args.package / "id_pass"
    fps = float(json.loads((args.package / "review_manifest.json").read_text(encoding="utf-8"))["fps"])
    with np.load(args.package / "review_data.npz") as z:
        frames = z["frames"].astype(int)
        fish_ids = [str(f) for f in z["fish_ids"]]
        node_names = [str(s) for s in z["node_names"]]
        xyz = z["xyz"].astype(np.float32)
        nodes = z["nodes3d_filled"].astype(np.float32)
        source = z["node_source"].astype(np.int8)
        interp = z["is_interpolated"].astype(bool)
    n = len(frames)
    if not np.array_equal(frames, np.arange(frames[0], frames[0] + n)):
        raise SystemExit("package frames are not contiguous")
    events = pd.read_csv(ledger / "human_events.csv", dtype=str, keep_default_na=False)
    own = owners(events, n, fish_ids)

    usable = np.zeros(n, bool)
    seg_path = ledger / "id_segments.csv"
    if seg_path.is_file():
        for r in pd.read_csv(seg_path).itertuples():
            usable[int(r.start) - frames[0]: int(r.end) - frames[0] + 1] = True
    x_marked = np.zeros(n, bool)
    x_by = np.full(n, "none", object)
    for a, b, _fish, session in ranges(events, "danger"):
        sl = slice(a - frames[0], b - frames[0] + 1)
        x_marked[sl] = True
        x_by[sl] = "seed" if session.startswith("seed") else "human"
    pose = np.zeros((n, len(fish_ids)), bool)
    for a, b, fish, _s in ranges(events, "pose_bad"):
        cols = range(len(fish_ids)) if fish == "*" else [fish_ids.index(fish)]
        for k in cols:
            pose[a - frames[0]: b - frames[0] + 1, k] = True

    parts = []
    for k, pid in enumerate(fish_ids):
        named = own[:, k] >= 0
        d = {"frame": frames[named], "time_s": np.round(frames[named] / fps, 4),
             "label": np.array(LABELS)[own[named, k]], "package_id": pid,
             "X": xyz[named, k, 0], "Y": xyz[named, k, 1], "Z": xyz[named, k, 2]}
        for j, node in enumerate(node_names):
            for c, axis in enumerate("XYZ"):
                d[f"{node}_{axis}"] = nodes[named, k, j, c]
            d[f"{node}_source"] = source[named, k, j]
        d.update({"is_interpolated": interp[named, k], "usable": usable[named],
                  "x_marked": x_marked[named], "x_by": x_by[named], "pose_bad": pose[named, k]})
        parts.append(pd.DataFrame(d))
    table = pd.concat(parts, ignore_index=True).sort_values(["frame", "label"], kind="stable")
    out_dir = args.package / "exports" / ledger.name
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "named_3d.csv.gz"
    table.to_csv(out, index=False, float_format="%.3f")
    summary = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "tool": "scripts.review.export_named",
        "package": str(args.package), "ledger": str(ledger), "fps": fps, "rows": int(len(table)),
        "reviewed": seg_path.is_file(),
        "usable_frames_pct": round(100 * float(usable.mean()), 2),
        "x_marked_frames_pct": round(100 * float(x_marked.mean()), 2),
        "inputs": {name: {"path": str(p), "sha256": sha256(p)} for name, p in (
            ("review_data", args.package / "review_data.npz"),
            ("human_events", ledger / "human_events.csv"))
            + ((("id_segments", seg_path),) if seg_path.is_file() else ())},
        "output": {"path": str(out), "sha256": sha256(out)},
    }
    (out_dir / "named_3d.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("rows", "reviewed", "usable_frames_pct", "x_marked_frames_pct")}))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
