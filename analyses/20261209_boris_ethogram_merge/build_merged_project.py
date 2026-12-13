"""Build one BORIS project on the p2 ethogram from the v1 and p2 projects.

Neither source project is modified. v1 event codes are rewritten through
ethogram_map.csv; the original v1 code is kept in each event's comment as
"[v1:<code>]". v1 point events mapped onto a p2 state behaviour become a
zero-length state (two identical events), as p2 already does for zero-length
events. v1 observations whose id already exists in p2 are not merged; their
events are written to a side file.

Media paths are rewritten from "videos_raw\\<rec>\\..." to
"<media-prefix>\\<rec>\\...", relative to the folder the project is opened from.

Usage:
    .venv\\Scripts\\python.exe analyses\\20261209_boris_ethogram_merge\\build_merged_project.py ^
        --v1 H:\\medaka_3d_tracking.boris --p2 H:\\medaka_behavioral_tagging.boris ^
        --media-root G:\\medaka-3D-data
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
READY = {
    "type": "Point event", "key": "R", "code": "Ready",
    "description": ("Whole scene stable: water surface and image stable in all three views, "
                    "hand and net have left. Analysis start marker."),
    "color": "#c2b3ff", "category": "", "modifiers": "", "excluded": "", "coding map": "",
}
OLD_PREFIX = "videos_raw\\"
# Subject corrections made in the archived CSV exports but never written back to
# the v1 BORIS project: (observation, t_min, t_max, from, to, v1 codes, reason).
SUBJECT_CORRECTIONS = [
    ("20251225_K_1_2_FCMC", 292.0, 394.0, "m1tf", "m2tf", {"Courtship", "Wrap"},
     "pipeline commit 4f95aef (2026-11-10) relabelled these bouts in the CSV export"),
]


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def btypes(project: dict) -> dict[str, str]:
    return {b["code"]: b["type"] for b in project["behaviors_conf"].values()}


def to_intervals(events: list, types: dict[str, str]) -> list[tuple]:
    """Pair BORIS toggle events the way BORIS exports them."""
    out, open_ = [], {}
    for t, subj, code, *_ in sorted(events, key=lambda e: e[0]):
        if types[code] == "Point event":
            out.append((subj, code, round(t, 3), round(t, 3)))
        elif (subj, code) in open_:
            out.append((subj, code, round(open_.pop((subj, code)), 3), round(t, 3)))
        else:
            open_[(subj, code)] = t
    if open_:
        raise ValueError(f"Unclosed state events: {open_}")
    return sorted(out)


def rewrite_media(obs: dict, prefix: str) -> None:
    def fix(path: str) -> str:
        if not path.startswith(OLD_PREFIX):
            raise ValueError(f"Unexpected media path {path}")
        return prefix + "\\" + path[len(OLD_PREFIX):]
    obs["file"] = {k: [fix(p) for p in v] for k, v in obs["file"].items()}
    mi = obs.get("media_info", {})
    # media_info may hold stale absolute-path keys from earlier sessions; leave those as they are.
    for key in ("length", "fps", "hasVideo", "hasAudio", "display"):
        if key in mi:
            mi[key] = {(fix(p) if p.startswith(OLD_PREFIX) else p): v for p, v in mi[key].items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--v1", type=Path, required=True)
    ap.add_argument("--p2", type=Path, required=True)
    ap.add_argument("--map", type=Path, default=HERE / "ethogram_map.csv")
    ap.add_argument("--media-root", type=Path, required=True,
                    help="Folder the project will be opened from; must contain <media-prefix>\\<rec>\\")
    ap.add_argument("--media-prefix", default="medaka_202512")
    ap.add_argument("--boris-csv", type=Path, default=REPO / "archive" / "boris")
    ap.add_argument("--merged-events", type=Path, default=HERE / "output" / "events_merged.csv")
    ap.add_argument("--out", type=Path, default=HERE / "output" / "medaka_behavior.boris")
    a = ap.parse_args()

    v1, p2 = load(a.v1), load(a.p2)
    m = pd.read_csv(a.map, dtype=str).fillna("")
    m1 = m[m["version"] == "v1"].set_index("behavior_raw")
    if (m1["p2_fine"] == "PENDING").any():
        raise ValueError("ethogram_map.csv still has PENDING v1 rows")
    code_map = {raw: ("Ready" if r.p2_fine == "ready" else r.p2_fine) for raw, r in m1.iterrows()}
    t1, t2 = btypes(v1), btypes(p2)

    out = copy.deepcopy(p2)
    if "Ready" not in t2:
        if any(b["key"] == READY["key"] for b in out["behaviors_conf"].values()):
            raise ValueError("Key R already used in p2 ethogram")
        out["behaviors_conf"][str(len(out["behaviors_conf"]))] = READY
    t_out = btypes(out)
    used_v1_codes = {e[2] for o in v1["observations"].values() for e in o["events"]}
    missing = used_v1_codes - set(code_map)
    if missing:
        raise ValueError(f"v1 codes missing from map: {missing}")
    for c in used_v1_codes:
        if code_map[c] not in t_out:
            raise ValueError(f"{c} -> {code_map[c]} not in merged ethogram")

    names = {s["name"] for s in out["subjects_conf"].values()}
    used_v1_subj = {e[1] for o in v1["observations"].values() for e in o["events"]}
    free_keys = iter(k for k in "90abcdefghij" if k not in {s["key"] for s in out["subjects_conf"].values()})
    for s in sorted(used_v1_subj - names):
        out["subjects_conf"][str(len(out["subjects_conf"]))] = {
            "key": next(free_keys), "name": s, "description": "v1 subject without direction"}

    skipped, n_point_to_state, n_corrected = {}, 0, 0
    for oid, obs in v1["observations"].items():
        if oid in out["observations"]:
            skipped[oid] = obs["events"]
            continue
        new = copy.deepcopy(obs)
        evs = []
        for t, subj, code, mod, comment, frame in obs["events"]:
            tag = f"[v1:{code}]"
            for c_oid, lo, hi, frm, to, codes, _why in SUBJECT_CORRECTIONS:
                if oid == c_oid and lo <= t <= hi and subj == frm and code in codes:
                    subj, tag, n_corrected = to, tag + f" [subject {frm}->{to}, see 4f95aef]", n_corrected + 1
            nc = code_map[code]
            comment2 = f"{comment} {tag}".strip()
            evs.append([t, subj, nc, mod, comment2, frame])
            if t1[code] == "Point event" and t_out[nc] == "State event":
                evs.append([t, subj, nc, mod, comment2, frame])
                n_point_to_state += 1
        new["events"] = sorted(evs, key=lambda e: e[0])
        new["description"] = (obs.get("description", "") + " v1 annotation; codes converted 2026-12-09 "
                              "with ethogram_map.csv; original code in comments.").strip()
        out["observations"][oid] = new

    for obs in out["observations"].values():
        rewrite_media(obs, a.media_prefix)
    missing_media = sorted({p for o in out["observations"].values() for v in o["file"].values() for p in v
                            if not (a.media_root / p).exists()})
    out["project_name"] = a.out.stem
    out["project_description"] = ("p2 ethogram; v1 observations converted 2026-12-09. Sources: "
                                  f"{a.v1.name} sha256 {sha256(a.v1)}, {a.p2.name} sha256 {sha256(a.p2)}.")

    # ---- verification against the BORIS CSV exports -------------------------
    ref = pd.read_csv(a.merged_events)
    problems = []
    for oid, obs in out["observations"].items():
        rec = oid.removesuffix("_FCMC")
        got = Counter(to_intervals(obs["events"], t_out))
        r = ref[ref["recording"] == rec]
        if r.empty and not obs["events"]:
            continue
        want = Counter()
        for x in r.itertuples():
            code = "Ready" if x.p2_fine == "ready" else (x.p2_fine if x.version == "v1" else x.behavior_raw)
            want[(x.subject, code, round(x.start_s, 3), round(x.stop_s, 3))] += 1
        if r.empty:
            problems.append((oid, "no CSV export to compare", sum(got.values())))
        elif got != want:
            problems.append((oid, "mismatch", dict(list((got - want).items())[:3]), dict(list((want - got).items())[:3])))
    # source projects unchanged by construction; also confirm v1 project == v1 CSVs
    if problems:
        for p in problems:
            print(p)
        raise SystemExit("Verification failed; project not written")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    # ASCII-only (\uXXXX escapes): BORIS reads project files with the system code page (cp932 here).
    a.out.write_text(json.dumps(out), encoding="ascii")
    side = a.out.with_name("v1_observations_not_merged.json")
    side.write_text(json.dumps(skipped, ensure_ascii=False, indent=1), encoding="utf-8")
    report = {
        "out": str(a.out), "out_sha256": sha256(a.out),
        "observations": {"p2": len(p2["observations"]), "v1_added": len(v1["observations"]) - len(skipped),
                         "v1_skipped_id_clash": {k: len(v) for k, v in skipped.items()},
                         "total": len(out["observations"])},
        "v1_point_to_zero_length_state": n_point_to_state,
        "v1_subject_corrections_applied": n_corrected,
        "subjects_added": sorted(used_v1_subj - names),
        "ready_added_to_ethogram": "Ready" not in t2,
        "missing_media_under_root": missing_media,
        "verified_against_csv": "all observations with a CSV export match exactly",
    }
    a.out.with_name(a.out.stem + "_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
