"""Apply the 2026-12-13 ethogram clean-up to medaka_behavior.boris in place.

User decisions (2026-12-13):
- every approach and chase event (v1 and p2) becomes follow; approach and chase
  are removed from the ethogram;
- sneak uses one individual as subject: m1tf -> m1, m2tf -> m2;
- any remaining behaviour outside the p2 ethogram (plus Ready) becomes other,
  with the original behaviour written in the comment.
Each changed event keeps its old value in the comment as "[was:<code>]" or
"[was subject:<name>]". The run stops, writing nothing, if a change would make
two state intervals of the same subject and behaviour overlap, because BORIS
pairs state events by toggling and would then mispair them. Every interval
before and after is compared. The project is backed up next to itself first.
Close the project in BORIS before running this.

Usage:
    .venv\\Scripts\\python.exe analyses\\20261209_boris_ethogram_merge\\cleanup_main_project.py ^
        --media-root G:\\medaka-3D-data [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path

TO_FOLLOW = {"approach", "chase"}
SNEAK_SUBJECT = {"m1tf": "m1", "m2tf": "m2"}
P2_CODES = {"quick circle", "incomplete qc", "attack", "attempted att", "follow", "other",
            "parallel circle", "sneak", "spawn", "wrap", "Ready"}


def new_code_subject(code: str, subj: str) -> tuple[str, str, str]:
    """Return (code, subject, comment tag) after the clean-up."""
    tag = ""
    if code in TO_FOLLOW:
        code, tag = "follow", f"[was:{code}]"
    elif code not in P2_CODES:
        code, tag = "other", f"[was:{code}]"
    if code == "sneak" and subj in SNEAK_SUBJECT:
        subj, tag = SNEAK_SUBJECT[subj], (tag + f" [was subject:{subj}]").strip()
    return code, subj, tag


def intervals(events: list, types: dict[str, str]) -> list[tuple]:
    out, open_ = [], {}
    for t, subj, code, *_ in sorted(events, key=lambda e: e[0]):
        if types[code] == "Point event":
            out.append((subj, code, t, t))
        elif (subj, code) in open_:
            out.append((subj, code, open_.pop((subj, code)), t))
        else:
            open_[(subj, code)] = t
    if open_:
        raise ValueError(f"Unclosed state events: {open_}")
    return sorted(out)


def convert(project: dict) -> tuple[dict, Counter, list]:
    types = {b["code"]: b["type"] for b in project["behaviors_conf"].values()}
    changes, problems = Counter(), []
    for oid, o in project["observations"].items():
        before = intervals(o["events"], types)
        expected = []
        for subj, code, t0, t1 in before:
            c2, s2, _ = new_code_subject(code, subj)
            expected.append((s2, c2, t0, t1))
        # Overlaps stop the run. Touching intervals (one ends where the next starts,
        # e.g. approach then follow) are joined into one bout: the stop/start pair
        # at the shared time is dropped.
        by_key: dict = {}
        for s, c, t0, t1 in expected:
            if types.get(c, "State event") == "State event":
                by_key.setdefault((s, c), []).append((t0, t1))
        joins = []
        merged_expected = [x for x in expected if (x[0], x[1]) not in by_key]
        for key, iv in by_key.items():
            iv.sort()
            if any(a0 == a1 for a0, a1 in iv) and len(iv) > 1:
                zl = {a0 for a0, a1 in iv if a0 == a1}
                if any(t in zl for a0, a1 in iv if a0 != a1 for t in (a0, a1)):
                    problems.append((oid, key, "zero-length interval touches another"))
            out = [list(iv[0])]
            for b0, b1 in iv[1:]:
                a0, a1 = out[-1]
                if b0 < a1:
                    problems.append((oid, key, (a0, a1), (b0, b1)))
                if b0 == a1 and a0 != a1 and b0 != b1:
                    out[-1][1] = b1
                    joins.append((key, b0))
                else:
                    out.append([b0, b1])
            merged_expected += [(key[0], key[1], a0, a1) for a0, a1 in out]
        new_events = []
        for t, subj, code, mod, comment, *rest in o["events"]:
            c2, s2, tag = new_code_subject(code, subj)
            if tag:
                changes[(code, subj, c2, s2)] += 1
                comment = f"{comment} {tag}".strip()
            new_events.append([t, s2, c2, mod, comment, *rest])
        for (s, c), t in joins:
            at_t = [e for e in new_events if e[0] == t and e[1] == s and e[2] == c]
            if len(at_t) != 2:
                problems.append((oid, (s, c), t, f"{len(at_t)} events at join"))
                continue
            for e in at_t:
                new_events.remove(e)
            changes[("JOINED touching bouts", s, c, s)] += 1
        expected = merged_expected
        o["events"] = sorted(new_events, key=lambda e: e[0])
        if not problems:
            new_types = dict(types, follow="State event", other="State event")
            if intervals(new_events, new_types) != sorted(expected):
                problems.append((oid, "interval check failed"))
    keep = {k: b for k, b in project["behaviors_conf"].items() if b["code"] in P2_CODES}
    project["behaviors_conf"] = {str(i): b for i, b in enumerate(keep.values())}
    used = {e[2] for o in project["observations"].values() for e in o["events"]}
    if used - P2_CODES:
        problems.append(("codes left outside the ethogram", sorted(used - P2_CODES)))
    return project, changes, problems


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--media-root", type=Path, required=True)
    ap.add_argument("--project", default="medaka_behavior.boris")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    path = a.media_root / a.project
    project = json.loads(path.read_text(encoding="ascii"))
    project, changes, problems = convert(project)
    for (c, s, c2, s2), n in sorted(changes.items()):
        print(f"{n:5d}  {c}/{s} -> {c2}/{s2}")
    print("ethogram:", [b["code"] for b in project["behaviors_conf"].values()])
    if problems:
        for p in problems:
            print("PROBLEM", p)
        raise SystemExit("Nothing written")
    if a.dry_run:
        print("dry run: nothing written")
        return
    backup = path.with_name(f"{path.stem}.before_cleanup_{datetime.now():%Y%m%d_%H%M%S}.boris")
    shutil.copy2(path, backup)
    path.write_text(json.dumps(project), encoding="ascii")
    print(f"backup: {backup}\nwritten: {path}")


if __name__ == "__main__":
    main()
