"""Event review, version 2: the frames that need a human, as a short queue of events decided one by one.

Goal: one complete, correct 3D file per recording - every analysed frame, F / M1 / M2 once each, no
missing position, every frame either checked or explicitly marked unusable - without watching the
recording again frame by frame. The human ID-pass (``id_pass/``) has already been watched; this
version lists only what still needs a decision and lets the reviewer decide each item on a short
clip (``event_gui``). It does not change the correction-pass tools (``id_correct``, ``id_pass_gui
--appearance``, ``export_verified``) and never writes the ID-pass ledger.

``python -m scripts.review.event_queue build <package> [--appearance <package>/appearance/<run>]``

writes ``<package>/event_review/events.csv`` and ``events.json`` (frozen: refuses to overwrite, the
decisions refer to the event ids). Events, all after max(60 s, the reviewer's S):

identity (all three fish)
    ``appearance`` - the appearance model's names disagree with names the ID-pass kept (bright
    magenta in ``id_pass_gui``); proposal ``appearance``.
    ``discarded`` - a range the ID-pass left unusable (X, a danger run holding a name change) or did
    not watch; proposal ``bridge`` up to ``BRIDGE_MAX_S``, else ``discard``. With appearance evidence
    it can also be decided ``appearance``: the tracked positions kept, named per 0.25-s bin by the
    appearance votes (``appearance_naming``).

geometry (one package track; positions only, names stay)
    first, spikes of up to 12 frames are repaired automatically (``postprocess.despike_series``,
    the review post-pass's spike rule, per track; reported as ``auto_spike`` in the export). What is
    left becomes events:
    ``jump`` - the body position (pectoral) moves more than 6 mm in one frame (about 1 m/s);
    ``body_length`` - mouth-pectoral-tail length outside 0.65-1.25 x the track's median for at least
    3 frames (a node sitting on the wrong place);
    ``pose_marked`` - a B range of the ID-pass (wrong pose, right identity);
    proposal ``bridge``. Fast tail steps alone are not events (tail beats are fast).

Decisions (``event_gui``; ``<package>/event_review/decisions.csv``):

* ``appearance`` - take the appearance names over the event (``appearance`` events: swap in at the
  contact where the evidence flips, swap back where it flips back, ``id_correct.appearance_plan``;
  ``discarded`` events: the names of every bin's appearance votes, ``appearance_naming``);
* ``bridge`` - names right; positions over the range replaced by linear interpolation in time
  (identity events: all fish; geometry events: that track);
* ``keep`` - what is shown is right (names and positions);
* ``discard`` - keep it out: the rows stay in the file (positions filled so nothing is missing) but
  carry ``identity_ok`` / ``position_ok`` False (identity events: both, all fish; geometry events:
  ``position_ok`` of that track).

``export_events`` writes the complete file once every event is decided.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.review import id_correct as C
from scripts.review import id_segments as S
from scripts.review.id_names import names_from_events
from scripts.review.ledger import COVERAGE_COLUMNS, EVENT_COLUMNS, analysis_start, read_csv, swap_list, watched_intervals
from scripts.review.postprocess import PostParams, despike_series

FOLDER = "event_review"
MIN_START_S = C.MIN_START_S
BRIDGE_MAX_S = 1.5          # discarded ranges up to this long are proposed for bridging (a name change outside a
                            # danger run makes 1.0 s unusable around it), longer ones for discarding
JUMP_MM = 6.0               # body position step per frame
LENGTH_RANGE = (0.65, 1.25)  # x the track's median body length
LENGTH_MIN_FRAMES = 3
MERGE_S = 0.3               # geometry runs of one track closer than this are one event
PAD_FRAMES = 5              # each geometry event is shown and bridged this much wider
EVENT_COLUMNS_OUT = ["event_id", "kind", "group", "start", "end", "track", "proposal", "options", "detail",
                     "swap_in", "swap_out"]   # appearance events: track pairs swapped at start and at end + 1
DECISIONS = ("appearance", "bridge", "keep", "discard", "from2d")
POSITIONS = ("keep", "bridge", "discard", "from2d", "edit")
VIEW_NAMES = ("top_cam", "side1_cam", "side2_cam")


def parse_decision(decision: str) -> tuple[bool, str]:
    """``(names from appearance, position action)`` of a decision: ``keep`` / ``bridge`` / ``discard`` /
    ``from2d`` (ID-pass names), ``appearance`` (appearance names, tracked positions) or ``appearance+<position>``."""
    parts = str(decision).split("+")
    names_app = parts[0] == "appearance"
    pos = parts[1] if names_app and len(parts) > 1 else ("keep" if names_app else parts[0])
    if pos not in POSITIONS:
        raise ValueError(f"unknown decision {decision!r}")
    return names_app, pos


MANUAL_FILE = "manual_points.csv"
MANUAL_COLUMNS = ["event_id", "frame", "track", "node", "view", "u", "v", "x", "y", "z", "reproj_px", "reviewer",
                  "saved_at", "origin"]
# one row per point (u, v: source-video pixels); x, y, z: the node triangulated from all its points in that
# frame (the same on each of its rows); reproj_px: that point's reprojection error; origin: "click" (placed or
# moved by the reviewer) or "detection" (the 2D detection, left as it was)


def read_manual(folder: Path) -> pd.DataFrame:
    path = folder / MANUAL_FILE
    if not path.is_file():
        return pd.DataFrame(columns=MANUAL_COLUMNS)
    d = pd.read_csv(path, dtype={"event_id": str, "node": str, "view": str, "origin": str})
    if "origin" not in d:
        d["origin"] = "click"
    return d.fillna({"origin": "click"})


def manual_nodes(manual: pd.DataFrame, node_names: list[str]) -> dict[tuple[int, int], np.ndarray]:
    """``{(frame, track): (N, 3)}`` hand-placed nodes (NaN where a node was not placed)."""
    out: dict[tuple[int, int], np.ndarray] = {}
    for (f, k), g in manual.groupby(["frame", "track"]):
        arr = np.full((len(node_names), 3), np.nan)
        for node, h in g.groupby("node"):
            arr[node_names.index(node)] = h[["x", "y", "z"]].iloc[0].to_numpy(float)
        out[(int(f), int(k))] = arr
    return out


def parse_anchors(field) -> list[int]:
    if isinstance(field, str) and field.strip():
        return sorted(int(float(x)) for x in field.split(";"))
    return []


def compose_decision(names_app: bool, pos: str) -> str:
    if not names_app:
        return pos
    return "appearance" if pos == "keep" else f"appearance+{pos}"
IDENTITY_KINDS = ("appearance", "discarded")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def load_package(package: Path) -> dict:
    manifest = json.loads((package / "review_manifest.json").read_text(encoding="utf-8"))
    with np.load(package / "review_data.npz") as z:
        d = {"frames": z["frames"].astype(int), "fish_ids": [str(f) for f in z["fish_ids"]],
             "node_names": [str(s) for s in z["node_names"]], "xyz": z["xyz"].astype(float),
             "nodes": z["nodes3d_filled"].astype(float), "source": z["node_source"].astype(np.int8),
             "interp": z["is_interpolated"].astype(bool),
             "present": z["view_present"] if "view_present" in z.files else np.isfinite(z["kp2d"]).all(-1).any(-1)}
    d["fps"] = float(manifest["fps"])
    return d


def id_pass_state(package: Path, pkg: dict, min_start_s: float = MIN_START_S) -> dict:
    """Status, names and start of the human ID-pass, exactly as ``id_pass_gui`` computes them."""
    ledger = package / "id_pass"
    events = read_csv(ledger / "human_events.csv", EVENT_COLUMNS)
    coverage = read_csv(ledger / "coverage.csv", COVERAGE_COLUMNS)
    summary = ledger / "id_pass_summary.json"
    saved = json.loads(summary.read_text(encoding="utf-8")).get("params", {}) if summary.is_file() else {}
    params = S.SegmentParams(**{k: v for k, v in saved.items() if k in S.SegmentParams.__dataclass_fields__})
    first, n, fps = int(pkg["frames"][0]), len(pkg["frames"]), pkg["fps"]
    reviewer = analysis_start(events)
    if reviewer is None:
        raise SystemExit("the ID-pass has no analysis start (S)")
    start = max(int(reviewer), first + int(round(min_start_s * fps)))
    dmap = S.danger_map(pkg["xyz"], pkg["present"], pkg["interp"], fps, params)
    status = S.frame_status(first, n, start, dmap["danger"], dmap["runs"], watched_intervals(coverage),
                            [f for f, _a, _b in swap_list(events, pkg["fish_ids"])], S.manual_ranges(events), fps)
    return {"events": events, "status": status, "start": start, "reviewer_start": int(reviewer),
            "names": names_from_events(events, pkg["fish_ids"], pkg["frames"]), "params": params,
            "ledger_sha256": {f: sha256(ledger / f) for f in ("human_events.csv", "coverage.csv")}}


def despike_tracks(nodes: np.ndarray, pect: int, p: PostParams = PostParams()) -> tuple[np.ndarray, np.ndarray]:
    """Spikes of up to ``p.max_run`` frames repaired per track: the pectoral, then every node's offset
    from it (the post-pass spike rule, without its jump spreading). Returns nodes and a repaired mask
    ``(n, K, N)``; NaN stays NaN."""
    out = nodes.copy()
    fixed = np.zeros(nodes.shape[:3], bool)
    for k in range(nodes.shape[1]):
        x = nodes[:, k, pect]
        ok = np.isfinite(x).all(axis=1)
        xf = np.where(ok[:, None], x, 0.0)
        if ok.any():                                  # bridge NaN for the rule only, restored below
            idx = np.flatnonzero(ok)
            xf = np.stack([np.interp(np.arange(len(x)), idx, x[idx, c]) for c in range(3)], axis=1)
        xc, rep, _rows = despike_series(xf, p)
        out[:, k, pect] = np.where(ok[:, None], xc, np.nan)
        fixed[:, k, pect] = rep & ok
        for n in range(nodes.shape[2]):
            if n == pect:
                continue
            off = nodes[:, k, n] - x
            okn = np.isfinite(off).all(axis=1) & ok
            if not okn.any():
                continue
            idx = np.flatnonzero(okn)
            of = np.stack([np.interp(np.arange(len(off)), idx, off[idx, c]) for c in range(3)], axis=1)
            oc, rep, _rows = despike_series(of, p)
            out[:, k, n] = np.where(okn[:, None], xc + oc, np.nan)
            fixed[:, k, n] = rep & okn
    return out, fixed


def event_tracks(event) -> list[int]:
    """Package tracks an event covers: all three for identity events, else its track."""
    if event.group == "identity":
        return [0, 1, 2]
    return [int(float(x)) for x in str(event.track).split(";")]


SNAP_BINS = 8                # an appearance switch is searched for up to 2 s before its bin edge
SPLITS_FILE = "splits.csv"
SPLIT_COLUMNS = ["event_id", "frame", "reviewer", "saved_at"]


def read_splits(folder: Path) -> pd.DataFrame:
    path = folder / SPLITS_FILE
    if not path.is_file():
        return pd.DataFrame(columns=SPLIT_COLUMNS)
    return pd.read_csv(path, dtype={"event_id": str})


def has_kind(event, kind: str) -> bool:
    """``kind`` is one of the event's kinds (merged events and ``body_length+jump`` join kinds with +)."""
    return kind in str(event.kind).split("+")


def merge_same_stretch(events: pd.DataFrame) -> pd.DataFrame:
    """Events whose frames overlap become one event, shown and decided together whatever fish they concern
    (reviewer decision 2026-12-01: one stretch of video, one event). Appearance events stay alone: they
    concern names over long stretches and swap them at their own frames. A merged event: id = the members'
    ids joined by '+', kinds joined, every member's fish, the union of frames, ``members`` its events, and
    ``names_start`` / ``names_end`` the frames of its identity members (where names may change)."""
    events = events.copy()
    events["members"] = events.event_id
    events["names_start"] = np.where(events.group == "identity", events.start, np.nan)
    events["names_end"] = np.where(events.group == "identity", events.end, np.nan)
    cand = events[~events.kind.map(lambda k: "appearance" in str(k).split("+"))]
    cand = cand.sort_values(["start", "end"], kind="stable")
    groups, cur, end = [], [], None
    for idx, r in cand.iterrows():
        if cur and int(r.start) <= end:
            cur.append(idx)
            end = max(end, int(r.end))
        else:
            if len(cur) > 1:
                groups.append(cur)
            cur, end = [idx], int(r.end)
    if len(cur) > 1:
        groups.append(cur)
    if not groups:
        return events
    merged, gone = {}, set()
    for g in groups:
        rows = events.loc[sorted(g)]
        ident = rows[rows.group == "identity"]
        kinds, opts = [], []
        for k in rows.kind:
            kinds += [x for x in str(k).split("+") if x not in kinds]
        for o in rows.options:
            opts += [x for x in str(o).split("|") if x not in opts]
        tracks = sorted({t for r in rows.itertuples() for t in event_tracks(r)})
        m = rows.iloc[0].copy()
        m["event_id"] = "+".join(rows.event_id)
        m["kind"] = "+".join(kinds)
        m["group"] = "identity" if len(ident) else "geometry"
        m["start"], m["end"] = int(rows.start.min()), int(rows.end.max())
        m["track"] = "-1" if len(ident) else ";".join(map(str, tracks))
        m["proposal"] = ident.iloc[0].proposal if len(ident) else rows.iloc[0].proposal
        m["options"] = "|".join(opts)
        m["detail"] = " | ".join(f"{r.event_id} {r.kind}: {r.detail}" for r in rows.itertuples())
        m["swap_in"] = m["swap_out"] = ""
        m["root_start"], m["root_end"] = m["start"], m["end"]
        m["members"] = ";".join(rows.event_id)
        m["names_start"] = float(ident.start.min()) if len(ident) else np.nan
        m["names_end"] = float(ident.end.max()) if len(ident) else np.nan
        merged[min(g)] = m
        gone |= set(g)
    out = [merged[i] if i in merged else events.loc[i] for i in events.index if i in merged or i not in gone]
    return pd.DataFrame(out).reset_index(drop=True)


def _apply_splits(events: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    for s in splits.itertuples():
        hit = np.flatnonzero(events.event_id.to_numpy() == s.event_id)
        if not len(hit):
            continue
        i, f = int(hit[0]), int(s.frame)
        e = events.iloc[i]
        if not int(e.start) < f <= int(e.end):
            continue
        a, b = e.copy(), e.copy()
        a["event_id"], a["end"] = f"{s.event_id}.1", f - 1
        b["event_id"], b["start"] = f"{s.event_id}.2", f
        events = pd.concat([events.iloc[:i], pd.DataFrame([a, b]), events.iloc[i + 1:]], ignore_index=True)
    return events


def load_events(folder: Path, merge: bool = True) -> pd.DataFrame:
    """The frozen ``events.csv`` with the reviewer's splits applied, in file order: a split of event ``X``
    at frame ``f`` replaces it by ``X.1`` (start..f-1) and ``X.2`` (f..end), each decided on its own.
    ``merge``: events of one stretch merged (``merge_same_stretch``); a split may name a merged event."""
    events = pd.read_csv(folder / "events.csv", dtype={"event_id": str, "track": str, "swap_in": str,
                                                       "swap_out": str})
    events["root_start"], events["root_end"] = events.start, events.end     # the unsplit event's range
    splits = read_splits(folder)
    events = _apply_splits(events, splits)
    if merge:
        events = _apply_splits(merge_same_stretch(events), splits)
    return events


def merged_decision(event, raw: pd.DataFrame, decisions: dict) -> dict | None:
    """The decision a merged event inherits from its members' own decisions (made before the merge), or
    None if no member was decided. ``complete``: every member was decided. Hand-placed points stay filed
    under the members' ids (``manual_for``)."""
    members = [m for m in str(getattr(event, "members", event.event_id)).split(";") if m]
    if len(members) < 2:
        return None
    got = [(m, decisions[m]) for m in members if m in decisions]
    if not got:
        return None
    by_id = raw.set_index("event_id")
    plan, names_app, discard = empty_plan(), False, set()
    for m, d in got:
        app, pos = parse_decision(d["decision"])
        names_app |= app
        ev = by_id.loc[m] if m in by_id.index else event
        ev = ev if hasattr(ev, "group") else event
        tracks = decision_tracks(pd.Series({**ev.to_dict(), "event_id": m}) if hasattr(ev, "to_dict") else ev,
                                 d.get("tracks", ""))
        if pos == "discard":
            discard |= set(tracks)
        elif pos in ("bridge", "from2d"):
            for k in tracks:
                fp = fish_plan(plan, k)
                drop_frames(fp, int(d["start"]), int(d["end"]), "interp" if pos == "bridge" else "from2d")
                for f in parse_anchors(d.get("anchors", "")):
                    keep_frames(fp, f, f)
                if pos == "from2d":
                    fp["views"] = parse_views(d.get("views", ""))
        elif pos == "edit":
            sub = parse_plan(d.get("plan", ""))
            plan["top_anchor"], plan["partner"] = sub["top_anchor"], sub["partner"]
            for k, fp in sub["fish"].items():
                tgt = fish_plan(plan, int(k))
                tgt["drop"] = normalize_drop(tgt["drop"] + fp["drop"])
                tgt["views"] = fp["views"]
            if sub.get("guide"):
                plan["guide"] = sub["guide"]
    has_plan = any(fp["drop"] for fp in plan["fish"].values()) or bool(plan.get("guide"))
    pos = "discard" if discard else ("edit" if has_plan else "keep")
    last = max(got, key=lambda md: str(md[1].get("saved_at", "")))[1]
    return {"decision": compose_decision(names_app, pos), "start": int(event.start), "end": int(event.end),
            "reviewer": last.get("reviewer", ""), "saved_at": last.get("saved_at", ""), "seconds_on_item": 0,
            "note": "from " + ", ".join(m for m, _ in got), "tracks": ";".join(map(str, sorted(discard))),
            "anchors": "", "views": "", "top_anchor": "", "plan": format_plan(plan) if pos == "edit" else "",
            "complete": len(got) == len(members), "members": members}


def manual_for(manual: pd.DataFrame, event) -> pd.DataFrame:
    """Hand-placed points of an event, a merged one's members' included (filed under its id)."""
    ids = {event.event_id, *str(getattr(event, "members", event.event_id)).split(";")}
    rows = manual[manual.event_id.isin(ids)].copy()
    rows["event_id"] = event.event_id
    return rows


def decision_tracks(event, tracks_field) -> list[int]:
    """Tracks a decision's bridge / discard applies to: the reviewer's choice, else the event's tracks."""
    if isinstance(tracks_field, str) and tracks_field.strip():
        return [int(float(x)) for x in tracks_field.split(";")]
    return event_tracks(event)


def event_options(event, has_appearance: bool) -> list[str]:
    """Decisions allowed for an event; discarded ranges may take the appearance names when evidence exists;
    wherever a bridge is allowed, so is ``from2d`` (positions rebuilt from the 2D detections)."""
    opts = str(event.options).split("|")
    if has_appearance and has_kind(event, "discarded") and "appearance" not in opts:
        opts = ["appearance", *opts]
    if "bridge" in opts and "from2d" not in opts:
        opts = [*opts, "from2d"]
    if "edit" not in opts:                                         # a per-fish plan is always allowed
        opts = [*opts, "edit"]
    return opts


def parse_views(field) -> list[int]:
    """Views a ``from2d`` decision uses (``"top_cam;side2_cam"``); empty: all three."""
    if isinstance(field, str) and field.strip():
        return sorted(VIEW_NAMES.index(v) for v in field.split(";") if v in VIEW_NAMES)
    return [0, 1, 2]


def format_views(views) -> str:
    return "" if sorted(views) == [0, 1, 2] else ";".join(VIEW_NAMES[v] for v in sorted(views))


# ---- per-fish plans (decision "edit"): what event_gui shows and export_events writes ------------------
PLAN_SOURCES = ("tracked", "interp", "from_2d", "manual", "partner", "guide")
CLAIM_PX = 10.0      # source pixels (about a third of a mouth-pectoral distance): a detection this close to
                     # another fish's corrected node in the same view and frame belongs to that fish


def empty_plan() -> dict:
    return {"fish": {}, "top_anchor": True, "partner": True}


def fish_plan(plan: dict, k: int) -> dict:
    """The plan of package track ``k`` (created empty): ``drop`` ``[[first, last, "sleap" | "interp" | "from2d"]]``,
    frames left out (wrong) and filled, and the cameras used to rebuild from 2D."""
    return plan["fish"].setdefault(str(int(k)), {"drop": [], "views": [0, 1, 2]})


def normalize_drop(runs) -> list:
    """Dropped runs sorted, one method per frame (a later run wins), neighbours with one method merged."""
    frames: dict[int, str] = {}
    for a, b, m in runs:
        for f in range(int(a), int(b) + 1):
            frames[f] = str(m)
    out: list = []
    for f in sorted(frames):
        if out and out[-1][1] == f - 1 and out[-1][2] == frames[f]:
            out[-1][1] = f
        else:
            out.append([f, f, frames[f]])
    return out


def drop_frames(fp: dict, a: int, b: int, method: str | None = None):
    """Leave frames ``a..b`` out (filled by ``method``; None: the method of a run it touches, else from every
    SLEAP detection - interpolation only fills what SLEAP cannot)."""
    a, b = sorted((int(a), int(b)))
    if method is None:
        near = [m for x, y, m in fp["drop"] if x <= b + 1 and y >= a - 1]
        method = near[0] if near else "sleap"
    fp["drop"] = normalize_drop(fp["drop"] + [[a, b, method]])


def keep_frames(fp: dict, a: int, b: int):
    """Frames ``a..b`` are used as tracked again."""
    a, b = sorted((int(a), int(b)))
    runs = []
    for x, y, m in fp["drop"]:
        if x < a:
            runs.append([x, min(y, a - 1), m])
        if y > b:
            runs.append([max(x, b + 1), y, m])
    fp["drop"] = normalize_drop(runs)


def drop_run_at(fp: dict | None, f: int) -> list | None:
    for run in (fp or {}).get("drop", []):
        if run[0] <= f <= run[1]:
            return run
    return None


def parse_plan(field) -> dict:
    """A plan from its JSON. Plans saved earlier on 2026-12-01 held ``intervals`` (two right frames, the
    frames between replaced) and ``anchors``: read as the dropped frames they mean."""
    plan = empty_plan()
    if isinstance(field, str) and field.strip():
        got = json.loads(field)
        plan.update({k: v for k, v in got.items() if k != "fish"})
        for k, fp in got.get("fish", {}).items():
            new = fish_plan(plan, int(k))
            new["views"] = [int(v) for v in fp.get("views", [0, 1, 2])]
            runs = [[int(a), int(b), str(m)] for a, b, m in fp.get("drop", [])]
            anchors = {int(f) for f in fp.get("anchors", [])}
            for s_, e_, m_ in fp.get("intervals", []):
                run = [f for f in range(int(s_) + 1, int(e_)) if f not in anchors]
                runs += [[f, f, str(m_)] for f in run]
            new["drop"] = normalize_drop(runs)
    if "guide" in plan:
        plan["guide"] = normalize_guide(plan["guide"])
        if plan["guide"] is None:
            plan.pop("guide")
    return plan


def format_plan(plan: dict) -> str:
    fish = {k: {"drop": normalize_drop(fp.get("drop", [])), "views": sorted(int(v) for v in fp.get("views", [0, 1, 2]))}
            for k, fp in sorted(plan.get("fish", {}).items())
            if fp.get("drop") or sorted(fp.get("views", [0, 1, 2])) != [0, 1, 2]}
    out = {"fish": fish, "top_anchor": bool(plan.get("top_anchor", True)), "partner": bool(plan.get("partner", True))}
    guide = normalize_guide(plan.get("guide"))
    if guide is not None:
        out["guide"] = guide
    return json.dumps(out, separators=(",", ":"))


def plan_frames(plan: dict, manual: dict) -> tuple[int, int] | None:
    """First and last frame a plan (with its hand-placed frames ``{(frame, track): nodes}``) touches: the
    dropped frames and the kept frame on each side of them (a guide: its range and the frame on each side)."""
    fr = [x for fp in plan.get("fish", {}).values() for a, b, _m in fp.get("drop", []) for x in (int(a) - 1, int(b) + 1)]
    fr += [int(f) for f, _k in manual]
    guide = normalize_guide(plan.get("guide"))
    if guide is not None:
        fr += [guide["a"] - 1, guide["b"] + 1]
    return (min(fr), max(fr)) if fr else None


# ---- guide (decision "edit", plan["guide"]): a chaotic stretch fixed per NAME from a few clicks ---------------
# Where the fish are too entangled for node-by-node repair, identity and the rough 3D course are what matter.
# Over frames a..b each guided name (index into LABELS: F, M1, M2) is moved as one rigid body: its pectoral
# follows the reviewer's clicks in the top camera (``guide_key_frames``: about every GUIDE_STEP_S, at most
# GUIDE_MAX_KEYS per name), linearly in time from the tracked pose on frame a - 1 through the clicks to the
# tracked pose on frame b + 1 (the fish named so there). A click lies on the top camera's ray; its depth (along
# the top camera's axis) is, in this order: from the reviewer's click in a side camera; from the SLEAP
# detections when both side cameras show a body (pectoral) on that ray at one depth (``side_depth``); else
# interpolated in time between the ends and the other keys. A drag from the body toward the head gives the
# heading at that key; between headings the angle is interpolated. The body shape (each node's offset from the
# pectoral relative to the heading) goes from the entry pose to the exit pose (an end whose node lies more than
# GUIDE_SHAPE_TOL off the fish's usual length is not used for it). No SLEAP body part is used inside the range
# (only the depth of a key), so parts of different fish cannot be mixed; positions are written to whichever
# track carries the name on each frame (names may change inside the range).
GUIDE_STEP_S = 0.5           # suggested keys this far apart ...
GUIDE_MAX_KEYS = 5           # ... but at most this many per name (long stretches: further apart)
GUIDE_SHAPE_TOL = 0.25
DEPTH_GATE_PX = 25.0         # side detection's pectoral this close to the key's top ray (about 5 mm on P_1_2)
DEPTH_AGREE_MM = 6.0         # both side cameras must give the same depth within this


def normalize_guide(g) -> dict | None:
    """``{"a", "b", "labels", "keys": {label: {frame: {"top": [u, v], "head": [u, v] | None,
    "side": [view, u, v] | None}}}}`` with int labels / frames as strings, sorted; None if empty."""
    if not g:
        return None
    keys = {}
    for lab, frames in (g.get("keys") or {}).items():
        out = {}
        for f, key in (frames or {}).items():
            top = key.get("top") if isinstance(key, dict) else None
            if top is None:
                continue
            head, side = key.get("head"), key.get("side")
            out[str(int(f))] = {"top": [float(top[0]), float(top[1])],
                                "head": None if head is None else [float(head[0]), float(head[1])],
                                "side": None if side is None else [int(side[0]), float(side[1]), float(side[2])]}
        if out:
            keys[str(int(lab))] = dict(sorted(out.items(), key=lambda kv: int(kv[0])))
    return {"a": int(g["a"]), "b": int(g["b"]), "labels": sorted({int(x) for x in g.get("labels", [])}),
            "keys": dict(sorted(keys.items()))}


def guide_step(a: int, b: int, fps: float) -> float:
    """Frames between suggested keys of a guide over ``a..b``."""
    return max(1.0, GUIDE_STEP_S * fps, (b - a + 2) / (GUIDE_MAX_KEYS + 1))


def guide_key_frames(a: int, b: int, fps: float) -> list[int]:
    """Suggested key frames inside ``a..b``: evenly spaced, about GUIDE_STEP_S apart, at most GUIDE_MAX_KEYS."""
    n = max(1, int(np.ceil((b - a + 2) / guide_step(a, b, fps))) - 1)
    return sorted({int(np.clip(round(a - 1 + (b - a + 2) * i / (n + 1)), a, b)) for i in range(1, n + 1)})


def guide_tolerance(a: int, b: int, fps: float) -> int:
    """A key this many frames from a suggested key frame counts for it (the reviewer may step to a clearer frame)."""
    return max(2, int(0.25 * guide_step(a, b, fps)))


def guide_key_near(guide: dict, lab: int, f: int, tol: int) -> int | None:
    """The frame of the name's key nearest ``f`` within ``tol``, else None."""
    frames = [int(x) for x in guide["keys"].get(str(int(lab)), {})]
    near = [x for x in frames if abs(x - f) <= tol]
    return min(near, key=lambda x: abs(x - f)) if near else None


def camera_center_axis(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centre and unit viewing direction of a 3x4 camera."""
    M = P[:, :3]
    C = -np.linalg.solve(M, P[:, 3])
    w = np.sign(np.linalg.det(M)) * M[2]
    return C, w / np.linalg.norm(w)


def ray_at_depth(P: np.ndarray, uv, depth: float) -> np.ndarray:
    """The 3D point that camera ``P`` sees at ``uv`` lying ``depth`` along its viewing axis from its centre."""
    C, w = camera_center_axis(P)
    d = np.linalg.solve(P[:, :3], np.array([float(uv[0]), float(uv[1]), 1.0]))
    return C + d * (float(depth) / float(np.dot(d, w)))


def _horizontal_basis(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.array([1.0, 0.0, 0.0]) if abs(w[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = a - w * float(a @ w)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(w, e1)


def _interp_series(t_known, v_known, at: np.ndarray) -> np.ndarray:
    """Linear in time through ``(t, value)`` pairs (one value per time; ends held); ``v_known`` ``(k, ...)``."""
    order = np.argsort(t_known, kind="stable")
    t = np.asarray(t_known, float)[order]
    v = np.asarray(v_known, float)[order]
    flat = v.reshape(len(v), -1)
    out = np.stack([np.interp(at, t, flat[:, c]) for c in range(flat.shape[1])], axis=-1)
    return out.reshape((len(at),) + v.shape[1:])


def side_depth(det_f: np.ndarray, cams: list, uv, pect: int = 1) -> float | None:
    """Depth (along the top camera's axis) of the point the top camera sees at ``uv``, from one frame's SLEAP
    detections ``det_f`` ``(V, D, N, 2)``: a detection's pectoral within DEPTH_GATE_PX of that ray in side1 and
    one in side2 that put it at the same depth (within DEPTH_AGREE_MM). None if no such pair, or if pairs at
    different depths exist (two fish on the ray)."""
    from scripts.review import dlt
    C, w = camera_center_axis(cams[0])
    cands = {}
    for v in (1, 2):
        got = []
        if v < det_f.shape[0]:
            for q in det_f[v, :, pect]:
                if not np.isfinite(q).all():
                    continue
                X = dlt.triangulate_on_ray(cams[0], uv, [cams[v]], [q])
                if X is not None and np.linalg.norm(dlt.project(cams[v], X)[0] - q) < DEPTH_GATE_PX:
                    got.append(float((X - C) @ w))
        cands[v] = got
    pairs = sorted((abs(x - y), (x + y) / 2) for x in cands[1] for y in cands[2] if abs(x - y) < DEPTH_AGREE_MM)
    if not pairs or any(abs(q[1] - pairs[0][1]) > DEPTH_AGREE_MM for q in pairs[1:]):
        return None
    return pairs[0][1]


def guide_key_depths(guide: dict, lab: int, ends: list, cams: list, det: np.ndarray | None, first: int,
                     pect: int = 1) -> dict:
    """``{frame: (depth, source)}`` of a name's ends and keys; source ``end``, ``side click``, ``auto`` (both
    side cameras' detections) or ``interp`` (between the others)."""
    from scripts.review import dlt
    C, w = camera_center_axis(cams[0])
    out = {int(f): (float((np.asarray(x, float)[pect] - C) @ w), "end") for f, x in ends
           if np.isfinite(np.asarray(x, float)[pect]).all()}
    keys = {int(f): k for f, k in guide["keys"].get(str(int(lab)), {}).items()}
    for f, key in keys.items():
        if key.get("side"):
            v_, u_, vv_ = key["side"]
            X = dlt.triangulate_on_ray(cams[0], key["top"], [cams[int(v_)]], [(u_, vv_)])
            if X is not None:
                out[f] = (float((X - C) @ w), "side click")
                continue
        if det is not None and 0 <= f - first < len(det):
            s_ = side_depth(det[f - first], cams, key["top"], pect)
            if s_ is not None:
                out[f] = (s_, "auto")
    known = sorted(out)
    for f in keys:
        if f not in out:
            out[f] = (float(np.interp(f, known, [out[x][0] for x in known])) if known else np.nan, "interp")
    return out


def guide_track(names: np.ndarray, first: int, f: int, lab: int) -> int | None:
    """The package track named ``lab`` on frame ``f`` (absolute), else None."""
    t = f - first
    if not 0 <= t < len(names):
        return None
    hit = np.flatnonzero(np.asarray(names[t]) == lab)
    return int(hit[0]) if len(hit) else None


def guide_positions(guide: dict, lab: int, ends: list, cams: list, usual: np.ndarray, frames: np.ndarray,
                    pect: int = 1, head: int = 0, det: np.ndarray | None = None, first: int = 0) -> np.ndarray | None:
    """``(len(frames), N, 3)`` nodes of the name ``lab`` over ``frames`` from its keys and its tracked ``ends``
    ``[(frame, (N, 3) nodes)]`` (entry and exit); ``usual`` ``(N,)`` node-to-pectoral lengths; ``det`` every
    SLEAP detection (``load_detections``, frame index ``f - first``) for the keys' depth. None if the name has
    neither keys nor ends."""
    keys = {int(f): k for f, k in guide["keys"].get(str(int(lab)), {}).items()}
    ends = [(int(f), np.asarray(x, float)) for f, x in ends if np.isfinite(np.asarray(x, float)[pect]).all()]
    if not keys and not ends:
        return None
    N = len(usual)
    _c, w = camera_center_axis(cams[0])
    e1, e2 = _horizontal_basis(w)

    def angle(v):
        return float(np.arctan2(v @ e2, v @ e1))

    def shape_ok(x, j):
        if not np.isfinite(x[j]).all() or not np.isfinite(usual[j]) or usual[j] <= 0:
            return False
        return abs(np.linalg.norm(x[j] - x[pect]) / usual[j] - 1.0) <= GUIDE_SHAPE_TOL
    depth = guide_key_depths(guide, lab, ends, cams, det, first, pect)
    centre = {f: x[pect] for f, x in ends}
    heading = {f: angle(x[head] - x[pect]) for f, x in ends if shape_ok(x, head)}
    for f, key in keys.items():
        s_ = depth[f][0]
        if not np.isfinite(s_):
            continue
        X = ray_at_depth(cams[0], key["top"], s_)
        centre[f] = X
        if key.get("head") is not None:
            H = ray_at_depth(cams[0], key["head"], s_)
            if np.linalg.norm(H - X) > 1e-6:
                heading[f] = angle(H - X)
    if not centre:
        return None
    ct = sorted(centre)
    pos = _interp_series(ct, np.stack([centre[f] for f in ct]), frames.astype(float))
    if heading:
        ht = sorted(heading)
        th = np.interp(frames, ht, np.unwrap([heading[f] for f in ht]))
    else:
        th = np.zeros(len(frames))
    out = np.full((len(frames), N, 3), np.nan)
    out[:, pect] = pos
    for j in range(N):
        if j == pect:
            continue
        samples = []
        for f, x in ends:
            if not (shape_ok(x, j) and shape_ok(x, head)):
                continue
            off = x[j] - x[pect]
            vz = float(off @ w)
            h = off - vz * w
            samples.append((f, angle(h) - angle(x[head] - x[pect]), float(np.linalg.norm(h)), vz))
        if not samples:
            samples = [(int(frames[0]), 0.0 if j == head else np.pi, float(usual[j]), 0.0)]
        st = [x[0] for x in samples]
        phi = np.interp(frames, st, np.unwrap([x[1] for x in samples]))
        hl = np.interp(frames, st, [x[2] for x in samples])
        vz = np.interp(frames, st, [x[3] for x in samples])
        ang = th + phi
        out[:, j] = pos + hl[:, None] * (np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2) + vz[:, None] * w
    return out


def guide_swap_hint(near: dict, ends: dict, min_gain_mm: float = 20.0) -> tuple | None:
    """Names whose key next to an end fits another name's end clearly better: ``near`` / ``ends`` ``{label:
    (3,) pectoral}``. Returns the better assignment ``((label, end label), ...)`` (only the names that change)
    if it is at least ``min_gain_mm`` shorter in total and under half the given one, else None."""
    from itertools import permutations
    labs = sorted(set(near) & set(ends))
    if len(labs) < 2:
        return None

    def cost(perm):
        return sum(float(np.linalg.norm(np.asarray(near[x]) - np.asarray(ends[y]))) for x, y in zip(labs, perm))
    given = cost(labs)
    best = min(permutations(labs), key=cost)
    if list(best) != labs and given - cost(best) >= min_gain_mm and cost(best) < 0.5 * given:
        return tuple((x, y) for x, y in zip(labs, best) if x != y)
    return None


def apply_guide(seg: np.ndarray, src: np.ndarray, nodes: np.ndarray, names: np.ndarray, guide, cams: list,
                first: int, lo: int, usual: np.ndarray, pect: int = 1, head: int = 0,
                det: np.ndarray | None = None) -> np.ndarray:
    """A plan's guide applied in place to ``seg`` (frames ``lo..``; ``src`` set to the ``guide`` source).
    ``names`` ``(n, K)``: the name (index into LABELS) of each track on each frame, as exported; ``usual``
    ``(K, N)``. Returns the guided mask ``(m, K)``."""
    g = normalize_guide(guide)
    m, K = seg.shape[:2]
    mask = np.zeros((m, K), bool)
    if g is None or not g["labels"]:
        return mask
    a, b = max(g["a"], lo), min(g["b"], lo + m - 1)
    if a > b:
        return mask
    frames = np.arange(a, b + 1)
    with np.errstate(all="ignore"):
        usual_n = np.nanmedian(usual, axis=0)
    for lab in g["labels"]:
        ends = []
        for f in (g["a"] - 1, g["b"] + 1):
            k = guide_track(names, first, f, lab)
            if k is None:
                continue
            i = f - lo
            ends.append((f, seg[i, k] if 0 <= i < m else nodes[f - first, k]))
        out = guide_positions(g, lab, ends, cams, usual_n, frames, pect, head, det, first)
        if out is None:
            continue
        for i, f in enumerate(frames):
            k = guide_track(names, first, int(f), lab)
            if k is None:
                continue
            seg[f - lo, k] = out[i]
            src[f - lo, k] = PLAN_SOURCES.index("guide")
            mask[f - lo, k] = True
    return mask


def _fill_linear(values: np.ndarray, keys: list[int], at: np.ndarray) -> np.ndarray:
    """``values`` ``(len(keys), N, 3)`` at index ``keys``, linearly interpolated at ``at`` per node and
    coordinate (a node missing at a key is interpolated from its other keys; NaN if it has none)."""
    out = np.full((len(at),) + values.shape[1:], np.nan)
    keys = np.asarray(keys, float)
    for j in range(values.shape[1]):
        ok = np.isfinite(values[:, j]).all(axis=1)
        if ok.any():
            for c in range(3):
                out[:, j, c] = np.interp(at, keys[ok], values[ok, j, c])
    return out


def manual_clicks(manual: pd.DataFrame) -> dict:
    """``{(frame, track): {view index: {node name: (u, v)}}}`` of the points the reviewer placed or moved
    (``origin`` click; the detections left as they were are not evidence of their own)."""
    out: dict = {}
    if manual is None or not len(manual):
        return out
    rows = manual[manual.get("origin", pd.Series("click", index=manual.index)).fillna("click") == "click"]
    for (f, k, view), g in rows.groupby(["frame", "track", "view"]):
        if view not in VIEW_NAMES:
            continue
        pts = out.setdefault((int(f), int(k)), {}).setdefault(VIEW_NAMES.index(view), {})
        for r in g.itertuples():
            pts[str(r.node)] = (float(r.u), float(r.v))
    return out


def apply_plan(nodes: np.ndarray, kp: np.ndarray, cams: list, plan: dict, manual: dict, first: int, lo: int,
               hi: int, clicks: dict | None = None, det: np.ndarray | None = None,
               slots: np.ndarray | None = None, pect: int = 1, names: np.ndarray | None = None,
               head: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Positions of every fish on frames ``lo..hi`` (absolute) after a plan.

    ``nodes`` ``(n, K, N, 3)`` tracked (despiked) nodes, ``kp`` ``(n, K, V, N, 2)`` 2D detections,
    ``manual`` ``{(frame, track): (N, 3)}`` hand-placed nodes. Per fish, the dropped frames are filled; the
    kept frame on each side of a block of dropped frames and the hand-placed frames inside it are key
    frames. ``interp``: interpolated between the key frames, node by node. ``sleap``: rebuilt from every
    SLEAP detection (``det`` / ``slots`` of ``load_detections``): per view the one nearest where the key
    frames put the fish (``rematch_2d``), triangulated; ``from2d``: rebuilt from the detection the 3D step
    gave the fish (``kp``). Both triangulate in the fish's cameras with the top anchor (on the top camera's
    ray, depth from the sides, else from the interpolation; a mouth or tail whose distance to the pectoral is
    off the fish's usual one by more than ``LENGTH_TOL`` is moved along its top ray to that distance,
    ``keep_length``); only what cannot be rebuilt is interpolated. Frames not dropped stay as tracked; a
    hand-placed frame replaces its frame wherever it is.

    ``partner``: where a fish was corrected, a detection of another fish lying within ``CLAIM_PX`` of one of
    its corrected nodes (projected into the same camera, same frame) or of a point the reviewer placed for it
    there (``clicks`` ``{(frame, track): {view: {node name: (u, v)}}}``) is taken to belong to the corrected
    fish: the other fish's node is rebuilt without it from its other cameras, else interpolated in time.
    Fish corrected themselves on that frame are left alone.

    ``guide`` (``plan["guide"]``, needs ``names`` ``(n, K)``, the name of each track on each frame): applied
    last, over everything else, per name (``apply_guide``); it does not trigger the partner fix.

    Returns ``(seg (m, K, N, 3), source (m, K) index into PLAN_SOURCES, claimed (m, K, V, N))``."""
    from scripts.review import dlt
    a0, m = lo - first, hi - lo + 1
    seg = nodes[a0:a0 + m].astype(float).copy()
    K, N, V = seg.shape[1], seg.shape[2], kp.shape[2]
    src = np.zeros((m, K), np.int8)
    edited = np.zeros((m, K), bool)
    top = bool(plan.get("top_anchor", True))
    with np.errstate(all="ignore"):                                # each fish's usual node-to-pectoral lengths
        usual = np.nanmedian(np.linalg.norm(nodes[::7] - nodes[::7, :, pect:pect + 1], axis=3), axis=0)   # (K, N)
    fish = {int(key): fp for key, fp in plan.get("fish", {}).items()}
    for _f, kk in manual:                                          # a hand-placed frame needs no interval
        fish.setdefault(int(kk), {})
    for k, fp in sorted(fish.items()):
        views = [v for v in fp.get("views", [0, 1, 2]) if v < V]
        hand = {f - lo: v for (f, kk), v in manual.items() if kk == k and lo <= f <= hi}
        dropped = {}
        for a_, b_, method in normalize_drop(fp.get("drop", [])):
            for f in range(max(int(a_), lo), min(int(b_), hi) + 1):
                dropped[f - lo] = method
        idx = np.array(sorted(dropped), int)
        for block in (np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if len(idx) else []):
            i0, i1 = int(block[0]), int(block[-1])
            inner = np.arange(i0, i1 + 1)
            keys = sorted({x for x in (i0 - 1, i1 + 1) if 0 <= a0 + x < len(nodes)} | {i for i in hand if i0 <= i <= i1})
            if not keys:
                continue
            kv = np.stack([seg[x, k] if 0 <= x < m else nodes[a0 + x, k].astype(float) for x in keys])
            for j_, x in enumerate(keys):
                if x in hand:
                    have = np.isfinite(hand[x]).all(axis=1)
                    kv[j_, have] = hand[x][have]
            lin = _fill_linear(kv, keys, inner.astype(float))
            out, how = lin.copy(), np.ones(len(inner), np.int8)
            rebuild = np.array([dropped[i] in ("from2d", "sleap") for i in inner])
            if rebuild.any():
                rows_ = a0 + inner[rebuild]
                if det is not None and slots is not None:
                    obs = kp[rows_, k].astype(float).copy()
                    sel = inner[rebuild]
                    is_sleap = np.array([dropped[i] == "sleap" for i in sel])
                    # follow the detections between consecutive key frames (the kept frames around the block
                    # and the hand-placed frames inside it)
                    key_val = {x: kv[j_] for j_, x in enumerate(keys)}
                    cuts = sorted(set(keys))
                    for lo_k, hi_k in zip([None] + cuts, cuts + [None]):
                        part = np.flatnonzero(is_sleap & (sel > (lo_k if lo_k is not None else -10 ** 9))
                                              & (sel < (hi_k if hi_k is not None else 10 ** 9)))
                        if not len(part):
                            continue
                        obs[part] = track_2d(det[rows_[part]], slots[rows_[part], k], lin[rebuild][part],
                                             key_val.get(lo_k), key_val.get(hi_k), cams, views, top)
                else:
                    obs = kp[rows_, k]
                rb = from_2d_nodes(obs, cams, views, top, fallback=lin[rebuild])
                if top and 0 in views:
                    rb = keep_length(rb, obs[:, 0], cams[0], usual[k], pect)
                ok = np.isfinite(rb).all(axis=2)
                part = out[rebuild]
                part[ok] = rb[ok]
                out[rebuild] = part
                how[rebuild] = np.where(ok.any(axis=1), 2, 1)
            for j_, x in enumerate(keys):                          # hand-placed frames inside stay as placed
                if i0 <= x <= i1:
                    out[x - i0], how[x - i0] = kv[j_], 3
            missing = ~np.isfinite(out).all(axis=2)
            out[missing] = seg[inner, k][missing]
            seg[inner, k] = out
            src[inner, k] = np.maximum(src[inner, k], how)
            edited[inner, k] = True
        for i, v in hand.items():
            have = np.isfinite(v).all(axis=1)
            seg[i, k, have] = v[have]
            src[i, k], edited[i, k] = 3, True
    claimed = np.zeros((m, K, V, N), bool)
    if plan.get("partner", True) and edited.any():
        for i, k in zip(*np.nonzero(edited)):
            if not np.isfinite(seg[i, k]).all():
                continue
            placed = (clicks or {}).get((lo + int(i), int(k)), {})
            for v in range(V):
                pk = dlt.project(cams[v], seg[i, k])
                extra = [q for q in placed.get(v, {}).values() if q is not None]
                if extra:
                    pk = np.vstack([pk, np.asarray(extra, float)])
                for j in range(K):
                    if j == k or edited[i, j]:
                        continue
                    q = kp[a0 + i, j, v]
                    ok = np.isfinite(q).all(axis=1)
                    if ok.any():
                        dist = np.linalg.norm(q[:, None, :] - pk[None, :, :], axis=2).min(axis=1)
                        claimed[i, j, v] |= ok & (np.nan_to_num(dist, nan=np.inf) < CLAIM_PX)
        for j in range(K):
            rows = np.flatnonzero(claimed[:, j].any(axis=(1, 2)))
            if not len(rows):
                continue
            views_j = [v for v in plan.get("fish", {}).get(str(j), {}).get("views", [0, 1, 2]) if v < V]
            kpj = kp[a0 + rows, j].astype(float).copy()
            kpj[claimed[rows, j]] = np.nan
            rb = from_2d_nodes(kpj, cams, views_j, top, fallback=None)
            node_hit = claimed[rows, j].any(axis=1)                # (r, N)
            for n_ in range(N):
                fix = node_hit[:, n_]
                good = fix & np.isfinite(rb[:, n_]).all(axis=1)
                seg[rows[good], j, n_] = rb[good, n_]
                bad = np.zeros(m, bool)
                bad[rows[fix & ~good]] = True
                usable = ~bad & np.isfinite(seg[:, j, n_]).all(axis=1)
                if bad.any() and usable.any():
                    for c in range(3):
                        seg[bad, j, n_, c] = np.interp(np.flatnonzero(bad), np.flatnonzero(usable),
                                                       seg[usable, j, n_, c])
            src[rows, j] = np.where(src[rows, j] == 0, 4, src[rows, j])
    if plan.get("guide"):
        if names is None:
            raise ValueError("a plan with a guide needs the names of the tracks")
        apply_guide(seg, src, nodes, names, plan["guide"], cams, first, lo, usual, pect, head, det)
    return seg, src, claimed


GATE_PX = 30.0          # source px: a SLEAP detection further than this from where the fish should be is not it
ASSIGNED_BONUS = 0.8    # the detection the 3D step gave the fish counts as this much closer


def load_detections(package: Path) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    """Every SLEAP detection ``(n, V, D, N, 2)`` (source px, NaN = none) and, per frame, fish and view, the
    index of the one the 3D step gave the fish ``(n, K, V)`` (-1 = none); ``(None, None)`` without the file."""
    path = Path(package) / "detections.npz"
    if not path.is_file():
        return None, None
    with np.load(path) as z:
        det = z["det"]
        out = np.where(det == int(z["none"]), np.nan, det.astype(np.float32) / float(z["scale"]))
        return out, np.asarray(z["slots"])


def rematch_2d(det: np.ndarray, slot: np.ndarray, guide: np.ndarray, cams: list, views) -> np.ndarray:
    """Per frame and view the SLEAP detection that is this fish, from all of them: ``det`` ``(r, V, D, N, 2)``,
    ``slot`` ``(r, V)`` the one it was given, ``guide`` ``(r, N, 3)`` where it should be (from the key frames).
    The detection whose nodes lie nearest the guide's projection (head and tail either way round, the given
    one counted ``ASSIGNED_BONUS`` closer) within ``GATE_PX``. Returns ``(r, V, N, 2)`` in the guide's node
    order, NaN where no detection is close enough."""
    from scripts.review import dlt
    r, V, D, N, _ = det.shape
    out = np.full((r, V, N, 2), np.nan)
    flip = list(range(N))[::-1]
    for v in views:
        if v >= V:
            continue
        g = dlt.project(cams[v], np.nan_to_num(guide.reshape(-1, 3), nan=np.nan)).reshape(r, N, 2)
        for i in range(r):
            if not np.isfinite(g[i]).any():
                continue
            best, cost_best = None, GATE_PX
            for dd in range(D):
                q = det[i, v, dd]
                if not np.isfinite(q).any():
                    continue
                for order in (list(range(N)), flip):
                    dist = np.linalg.norm(q[order] - g[i], axis=1)
                    c = float(np.nanmean(dist)) if np.isfinite(dist).any() else np.inf
                    if int(slot[i, v]) == dd:
                        c *= ASSIGNED_BONUS
                    if c < cost_best:
                        best, cost_best = q[order], c
            if best is not None:
                out[i, v] = best
    return out


def _pick(det_iv: np.ndarray, slot_iv: int, guide_uv: np.ndarray) -> tuple[int, bool] | None:
    """(detection index, reversed) of the detection ``det_iv`` ``(D, N, 2)`` nearest ``guide_uv`` ``(N, 2)``
    within ``GATE_PX`` (the given one counted ``ASSIGNED_BONUS`` closer), or None."""
    best, cost_best = None, GATE_PX
    for dd in range(det_iv.shape[0]):
        q = det_iv[dd]
        if not np.isfinite(q).any():
            continue
        for rev in (False, True):
            dist = np.linalg.norm((q[::-1] if rev else q) - guide_uv, axis=1)
            if not np.isfinite(dist).any():
                continue
            c = float(np.nanmean(dist)) * (ASSIGNED_BONUS if int(slot_iv) == dd else 1.0)
            if c < cost_best:
                best, cost_best = (dd, rev), c
    return best


def track_2d(det: np.ndarray, slot: np.ndarray, guide: np.ndarray, left, right, cams: list, views,
             top_anchor: bool = True) -> np.ndarray:
    """The fish's SLEAP detections over a stretch of dropped frames between two key frames, followed frame
    by frame: forward from ``left`` and backward from ``right`` (``(N, 3)`` or None), each frame taking per
    view the detection nearest the fish's position on the frame before (``_pick``). A view's detection is
    used where both directions take the same one; where they differ, the one the 3D step gave the fish if
    either direction took it; else none (the frame is interpolated there). ``guide`` ``(r, N, 3)``: the
    interpolation between the key frames, used where the track has nothing yet.
    Returns ``(r, V, N, 2)`` in node order, NaN where no detection is used."""
    from scripts.review import dlt
    r, V, D, N, _ = det.shape
    views = [v for v in views if v < V]

    def run(order, start):
        picks = np.full((r, V), -1, int)
        rev = np.zeros((r, V), bool)
        prev = start
        for i in order:
            ref = prev if prev is not None and np.isfinite(prev).all() else guide[i]
            obs = np.full((1, V, N, 2), np.nan)
            for v in views:
                hit = _pick(det[i, v], slot[i, v], dlt.project(cams[v], ref))
                if hit:
                    picks[i, v], rev[i, v] = hit
                    q = det[i, v, hit[0]]
                    obs[0, v] = q[::-1] if hit[1] else q
            x = from_2d_nodes(obs, cams, views, top_anchor, fallback=guide[i:i + 1])[0]
            prev = np.where(np.isfinite(x), x, guide[i])
        return picks, rev

    fw = run(range(r), left)
    bw = run(range(r - 1, -1, -1), right)
    out = np.full((r, V, N, 2), np.nan)
    for i in range(r):
        for v in views:
            (pf, rf), (pb, rb) = (fw[0][i, v], fw[1][i, v]), (bw[0][i, v], bw[1][i, v])
            if pf >= 0 and pf == pb:
                use, rev = pf, rf
            elif int(slot[i, v]) >= 0 and int(slot[i, v]) in (pf, pb):
                use = int(slot[i, v])
                rev = rf if pf == use else rb
            else:
                continue
            q = det[i, v, use]
            out[i, v] = q[::-1] if rev else q
    return out


LENGTH_TOL = 0.2        # a rebuilt node this far (relative) from its usual distance to the pectoral is moved


def keep_length(x: np.ndarray, top_uv: np.ndarray, cam_top: np.ndarray, med: np.ndarray, pect: int = 1) -> np.ndarray:
    """Rebuilt nodes ``x`` ``(r, N, 3)`` with every non-pectoral node whose distance to the pectoral is off its
    usual length ``med`` ``(N,)`` by more than ``LENGTH_TOL`` moved along the top camera's ray through its top
    detection ``top_uv`` ``(r, N, 2)`` to that length (the crossing nearer where it was; the ray's nearest
    point if it never comes that close). The top view's bend is kept; only the depth changes."""
    from scripts.review import dlt
    out = x.copy()
    for i in range(len(x)):
        P = x[i, pect]
        if not np.isfinite(P).all():
            continue
        for j in range(x.shape[1]):
            if j == pect or not np.isfinite(med[j]) or not np.isfinite(top_uv[i, j]).all():
                continue
            d = np.linalg.norm(x[i, j] - P) if np.isfinite(x[i, j]).all() else np.nan
            if np.isfinite(d) and abs(d / med[j] - 1.0) <= LENGTH_TOL:
                continue
            null = np.linalg.svd(np.asarray([top_uv[i, j][0] * cam_top[2] - cam_top[0],
                                             top_uv[i, j][1] * cam_top[2] - cam_top[1]]))[2][2:]
            pts = [h[:3] / h[3] for h in (null[0] + null[1], null[0] - null[1]) if abs(h[3]) > 1e-12]
            if len(pts) < 2:
                continue
            p0, dvec = pts[0], (pts[1] - pts[0]) / np.linalg.norm(pts[1] - pts[0])
            t0 = float(np.dot(P - p0, dvec))
            gap2 = float(np.sum((p0 + t0 * dvec - P) ** 2))
            ref = x[i, j] if np.isfinite(x[i, j]).all() else p0 + t0 * dvec
            if gap2 >= med[j] ** 2:
                out[i, j] = p0 + t0 * dvec
                continue
            h = np.sqrt(med[j] ** 2 - gap2)
            cands = [p0 + (t0 - h) * dvec, p0 + (t0 + h) * dvec]
            out[i, j] = min(cands, key=lambda c: np.linalg.norm(c - ref))
    return out


def from_2d_nodes(kp: np.ndarray, cams: list, views, top_anchor: bool = True,
                  fallback: np.ndarray | None = None) -> np.ndarray:
    """``(n, N, 3)`` nodes of one fish rebuilt from its 2D detections ``kp`` ``(n, V, N, 2)`` (source pixels)
    in the cameras ``views`` only; NaN where a node cannot be rebuilt.

    ``top_anchor`` (with the top camera among ``views`` and seeing the node): the node lies on the top
    camera's ray, so it projects exactly onto the top detection and the top view's bend is kept; the side
    cameras give only its depth (without one, the depth of ``fallback`` ``(n, N, 3)``, e.g. the tracked 3D).
    Otherwise: linear least squares over the chosen cameras that see the node (at least two)."""
    from scripts.review import dlt
    n, V, N, _ = kp.shape
    out = np.full((n, N, 3), np.nan)
    views = [v for v in views if v < V]
    for i in range(n):
        for j in range(N):
            seen = [v for v in views if np.isfinite(kp[i, v, j]).all()]
            if top_anchor and 0 in seen:
                sides = [v for v in seen if v != 0]
                fb = None if fallback is None else fallback[i, j]
                X = dlt.triangulate_on_ray(cams[0], kp[i, 0, j], [cams[v] for v in sides],
                                           [kp[i, v, j] for v in sides], fallback=fb)
                if X is not None:
                    out[i, j] = X
            elif len(seen) >= 2:
                out[i, j] = dlt.triangulate([cams[v] for v in seen], [kp[i, v, j] for v in seen])[0]
    return out


def appearance_naming(bins: dict, ledger_label: np.ndarray, first: int, a: int, b: int,
                      logp: np.ndarray | None = None, pos: np.ndarray | None = None) -> np.ndarray:
    """``(b - a + 1, 3)`` names per frame of frames ``a..b`` (absolute) from the appearance votes.

    Every 0.25-s bin takes ``id_correct.run_names`` of its own votes; a bin without enough votes keeps
    the names of the bin before it, the first one starting from the ledger's names at ``a``. With the
    per-frame evidence ``logp`` and body positions ``pos`` (pectoral, ``(n, 3, 3)``), every change of
    names is moved from its bin edge to the frame where it happened (``snap_switches``).
    """
    out = np.empty((b - a + 1, 3), np.int8)
    prev = tuple(int(x) for x in ledger_label[a - first])
    step = bins["step"]
    for k in range((a - first) // step, (b - first) // step + 1):
        names = C.run_names(bins, k, k, prev)
        lo, hi = max(a, first + k * step), min(b, first + (k + 1) * step - 1)
        out[lo - a:hi - a + 1] = names
        prev = names
    if logp is None or pos is None:
        return out
    return snap_switches(out, ledger_label[a - first], logp, pos, first, a, step)


def snap_switches(naming: np.ndarray, start_names: np.ndarray, logp: np.ndarray, pos: np.ndarray, first: int,
                  a: int, step: int) -> np.ndarray:
    """Move every change of ``naming`` (frames ``a..``) to the frame the tracks exchanged identity.

    The change lies between the last frame whose crop votes for an involved track's old name (at most
    ``SNAP_BINS`` bins before the bin edge: bins without a majority hold the names before them) and the
    first frame after it voting for the new name. Inside that
    window the switch goes to the largest body-position step of the involved tracks when one exceeds
    ``JUMP_MM`` (the chain jumping from one fish to the other), else to their closest approach.
    """
    out = naming.copy()
    n = len(out)
    changes, cur = [], np.asarray(start_names)
    for i in range(n):
        if (out[i] != cur).any():
            changes.append((i, cur.copy(), out[i].copy()))
            cur = out[i]
    ok = np.isfinite(logp[:, :, 0])
    vote = np.argmax(np.where(ok[:, :, None], logp, -np.inf), axis=2)
    floor = 0
    for c, (i, old, new) in enumerate(changes):
        nxt = changes[c + 1][0] if c + 1 < len(changes) else n
        moved = np.flatnonzero(old != new)
        t0 = a - first + i
        lo_lim, hi_lim = max(a - first + floor, t0 - SNAP_BINS * step, 1), min(a - first + nxt - 1, t0 + 2 * step)
        lo = lo_lim
        for t in range(t0 - 1, lo_lim - 1, -1):
            if any(ok[t, k] and vote[t, k] == old[k] for k in moved):
                lo = t + 1
                break
        hi = hi_lim
        for t in range(lo, hi_lim + 1):
            if any(ok[t, k] and vote[t, k] == new[k] for k in moved):
                hi = t
                break
        f = t0
        if hi > lo:
            steps = np.nan_to_num(np.linalg.norm(pos[lo:hi + 1][:, moved] - pos[lo - 1:hi][:, moved], axis=2))
            if steps.max() > JUMP_MM:
                f = lo + int(steps.sum(axis=1).argmax())
            else:
                f = C.closest_approach(pos, [int(k) for k in moved], lo, hi)
        j = int(np.clip(f - (a - first), floor, nxt))
        if j > i:
            out[i:j] = old
        elif j < i:
            out[j:i] = new
        floor = j
    return out


def merge(runs: list[tuple[int, int]], gap: int) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for a, b in sorted(runs):
        if out and a <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def geometry_runs(nodes: np.ndarray, pect: int, head: int, tail: int, analysed: np.ndarray, fps: float
                  ) -> dict[int, list[tuple[int, int, str]]]:
    """Per track: (first, last frame index, kinds) of the jump and body-length runs left after the spike repair."""
    out = {}
    gap = int(round(MERGE_S * fps))
    for k in range(nodes.shape[1]):
        p = nodes[:, k, pect]
        step = np.r_[0.0, np.nan_to_num(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        jump = (step > JUMP_MM) & analysed
        length = (np.linalg.norm(nodes[:, k, head] - p, axis=1) + np.linalg.norm(nodes[:, k, tail] - p, axis=1))
        med = np.nanmedian(length[analysed]) if analysed.any() else np.nanmedian(length)
        bad_len = np.nan_to_num((length < LENGTH_RANGE[0] * med) | (length > LENGTH_RANGE[1] * med)).astype(bool)
        bad_len &= analysed
        runs = [(int(a) - 1, int(b), "jump") for a, b in S.runs_of(jump)]
        runs += [(int(a), int(b) - 1, "body_length") for a, b in S.runs_of(bad_len) if b - a >= LENGTH_MIN_FRAMES]
        merged = []
        for a, b in merge([(a, b) for a, b, _ in runs], gap):
            kinds = sorted({kind for x, y, kind in runs if x <= b and y >= a})
            merged.append((a, b, "+".join(kinds)))
        out[k] = merged
    return out


def build_events(package: Path, appearance: Path | None = None) -> tuple[pd.DataFrame, dict]:
    pkg = load_package(package)
    state = id_pass_state(package, pkg)
    first, n, fps = int(pkg["frames"][0]), len(pkg["frames"]), pkg["fps"]
    status, names = state["status"], state["names"]
    analysed = status != S.NOT_ANALYSED
    rows = []
    # identity: discarded / unwatched ranges of the ID-pass
    bridge_max = int(round(BRIDGE_MAX_S * fps))
    covered = np.zeros(n, bool)
    for code, why in ((S.UNUSABLE, "unusable in the ID-pass"), (S.UNWATCHED, "not watched in the ID-pass")):
        for a, b in S.runs_of(status == code):
            a, b = int(a), int(b) - 1
            covered[a:b + 1] = True
            short = b - a + 1 <= bridge_max
            rows.append({"kind": "discarded", "group": "identity", "start": first + a, "end": first + b, "track": -1,
                         "proposal": "bridge" if short else "discard", "options": "bridge|keep|discard",
                         "detail": why})
    # identity: appearance disagreements touching kept frames
    app_info = None
    if appearance is not None:
        app = C.Appearance.load(appearance)
        bins = C.appearance_bins(app, first, fps)
        runs = C.disagreement_runs(bins, C.agreement_codes(bins, names, first), fps, names, first)
        for r in runs:
            seg = status[r["start"] - first:r["end"] - first + 1]
            if not np.isin(seg, (S.WATCHED_SAFE, S.WATCHED_DANGER)).any():
                continue
            plan = C.appearance_plan(r, names, pkg["xyz"], first, fps)
            perm = "/".join(f"{pkg['fish_ids'][k]}={C.LABELS[r['perm'][k]]}" for k in range(3))
            rows.append({"kind": "appearance", "group": "identity", "start": plan["start"], "end": plan["end"] - 1,
                         "track": -1, "proposal": "appearance", "options": "appearance|keep|discard",
                         "detail": f"appearance says {perm}; swap at {plan['start']}, back at {plan['end']}",
                         "swap_in": ";".join(f"{a}-{b}" for a, b in plan["pairs"]),
                         "swap_out": ";".join(f"{a}-{b}" for a, b in plan["back"])})
            covered[plan["start"] - first:plan["end"] - first] = True
        app_info = {"folder": str(app.folder), "evidence_sha256": sha256(app.folder / "evidence.npz")}
    # geometry, after the automatic spike repair, outside the identity events
    names_nodes = pkg["node_names"]
    pect, head, tail = names_nodes.index("pectoral"), names_nodes.index("mouth"), names_nodes.index("tail")
    clean, fixed = despike_tracks(pkg["nodes"], pect)
    geo = geometry_runs(clean, pect, head, tail, analysed & ~covered, fps)
    pose = S.pose_ranges(state["events"])
    for k, runs in geo.items():
        for a, b, kinds in runs:
            a, b = max(0, a - PAD_FRAMES), min(n - 1, b + PAD_FRAMES)
            rows.append({"kind": kinds, "group": "geometry", "start": first + a, "end": first + b, "track": k,
                         "proposal": "bridge", "options": "bridge|keep|discard",
                         "detail": f"{pkg['fish_ids'][k]} after the automatic spike repair"})
    for a, b, fish in pose:
        for f in (pkg["fish_ids"] if "*" in fish else fish):
            if f in pkg["fish_ids"] and b >= state["start"]:
                rows.append({"kind": "pose_marked", "group": "geometry", "start": max(a, state["start"]), "end": b,
                             "track": pkg["fish_ids"].index(f), "proposal": "bridge", "options": "bridge|keep|discard",
                             "detail": "B range of the ID-pass: wrong pose, identity right"})
    ev = pd.DataFrame(rows, columns=[c for c in EVENT_COLUMNS_OUT if c != "event_id"])
    ev = ev[ev.end >= state["start"]].sort_values(["start", "group", "track"], kind="stable").reset_index(drop=True)
    ev.insert(0, "event_id", [f"E{i + 1:04d}" for i in range(len(ev))])
    record = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "tool": "scripts.review.event_queue build",
              "package": str(package), "fps": fps, "analysis_start_frame": state["start"],
              "reviewer_start_frame": state["reviewer_start"], "min_start_s": MIN_START_S,
              "settings": {"bridge_max_s": BRIDGE_MAX_S, "jump_mm": JUMP_MM, "length_range": LENGTH_RANGE,
                           "length_min_frames": LENGTH_MIN_FRAMES, "merge_s": MERGE_S, "pad_frames": PAD_FRAMES,
                           "spike_rule": PostParams().__dict__},
              "auto_spike_node_frames": int(fixed[analysed].sum()),
              "counts": {k: int(v) for k, v in ev.kind.value_counts().items()},
              "inputs": {"review_data": sha256(package / "review_data.npz"), **state["ledger_sha256"],
                         "appearance": app_info}}
    return ev, record


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build", help="list the events of one package")
    p.add_argument("package", type=Path)
    p.add_argument("--appearance", type=Path, default=None, help="<package>/appearance/<run> (appearance_evidence)")
    p.add_argument("--dry-run", action="store_true", help="print the counts, write nothing")
    args = ap.parse_args(argv)
    events, record = build_events(args.package, args.appearance)
    fps = record["fps"]
    dur = (events.end - events.start + 1) / fps
    print(json.dumps({"counts": record["counts"], "auto_spike_node_frames": record["auto_spike_node_frames"],
                      "events": len(events), "seconds_in_events": round(float(dur.sum()), 1),
                      "median_event_s": round(float(dur.median()), 2) if len(dur) else 0}, indent=1))
    if args.dry_run:
        return 0
    out = args.package / FOLDER
    if (out / "events.csv").exists():
        raise SystemExit(f"{out / 'events.csv'} exists; decisions refer to its event ids")
    out.mkdir(parents=True, exist_ok=True)
    events.to_csv(out / "events.csv", index=False)
    record["events_sha256"] = sha256(out / "events.csv")
    (out / "events.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(f"wrote {out / 'events.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
