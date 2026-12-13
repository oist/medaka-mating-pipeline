"""Export of the event review (version 2): the complete 3D of one recording, every frame accounted for.

``python -m scripts.review.export_events <package> [--allow-incomplete]``

Inputs: the package's ``review_data.npz``, the human ID-pass ledger (``id_pass/``, read only), the
frozen event list, the reviewer's splits and decisions (``event_review/events.csv``, ``splits.csv``,
``decisions.csv``; see
``event_queue``). Refuses to write while an event is undecided (lists them); ``--allow-incomplete``
writes ``complete_3d_INCOMPLETE.csv.gz`` for inspection.

Steps, each declared in the output:

1. names: the ID-pass's ``label`` / ``swap`` events replayed as its GUI shows them, plus the swaps of
   every event decided ``appearance`` (in at its start, back at its end + 1); inside discarded ranges
   decided ``appearance``, the appearance names of every 0.25-s bin, each change moved to the frame the
   tracks exchanged (``event_queue.appearance_naming``, ``snap_switches``);
2. positions: the package's 3D nodes, spikes of up to 12 frames repaired per track (``auto_spike``);
3. per named fish, positions replaced where a decision says so (``bridge``: the range except the
   reviewer's anchor frames, which the interpolation passes through; ``discard``:
   the range, filled only so that nothing is missing) and where the package has none, by linear
   interpolation in time between the nearest kept frames (nearest value held at the recording edges).

One row per analysed frame (from max(60 s, the reviewer's S) to the end) and fish ``F``, ``M1``,
``M2``: ``frame``, ``time_s``, ``label``, ``package_id``, ``X/Y/Z`` (the fish centroid of the package,
moved with the pectoral where repaired), every node ``<node>_X/Y/Z``, ``position_source`` (0
observed, 1 package_interpolated, 2 auto_spike, 3 bridged, 4 filled, 5 held, 6 discarded_filled, 7 manual:
nodes placed by hand in ``event_gui``, triangulated from two or more cameras, 8 from_2d: rebuilt from the
2D detections - the ones the 3D step gave the fish (``from2d``) or re-picked from every SLEAP detection
(``sleap``) - with the top camera on its ray, the side cameras giving depth, the fish's usual lengths kept),
9 partner_fixed: a node of this fish whose detection lay on another fish's corrected node was rebuilt
without it (decision ``edit`` with ``partner``); inside an ``edit`` plan, interpolated frames are 3 bridged,
rebuilt ones 8 from_2d, hand-placed ones 7 manual; 10 guided: a stretch fixed per name from the reviewer's
clicks in the top camera, the whole fish moved as one body - identity checked, the 3D only its rough course,
``event_queue.apply_guide``),
``identity_ok`` (False only inside identity events decided ``discard``), ``position_ok`` (False where
positions were discarded, or filled inside a discarded range), ``event_id`` / ``decision`` of the
event covering the row, if any, ``names_source`` (``id_pass`` or ``appearance``). For analyses: ``identity_ok & position_ok``; for a measured-only
sensitivity check also ``position_source <= 2``.

Writes ``<package>/exports/event_review/complete_3d.csv.gz`` and ``complete_3d.json`` (checks, counts,
input SHA-256).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd

from scripts.review import event_queue as Q
from scripts.review import id_correct as C
from scripts.review.export_verified import fill_linear
from scripts.review.id_names import LABELS, names_from_events
from scripts.review.ledger import EVENT_COLUMNS, PAIR_SEP

SOURCE_NAMES = ("observed", "package_interpolated", "auto_spike", "bridged", "filled", "held", "discarded_filled",
                "manual", "from_2d", "partner_fixed", "guided")
OBSERVED, PACKAGE_INTERP, AUTO_SPIKE, BRIDGED, FILLED, HELD, DISCARDED, MANUAL, FROM_2D, PARTNER, GUIDED = range(11)
PLAN_CODES = {1: BRIDGED, 2: FROM_2D, 3: MANUAL, 4: PARTNER, 5: GUIDED}   # event_queue.PLAN_SOURCES -> position_source
DECISION_COLUMNS = ["event_id", "decision", "start", "end", "reviewer", "saved_at", "seconds_on_item", "note",
                    "tracks", "anchors", "views", "top_anchor", "plan"]
# tracks: ";"-separated package tracks a bridge / discard / from2d applies to (empty: the event's);
# anchors: ";"-separated frames inside a bridged range whose tracked positions are kept (the bridge passes them);
# views: ";"-separated cameras a from2d decision uses (empty: all); top_anchor: from2d puts nodes on the top ray;
# plan: JSON of an "edit" decision (event_queue.format_plan): per fish intervals / anchors / cameras


def read_decisions(folder: Path) -> pd.DataFrame:
    path = folder / "decisions.csv"
    if not path.is_file():
        return pd.DataFrame(columns=DECISION_COLUMNS)
    d = pd.read_csv(path, dtype={"event_id": str, "decision": str, "tracks": str, "anchors": str, "views": str,
                                 "top_anchor": str, "plan": str})
    for c in ("tracks", "anchors", "views", "plan"):
        if c not in d:
            d[c] = ""
    if "top_anchor" not in d:
        d["top_anchor"] = "True"
    return d.fillna({"note": "", "tracks": "", "anchors": "", "views": "", "top_anchor": "True", "plan": ""})


def inherit_merged(events: pd.DataFrame, raw: pd.DataFrame, decisions: pd.DataFrame) -> pd.DataFrame:
    """Decisions with a row for every merged event that has none yet but whose members were all decided
    before the merge (``event_queue.merged_decision``)."""
    have = set(decisions.event_id)
    by_id = {r.event_id: r._asdict() for r in decisions.itertuples(index=False)}
    rows = []
    for e in events.itertuples():
        if e.event_id in have or ";" not in str(getattr(e, "members", "")):
            continue
        md = Q.merged_decision(e, raw, by_id)
        if md and md["complete"]:
            rows.append({"event_id": e.event_id, **{c: md.get(c, "") for c in DECISION_COLUMNS[1:]}})
    return pd.concat([decisions, pd.DataFrame(rows, columns=DECISION_COLUMNS)], ignore_index=True) if rows else decisions


def remap_manual(manual: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Hand-placed points filed under a merged event's members, filed under the merged event."""
    owner = {}
    for e in events.itertuples():
        for m_ in str(getattr(e, "members", "")).split(";"):
            if m_ and m_ != e.event_id:
                owner[m_] = e.event_id
    manual = manual.copy()
    manual["event_id"] = manual.event_id.map(lambda x: owner.get(x, x))
    return manual


def names_range(e, a: int, b: int) -> tuple[int, int]:
    """Frames ``a..b`` of an event limited to its identity members' frames (where names may change)."""
    lo, hi = getattr(e, "names_start", np.nan), getattr(e, "names_end", np.nan)
    if pd.notna(lo) and pd.notna(hi):
        return max(a, int(lo)), min(b, int(hi))
    return a, b


def appearance_folder(package: Path, record: dict) -> Path:
    """The appearance run the event list was built from. The list stores an absolute path, and drive letters
    differ between computers: if that path is missing, the run of the same name inside this package is
    used, provided its ``evidence.npz`` has the SHA-256 the list recorded."""
    folder = Path(record["folder"])
    if (folder / "evidence.npz").is_file():
        return folder
    name = PureWindowsPath(record["folder"]).name if "\\" in str(record["folder"]) else folder.name
    local = package / "appearance" / name
    want = record.get("evidence_sha256")
    if (local / "evidence.npz").is_file() and (not want or Q.sha256(local / "evidence.npz") == want):
        return local
    raise SystemExit(f"appearance evidence of the event list not found: {folder} (nor a matching {local})")


def load_2d(package: Path, pkg: dict) -> tuple[np.ndarray, list]:
    """The package's 2D detections ``(n, K, V, N, 2)`` and its fitted cameras (as event_gui fits them)."""
    from scripts.review import dlt
    with np.load(package / "review_data.npz") as z:
        kp, proj = np.asarray(z["kp2d"]), np.asarray(z["proj2d"])
    return kp, [dlt.fit(pkg["xyz"], proj[:, :, v]) for v in range(proj.shape[2])]


def apply_plans(package: Path, pkg: dict, events: pd.DataFrame, dec: pd.DataFrame, manual: pd.DataFrame,
                clean: np.ndarray, names_arr: np.ndarray | None = None) -> np.ndarray:
    """``edit`` decisions: every plan applied in place to ``clean``; returns ``(n, 3)`` position_source codes
    (-1 where no plan changed the fish). ``names_arr`` ``(n, 3)``: the exported name of each track per frame (a
    plan's guide moves names, not tracks)."""
    n, first = len(pkg["frames"]), int(pkg["frames"][0])
    codes = np.full((n, 3), -1, int)
    todo = [(e, dec.loc[e.event_id]) for e in events.itertuples()
            if e.event_id in dec.index and Q.parse_decision(dec.loc[e.event_id, "decision"])[1] == "edit"]
    if not todo:
        return codes
    kp, cams = load_2d(package, pkg)
    det, slots = Q.load_detections(package)
    names = list(pkg["node_names"])
    names_per_frame = names_arr
    for e, d in todo:
        plan = Q.parse_plan(d["plan"])
        hand = Q.manual_nodes(manual[manual.event_id == e.event_id], names)
        span = Q.plan_frames(plan, hand)
        if span is None:
            continue
        lo, hi = max(first, span[0]), min(first + n - 1, span[1])
        clicks = Q.manual_clicks(manual[manual.event_id == e.event_id])
        seg, src, _claimed = Q.apply_plan(clean, kp, cams, plan, hand, first, lo, hi, clicks, det, slots,
                                          pect=names.index("pectoral"), head=names.index("mouth"),
                                          names=names_per_frame)
        clean[lo - first:hi - first + 1] = seg
        for code, value in PLAN_CODES.items():
            block = codes[lo - first:hi - first + 1]
            block[src == code] = value
    return codes


def top_anchor_of(field) -> bool:
    return str(field).strip().lower() not in ("false", "0", "no")


def apply_from_2d(package: Path, pkg: dict, events: pd.DataFrame, dec: pd.DataFrame, clean: np.ndarray) -> tuple:
    """``from2d`` decisions: the chosen fish's nodes over the range rebuilt from its 2D detections (in place in
    ``clean``). Returns ``(rebuilt, gap)`` ``(n, 3)`` masks: some node rebuilt (a node that cannot be keeps its
    tracked position) / none rebuilt (bridged like a bridge)."""
    n, first = len(pkg["frames"]), int(pkg["frames"][0])
    rebuilt, gap = np.zeros((n, 3), bool), np.zeros((n, 3), bool)
    todo = [(e, dec.loc[e.event_id]) for e in events.itertuples()
            if e.event_id in dec.index and Q.parse_decision(dec.loc[e.event_id, "decision"])[1] == "from2d"]
    if not todo:
        return rebuilt, gap
    kp, cams = load_2d(package, pkg)
    for e, d in todo:
        a, b = max(0, int(d["start"]) - first), min(n - 1, int(d["end"]) - first)
        chosen = Q.decision_tracks(e, d["tracks"])
        for k in Q.event_tracks(e):
            if k not in chosen:
                continue
            seg = clean[a:b + 1, k]
            new = Q.from_2d_nodes(kp[a:b + 1, k], cams, Q.parse_views(d["views"]), top_anchor_of(d["top_anchor"]),
                                  fallback=seg)
            ok = np.isfinite(new).all(axis=2)
            seg[ok] = new[ok]
            rebuilt[a:b + 1, k] |= ok.any(axis=1)
            gap[a:b + 1, k] |= ~ok.any(axis=1)
    return rebuilt, gap


def appearance_swaps(events: pd.DataFrame, decisions: pd.DataFrame, fish_ids: list[str]) -> pd.DataFrame:
    """Ledger swap rows for every event decided ``appearance`` (start / end as decided)."""
    rows = []
    dec = decisions.set_index("event_id")
    for e in events[events.kind == "appearance"].itertuples():
        if e.event_id not in dec.index or not Q.parse_decision(dec.loc[e.event_id, "decision"])[0]:
            continue
        a, b = int(dec.loc[e.event_id, "start"]), int(dec.loc[e.event_id, "end"])
        for frame, pairs in ((a, e.swap_in), (b + 1, e.swap_out)):
            for i, pair in enumerate(str(pairs).split(";") if isinstance(pairs, str) and pairs else []):
                x, y = (int(v) for v in pair.split("-"))
                rows.append({"event_id": f"{e.event_id}-{frame}-{i}", "group": e.event_id, "kind": "swap",
                             "fish": PAIR_SEP.join((fish_ids[x], fish_ids[y])), "frame": str(frame), "frame_end": "",
                             "frame_marked": str(frame), "value": "1", "risk_id": "", "session": "event_review",
                             "created": "", "note": "appearance decision"})
    return pd.DataFrame(rows, columns=EVENT_COLUMNS)


def build(package: Path, allow_incomplete: bool = False) -> tuple[pd.DataFrame, dict]:
    folder = package / Q.FOLDER
    events = Q.load_events(folder)
    decisions = inherit_merged(events, Q.load_events(folder, merge=False), read_decisions(folder))
    pkg = Q.load_package(package)
    state = Q.id_pass_state(package, pkg)
    first, n, fps, fish_ids = int(pkg["frames"][0]), len(pkg["frames"]), pkg["fps"], pkg["fish_ids"]
    undecided = sorted(set(events.event_id) - set(decisions.event_id))
    report = {"events": int(len(events)), "decided": int(len(events) - len(undecided)),
              "undecided": undecided[:50], "undecided_count": len(undecided)}
    if undecided and not allow_incomplete:
        raise SystemExit("not every event is decided, nothing written:\n" + json.dumps(report, indent=1))
    dec = decisions.set_index("event_id")
    ledger_events = pd.concat([state["events"], appearance_swaps(events, decisions, fish_ids)], ignore_index=True)
    names = names_from_events(ledger_events, fish_ids, pkg["frames"])
    names_src = np.zeros(n, bool)                                   # True: named by appearance votes
    app_disc = [e for e in events.itertuples() if Q.has_kind(e, "discarded") and e.event_id in dec.index
                and Q.parse_decision(dec.loc[e.event_id, "decision"])[0]]
    meta = folder / "events.json"
    app_record = json.loads(meta.read_text(encoding="utf-8"))["inputs"].get("appearance") if meta.is_file() else None
    if app_disc:
        if not app_record:
            raise SystemExit("discarded ranges decided 'appearance' but the event list has no appearance run")
        app = C.Appearance.load(appearance_folder(package, app_record))
        bins = C.appearance_bins(app, first, fps)
        pect_pos = Q.despike_tracks(pkg["nodes"], pkg["node_names"].index("pectoral"))[0][
            :, :, pkg["node_names"].index("pectoral")]
        for e in app_disc:
            a, b = names_range(e, int(dec.loc[e.event_id, "start"]), int(dec.loc[e.event_id, "end"]))
            names[a - first:b - first + 1] = Q.appearance_naming(bins, names, first, a, b, app.logp, pect_pos)
            names_src[a - first:b - first + 1] = True
    pect = pkg["node_names"].index("pectoral")
    clean, fixed = Q.despike_tracks(pkg["nodes"], pect)
    # from2d decisions rebuild nodes from the 2D detections (hand-placed frames below still win)
    from2d, from2d_gap = apply_from_2d(package, pkg, events, dec, clean)
    # hand-placed nodes (clicked in two or more cameras) of decided events replace the tracked ones
    manual = remap_manual(Q.read_manual(folder), events)
    manual = manual[manual.event_id.isin(dec.index)]
    manual_mask = np.zeros((n, 3), bool)
    for (f, k), nodes in Q.manual_nodes(manual, list(pkg["node_names"])).items():
        t = f - first
        if 0 <= t < n:
            have = np.isfinite(nodes).all(axis=1)
            clean[t, k, have] = nodes[have]
            manual_mask[t, k] = True
    # edit decisions: per-fish plans (hand-placed frames are their key frames)
    plan_codes = apply_plans(package, pkg, events, dec, manual, clean, names)
    shift = clean[:, :, pect] - pkg["nodes"][:, :, pect]
    xyz = pkg["xyz"] + np.nan_to_num(shift)                        # the centroid moves with a repaired pectoral
    analysed = np.arange(n) >= state["start"] - first
    # per frame and track: what the decisions say
    replace = np.zeros((n, 3), bool)
    discard_pos = np.zeros((n, 3), bool)
    id_bad = np.zeros(n, bool)
    event_of = np.full((n, 3), "", object)
    decision_of = np.full((n, 3), "", object)
    for e in events.itertuples():
        if e.event_id not in dec.index:
            continue
        d = dec.loc[e.event_id]
        a, b = int(d["start"]) - first, int(d["end"]) - first
        sl = slice(max(0, a), max(0, b + 1))
        chosen = Q.decision_tracks(e, d["tracks"])
        _names_app, pos = Q.parse_decision(d["decision"])
        for k in Q.event_tracks(e):
            event_of[sl, k], decision_of[sl, k] = e.event_id, d["decision"]
            if pos == "from2d" and k in chosen:
                replace[sl, k] = from2d_gap[sl, k]                 # frames rebuilt from 2D are kept
            if pos in ("bridge", "discard") and k in chosen:
                replace[sl, k] = True
                if pos == "bridge":
                    for f in Q.parse_anchors(d["anchors"]):
                        if a <= f - first <= b:
                            replace[f - first, k] = False
            if pos == "discard" and k in chosen:
                discard_pos[sl, k] = True
        if e.group == "identity" and pos == "discard":
            na, nb = names_range(e, a + first, b + first)
            id_bad[max(0, na - first):max(0, nb - first + 1)] = True
    replace[manual_mask] = False                                    # a hand-placed frame is kept: bridges pass it
    if undecided:                                                   # inspection only: undecided identity events
        for e in events[events.event_id.isin(undecided) & (events.group == "identity")].itertuples():
            na, nb = names_range(e, int(e.start), int(e.end))
            id_bad[max(0, na - first): max(0, nb - first + 1)] = True
    rows_t = np.flatnonzero(analysed)
    t_all = np.arange(n)
    parts, counts = [], {}
    for li, label in enumerate(LABELS):
        has = (names == li).any(axis=1)
        k_of = np.where(has, np.argmax(names == li, axis=1), 0)
        c = xyz[t_all, k_of]
        nd = clean[t_all, k_of]
        src = pkg["source"][t_all, k_of].copy()
        flat = np.concatenate([c, nd.reshape(n, -1)], axis=1)
        finite = np.isfinite(flat).all(axis=1)
        rep = replace[t_all, k_of] | ~has
        keep = finite & ~rep
        filled, held = fill_linear(flat, keep)
        pos_src = np.where(pkg["interp"][t_all, k_of], PACKAGE_INTERP, OBSERVED)
        pos_src = np.where(fixed[t_all, k_of].any(axis=1), AUTO_SPIKE, pos_src)
        pos_src = np.where(~finite, FILLED, pos_src)
        pos_src = np.where(rep, BRIDGED, pos_src)
        pos_src = np.where(discard_pos[t_all, k_of], DISCARDED, pos_src)
        pos_src = np.where(from2d[t_all, k_of] & ~rep, FROM_2D, pos_src)
        pos_src = np.where(manual_mask[t_all, k_of], MANUAL, pos_src)
        pc = plan_codes[t_all, k_of]
        pos_src = np.where((pc >= 0) & ~rep, pc, pos_src)
        pos_src = np.where(held, HELD, pos_src)
        src[pos_src >= BRIDGED] = -1
        c, nd = filled[:, :3], filled[:, 3:].reshape(nd.shape)
        position_ok = ~discard_pos[t_all, k_of] & ~id_bad
        d = {"frame": pkg["frames"][rows_t], "time_s": np.round(pkg["frames"][rows_t] / fps, 4), "label": label,
             "package_id": np.array(fish_ids)[k_of[rows_t]],
             "X": c[rows_t, 0], "Y": c[rows_t, 1], "Z": c[rows_t, 2]}
        for j, node in enumerate(pkg["node_names"]):
            for a, axis in enumerate("XYZ"):
                d[f"{node}_{axis}"] = nd[rows_t, j, a]
            d[f"{node}_source"] = src[rows_t, j]
        d.update({"position_source": pos_src[rows_t], "position_source_name": np.array(SOURCE_NAMES)[pos_src[rows_t]],
                  "identity_ok": ~id_bad[rows_t], "position_ok": position_ok[rows_t],
                  "event_id": event_of[rows_t, k_of[rows_t]], "decision": decision_of[rows_t, k_of[rows_t]],
                  "names_source": np.where(names_src[rows_t], "appearance", "id_pass")})
        parts.append(pd.DataFrame(d))
        counts[label] = {name: int((pos_src[rows_t] == i).sum()) for i, name in enumerate(SOURCE_NAMES)}
    table = pd.concat(parts, ignore_index=True).sort_values(["frame", "label"], kind="stable").reset_index(drop=True)
    pos_cols = ["X", "Y", "Z"] + [f"{nd}_{a}" for nd in pkg["node_names"] for a in "XYZ"]
    per_frame = table.groupby("frame")["label"].agg(lambda s: tuple(sorted(s)))
    usable = table.identity_ok & table.position_ok
    checks = {"rows": int(len(table)), "rows_expected": 3 * int(len(rows_t)),
              "frames_consecutive": bool(np.array_equal(np.unique(table.frame), pkg["frames"][rows_t])),
              "nan_positions": int(table[pos_cols].isna().to_numpy().sum()),
              "every_frame_F_M1_M2_once": bool((per_frame == tuple(sorted(LABELS))).all()),
              "all_events_decided": not undecided}
    record = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "tool": "scripts.review.export_events",
              "package": str(package), "fps": fps, "analysis_start_frame": state["start"],
              "reviewer_start_frame": state["reviewer_start"],
              "fish_frames_named_by_appearance_pct": round(100 * float(names_src[rows_t].mean()), 3),
              "appearance": app_record,
              "method": "names: ID-pass ledger + appearance decisions; positions: package 3D, spikes <= 12 frames "
                        "repaired per track, then linear interpolation in time per fish where bridged, discarded "
                        "or missing (nearest value held at the edges)",
              "position_source_codes": dict(enumerate(SOURCE_NAMES)), "position_source_counts": counts,
              "fish_frames_usable_pct": round(100 * float(usable.mean()), 3),
              "fish_frames_identity_discarded_pct": round(100 * float((~table.identity_ok).mean()), 3),
              "decisions": {k: int(v) for k, v in decisions.decision.value_counts().items()},
              "completeness": report, "checks": checks,
              "inputs": {"events": Q.sha256(folder / "events.csv"),
                         "splits": Q.sha256(folder / Q.SPLITS_FILE) if (folder / Q.SPLITS_FILE).is_file() else None,
                         "manual_points": (Q.sha256(folder / Q.MANUAL_FILE) if (folder / Q.MANUAL_FILE).is_file()
                                           else None),
                         "decisions": Q.sha256(folder / "decisions.csv") if (folder / "decisions.csv").is_file() else None,
                         "review_data": Q.sha256(package / "review_data.npz"), **state["ledger_sha256"]}}
    return table, record


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("package", type=Path)
    ap.add_argument("--allow-incomplete", action="store_true")
    args = ap.parse_args(argv)
    table, record = build(args.package, args.allow_incomplete)
    out_dir = args.package / "exports" / Q.FOLDER
    out_dir.mkdir(parents=True, exist_ok=True)
    done = record["checks"]["all_events_decided"]
    out = out_dir / ("complete_3d.csv.gz" if done else "complete_3d_INCOMPLETE.csv.gz")
    table.to_csv(out, index=False, float_format="%.3f")
    record["output"] = {"path": str(out), "sha256": Q.sha256(out)}
    (out_dir / out.name.replace(".csv.gz", ".json")).write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(json.dumps({"checks": record["checks"], "fish_frames_usable_pct": record["fish_frames_usable_pct"],
                      "position_source_counts": record["position_source_counts"]}, indent=1))
    print(f"wrote {out}")
    return 0 if done else 3


if __name__ == "__main__":
    sys.exit(main())
