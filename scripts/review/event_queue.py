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
DECISIONS = ("appearance", "bridge", "keep", "discard")
POSITIONS = ("keep", "bridge", "discard")


def parse_decision(decision: str) -> tuple[bool, str]:
    """``(names from appearance, position action)`` of a decision: ``keep`` / ``bridge`` / ``discard``
    (ID-pass names), ``appearance`` (appearance names, tracked positions) or ``appearance+bridge``."""
    parts = str(decision).split("+")
    names_app = parts[0] == "appearance"
    pos = parts[1] if names_app and len(parts) > 1 else ("keep" if names_app else parts[0])
    if pos not in POSITIONS:
        raise ValueError(f"unknown decision {decision!r}")
    return names_app, pos


MANUAL_FILE = "manual_points.csv"
MANUAL_COLUMNS = ["event_id", "frame", "track", "node", "view", "u", "v", "x", "y", "z", "reproj_px", "reviewer",
                  "saved_at"]
# one row per click (u, v: source-video pixels); x, y, z: the node triangulated from all its clicks in that
# frame (the same on each of its rows); reproj_px: that click's reprojection error


def read_manual(folder: Path) -> pd.DataFrame:
    path = folder / MANUAL_FILE
    if not path.is_file():
        return pd.DataFrame(columns=MANUAL_COLUMNS)
    return pd.read_csv(path, dtype={"event_id": str, "node": str, "view": str})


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


def load_events(folder: Path) -> pd.DataFrame:
    """The frozen ``events.csv`` with the reviewer's splits applied, in file order: a split of event ``X``
    at frame ``f`` replaces it by ``X.1`` (start..f-1) and ``X.2`` (f..end), each decided on its own."""
    events = pd.read_csv(folder / "events.csv", dtype={"event_id": str, "track": str, "swap_in": str,
                                                       "swap_out": str})
    events["root_start"], events["root_end"] = events.start, events.end     # the unsplit event's range
    for s in read_splits(folder).itertuples():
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


def decision_tracks(event, tracks_field) -> list[int]:
    """Tracks a decision's bridge / discard applies to: the reviewer's choice, else the event's tracks."""
    if isinstance(tracks_field, str) and tracks_field.strip():
        return [int(float(x)) for x in tracks_field.split(";")]
    return event_tracks(event)


def event_options(event, has_appearance: bool) -> list[str]:
    """Decisions allowed for an event; discarded ranges may take the appearance names when evidence exists."""
    opts = str(event.options).split("|")
    if has_appearance and event.kind == "discarded" and "appearance" not in opts:
        opts = ["appearance", *opts]
    return opts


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
