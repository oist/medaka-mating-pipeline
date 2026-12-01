"""Export a corrected recording: every analysed frame, all three fish named F / M1 / M2, no missing positions.

``python -m scripts.review.export_verified <package> [--ledger-dir <package>/id_verified] [--allow-incomplete]``

Reads the package's ``review_data.npz`` and a correction-pass ledger (``id_correct``; default
``<package>/id_verified``). The analysis starts at max(60 s, the reviewer's S) (medaka-3d decision
2026-11-27; ``--min-start-s``). Refuses to write unless every frame from the analysis start to the last
frame is identity-usable: watched and not unusable, or resolved (``resolved`` events). The blockers
(unwatched or unusable ranges, frames whose three names are not F, M1, M2 once each) are printed;
``--allow-incomplete`` writes anyway with ``identity_ok = False`` on them, for inspection only.

Names come from the ledger's ``label`` and ``swap`` events replayed exactly as the GUI shows them
(``id_names``). Positions are the package's 3D (centroid ``X/Y/Z`` and every node of
``nodes3d_filled``), taken per named fish after the swaps, then completed by one declared method,
**linear interpolation in time per fish and coordinate** between the nearest frames on either side
that keep their positions, with a mask in every row:

``position_source``
    0 ``observed`` - the package's position; 1 ``package_interpolated`` - interpolated by the
    package across a chain gap (``is_interpolated``); 2 ``bridged`` - inside a range resolved with I
    (positions not trusted there), replaced; 3 ``filled`` - missing (NaN) in the package, replaced;
    4 ``held`` - missing at the start or end of the recording, the nearest position repeated.

Other columns: ``frame``, ``time_s`` (frame / package fps), ``label``, ``package_id`` (track carrying
the fish), ``<node>_source`` (the package's own node source, -1 where this export replaced it),
``identity_status`` (``watched_safe``, ``watched_danger``, ``resolved_checked``, ``resolved_interp``,
``resolved_appearance``; ``blocked`` only with ``--allow-incomplete``), ``pose_bad`` (B ranges),
``x_marked`` (X ranges, resolved since). For analyses that must not see replaced positions, keep
``position_source <= 1``; break trajectories at the others.

Writes ``<package>/exports/<ledger folder>/verified_3d.csv.gz`` and ``verified_3d.json`` (checks,
counts, input SHA-256). Positions are the reconstruction's; the identities are the human's.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.review import id_segments as S
from scripts.review.id_names import LABELS, names_from_events, range_mask
from scripts.review.ledger import (COVERAGE_COLUMNS, EVENT_COLUMNS, analysis_start, read_csv, swap_list,
                                   watched_intervals)

SOURCE_NAMES = ("observed", "package_interpolated", "bridged", "filled", "held")
OBSERVED, PACKAGE_INTERP, BRIDGED, FILLED, HELD = range(5)
STATUS_NAMES = {S.WATCHED_SAFE: "watched_safe", S.WATCHED_DANGER: "watched_danger"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def fill_linear(values: np.ndarray, keep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Replace every value not in ``keep`` by linear interpolation in time between kept neighbours.

    ``values`` (n, d); returns the completed values and ``held`` (n,): replaced frames before the first
    or after the last kept frame (nearest kept value repeated). All NaN if nothing is kept.
    """
    out = values.astype(float).copy()
    held = np.zeros(len(values), bool)
    idx = np.flatnonzero(keep)
    if not len(idx):
        out[:] = np.nan
        return out, held
    t = np.arange(len(values))
    for c in range(values.shape[1]):
        out[:, c] = np.interp(t, idx, values[idx, c])
    held[: idx[0]] = True
    held[idx[-1] + 1:] = True
    held &= ~keep
    return out, held


def ranges_status(status: np.ndarray, first: int, resolved: list[tuple[int, int, str]]) -> np.ndarray:
    """Per frame: the identity status name used in the export."""
    out = np.full(len(status), "blocked", object)
    for code, name in STATUS_NAMES.items():
        out[status == code] = name
    for a, b, method in resolved:
        sl = slice(max(0, a - first), max(0, b - first + 1))
        out[sl] = np.where(status[sl] == S.RESOLVED, f"resolved_{method}", out[sl])
    return out


def blocker_ranges(bad: np.ndarray, first: int, fps: float, limit: int = 30) -> list[str]:
    return [f"{first + a}-{first + b - 1} ({(first + a) / fps:.1f}-{(first + b - 1) / fps:.1f} s)"
            for a, b in S.runs_of(bad)[:limit]]


MIN_START_S = 60.0   # medaka-3d docs/decisions/2026-11-27-analysis-start-60s.md: max(60 s, reviewer's start)


def build(package: Path, ledger: Path, allow_incomplete: bool = False,
          min_start_s: float = MIN_START_S) -> tuple[pd.DataFrame, dict]:
    manifest = json.loads((package / "review_manifest.json").read_text(encoding="utf-8"))
    fps = float(manifest["fps"])
    with np.load(package / "review_data.npz") as z:
        frames = z["frames"].astype(int)
        fish_ids = [str(f) for f in z["fish_ids"]]
        node_names = [str(s) for s in z["node_names"]]
        xyz = z["xyz"].astype(float)
        nodes = z["nodes3d_filled"].astype(float)
        source = z["node_source"].astype(np.int8)
        interp = z["is_interpolated"].astype(bool)
        present = z["view_present"] if "view_present" in z.files else np.isfinite(z["kp2d"]).all(-1).any(-1)
    first, n = int(frames[0]), len(frames)
    if not np.array_equal(frames, np.arange(first, first + n)):
        raise SystemExit("package frames are not contiguous")
    events = read_csv(ledger / "human_events.csv", EVENT_COLUMNS)
    coverage = read_csv(ledger / "coverage.csv", COVERAGE_COLUMNS)
    summary_path = ledger / "id_pass_summary.json"
    saved = json.loads(summary_path.read_text(encoding="utf-8")).get("params", {}) if summary_path.is_file() else {}
    params = S.SegmentParams(**{k: v for k, v in saved.items() if k in S.SegmentParams.__dataclass_fields__})
    reviewer_start = analysis_start(events)
    if reviewer_start is None:
        raise SystemExit("the ledger has no analysis start (S)")
    start = max(int(reviewer_start), first + int(round(min_start_s * fps)))
    dmap = S.danger_map(xyz, present, interp, fps, params)
    resolved = S.resolved_ranges(events)
    status = S.frame_status(first, n, start, dmap["danger"], dmap["runs"], watched_intervals(coverage),
                            [f for f, _a, _b in swap_list(events, fish_ids)], S.manual_ranges(events), fps,
                            resolved=resolved)
    names = names_from_events(events, fish_ids, frames)
    analysed = status != S.NOT_ANALYSED
    full_names = (np.sort(names, axis=1) == np.arange(3)).all(axis=1)
    usable = np.isin(status, S.USABLE_CODES) & full_names
    blocked = analysed & ~usable
    report = {"analysed_frames": int(analysed.sum()), "blocked_frames": int(blocked.sum()),
              "unwatched_frames": int((status == S.UNWATCHED).sum()),
              "unusable_frames": int((status == S.UNUSABLE).sum()),
              "frames_without_three_names": int((analysed & ~full_names).sum()),
              "blocked_ranges": blocker_ranges(blocked, first, fps)}
    if blocked.any() and not allow_incomplete:
        raise SystemExit("not complete, nothing written:\n" + json.dumps(report, indent=1))
    rows_t = np.flatnonzero(analysed)
    bridge = np.zeros(n, bool)
    for a, b, method in resolved:
        if method == "interp":
            bridge[max(0, a - first): max(0, b - first + 1)] = True
    id_status = ranges_status(status, first, resolved)
    x_marked = range_mask(events, "danger", first, n)
    pose = np.zeros((n, len(fish_ids)), bool)
    for a, b, fish in S.pose_ranges(events):
        cols = range(len(fish_ids)) if "*" in fish else [fish_ids.index(f) for f in fish if f in fish_ids]
        for k in cols:
            pose[max(0, a - first): max(0, b - first + 1), k] = True
    parts, counts = [], {}
    t_all = np.arange(n)
    for li, label in enumerate(LABELS):
        k_of = np.argmax(names == li, axis=1)                  # track carrying this fish per frame
        has = (names == li).any(axis=1)
        k_of = np.where(has, k_of, 0)
        c = xyz[t_all, k_of]
        nd = nodes[t_all, k_of]                                # (n, nodes, 3)
        src = source[t_all, k_of].copy()
        pkg_interp = interp[t_all, k_of]
        flat = np.concatenate([c, nd.reshape(n, -1)], axis=1)
        finite = np.isfinite(flat).all(axis=1)
        keep = finite & ~bridge & has
        filled, held = fill_linear(flat, keep)
        pos_src = np.where(pkg_interp, PACKAGE_INTERP, OBSERVED)
        pos_src = np.where(~finite | ~has, FILLED, pos_src)
        pos_src = np.where(bridge, BRIDGED, pos_src)
        pos_src = np.where(held, HELD, pos_src)
        src[pos_src >= BRIDGED] = -1
        c, nd = filled[:, :3], filled[:, 3:].reshape(nd.shape)
        d = {"frame": frames[rows_t], "time_s": np.round(frames[rows_t] / fps, 4), "label": label,
             "package_id": np.array(fish_ids)[k_of[rows_t]], "X": c[rows_t, 0], "Y": c[rows_t, 1], "Z": c[rows_t, 2]}
        for j, node in enumerate(node_names):
            for a, axis in enumerate("XYZ"):
                d[f"{node}_{axis}"] = nd[rows_t, j, a]
            d[f"{node}_source"] = src[rows_t, j]
        d.update({"position_source": pos_src[rows_t],
                  "position_source_name": np.array(SOURCE_NAMES)[pos_src[rows_t]],
                  "identity_status": id_status[rows_t], "identity_ok": usable[rows_t],
                  "pose_bad": pose[rows_t, k_of[rows_t]], "x_marked": x_marked[rows_t]})
        parts.append(pd.DataFrame(d))
        counts[label] = {name: int((pos_src[rows_t] == i).sum()) for i, name in enumerate(SOURCE_NAMES)}
    table = pd.concat(parts, ignore_index=True).sort_values(["frame", "label"], kind="stable").reset_index(drop=True)
    pos_cols = ["X", "Y", "Z"] + [f"{nd}_{a}" for nd in node_names for a in "XYZ"]
    per_frame = table.groupby("frame")["label"].agg(lambda s: tuple(sorted(s)))
    checks = {"rows": int(len(table)), "rows_expected": 3 * int(len(rows_t)),
              "frames_consecutive": bool(np.array_equal(np.unique(table.frame), frames[rows_t])),
              "nan_positions": int(table[pos_cols].isna().to_numpy().sum()),
              "every_frame_F_M1_M2_once": bool((per_frame == tuple(sorted(LABELS))).all()),
              "complete": not bool(blocked.any())}
    record = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "tool": "scripts.review.export_verified",
              "package": str(package), "ledger": str(ledger), "fps": fps, "analysis_start_frame": int(start),
              "reviewer_start_frame": int(reviewer_start), "min_start_s": min_start_s,
              "segment_params": params.__dict__, "interpolation": "linear in time per fish and coordinate, "
              "between the nearest kept frames; nearest value held at the recording edges",
              "position_source_codes": dict(enumerate(SOURCE_NAMES)), "position_source_counts": counts,
              "identity_status_counts": {k: int(v) for k, v in
                                         pd.Series(id_status[rows_t]).value_counts().items()},
              "resolved_ranges": {m: sum(1 for *_r, v in resolved if v == m) for m in S.RESOLVE_METHODS},
              "completeness": report, "checks": checks,
              "inputs": {"review_data": {"path": str(package / "review_data.npz"),
                                         "sha256": sha256(package / "review_data.npz")},
                         **{name: {"path": str(ledger / name), "sha256": sha256(ledger / name)}
                            for name in ("human_events.csv", "coverage.csv")}}}
    return table, record


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("package", type=Path, help="<review_root>/<exp>/<package>")
    ap.add_argument("--ledger-dir", type=Path, default=None, help="default <package>/id_verified")
    ap.add_argument("--min-start-s", type=float, default=MIN_START_S,
                    help="analysis starts at max(this, the reviewer's S); 60 s by the 2026-11-27 decision")
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="write even with blocked frames (identity_ok False there); for inspection only")
    args = ap.parse_args(argv)
    ledger = args.ledger_dir or args.package / "id_verified"
    if not (ledger / "human_events.csv").is_file():
        raise SystemExit(f"no ledger in {ledger}; start one with python -m scripts.review.id_correct init")
    table, record = build(args.package, ledger, args.allow_incomplete, args.min_start_s)
    out_dir = args.package / "exports" / ledger.name
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / ("verified_3d.csv.gz" if record["checks"]["complete"] else "verified_3d_INCOMPLETE.csv.gz")
    table.to_csv(out, index=False, float_format="%.3f")
    record["output"] = {"path": str(out), "sha256": sha256(out)}
    (out_dir / out.name.replace(".csv.gz", ".json")).write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(json.dumps({"checks": record["checks"], "position_source_counts": record["position_source_counts"],
                      "identity_status_counts": record["identity_status_counts"]}, indent=1))
    print(f"wrote {out}")
    return 0 if record["checks"]["complete"] else 3


if __name__ == "__main__":
    sys.exit(main())
