"""Seed an ID-pass ledger with the names of an appearance-identity run, for review in ``id_pass_gui``.

``python -m scripts.review.appearance_pass <package> --tracks <run>/evaluation/identity_tracks_S.npz``

The appearance run (Registration 4, ``identity_tracks_{S,G}.npz``) names chain identities, not the
package's ``ID_1..ID_3``. Each package id is matched per frame to the identity at the same 3D position
(mutual nearest within ``--match-mm``). The run's three codes are arbitrary; they get the names
F/M1/M2 of the human ID-pass on its first usable segment after the start (the permutation agreeing
most there). That is the only thing read from the ID-pass; the naming afterwards is the run's own.

Written to ``<package>/appearance_pass_<candidate>__<run>/`` (never to ``id_pass/``), in the ID-pass ledger
format, every row with session ``seed-appearance-<candidate>``:

* ``analysis_start`` and ``label`` events at the first fully named frame at or after the start
  (``--start-s``, default 60 s, or the ID-pass start if later);
* a ``swap`` event wherever the run's naming of the package ids changes (a three-way change as two
  swaps at the same frame);
* a ``danger`` (X, unusable) range over every stretch where the run names not all three fish and the
  naming differs on its two sides - the run does not say there who is who.

Nothing is marked watched: open it with ``id_pass_gui --ledger-dir`` and watch it like an ID-pass; X
marks wrong ranges, 4/5/6 corrects names. ``seed.json`` records the inputs (SHA-256), the alignment
and the counts. Refuses to overwrite an existing ledger folder.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.review.ledger import COVERAGE_COLUMNS, EVENT_COLUMNS, SESSION_COLUMNS

LABELS = ("F", "M1", "M2")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def match_codes(pkg_xyz: np.ndarray, id_xyz: np.ndarray, max_mm: float) -> np.ndarray:
    """``(n, 3)`` appearance code of each package id (-1: none), by mutual nearest 3D position."""
    d = np.linalg.norm(pkg_xyz[:, :, None, :] - id_xyz[:, None, :, :], axis=3)  # (n, pid, code)
    d = np.where(np.isfinite(d), d, np.inf)
    best = np.argmin(d, axis=2)
    best_d = np.take_along_axis(d, best[:, :, None], axis=2)[:, :, 0]
    code = np.where(best_d <= max_mm, best, -1).astype(np.int8)
    for f in np.flatnonzero((code >= 0).sum(axis=1) >= 2):
        c = code[f]
        vals, counts = np.unique(c[c >= 0], return_counts=True)
        for v in vals[counts > 1]:
            code[f, c == v] = -1
    return code


def id_pass_labels(id_pass: Path, n: int, fish_ids: list[str]) -> tuple[np.ndarray, int]:
    """Per-frame label index of each package id from ``id_segments.csv`` (-1 outside segments)."""
    seg = pd.read_csv(id_pass / "id_segments.csv")
    lab = np.full((n, len(fish_ids)), -1, np.int8)
    for r in seg.itertuples():
        for part in str(r.names).split():
            name, pid = part.split("=")
            lab[int(r.start): int(r.end) + 1, fish_ids.index(pid)] = LABELS.index(name)
    summary = json.loads((id_pass / "id_pass_summary.json").read_text(encoding="utf-8"))
    return lab, int(summary["analysis_start"])


def align(code: np.ndarray, ref: np.ndarray, start: int) -> tuple[dict[int, int], dict]:
    """code -> label index, chosen on the first ID-pass segment, after ``start``, in which the run
    names all three package ids; only frames named by both count."""
    both = (ref >= 0).all(axis=1) & (code >= 0).all(axis=1)
    both[:start] = False
    covered = (ref >= 0).all(axis=1)
    idx = np.flatnonzero(both)
    if idx.size == 0:
        raise SystemExit("the run and the ID-pass name all three fish on no common frame")
    lo = hi = int(idx[0])
    while lo > 0 and covered[lo - 1]:
        lo -= 1
    while hi + 1 < len(covered) and covered[hi + 1]:
        hi += 1
    window = np.zeros(len(covered), bool)
    window[lo: hi + 1] = True
    window &= both
    best, best_agree = None, -1
    for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        mapped = np.array(perm, np.int8)[code[window]]
        agree = int((mapped == ref[window]).sum())
        if agree > best_agree:
            best, best_agree = perm, agree
    return {c: best[c] for c in range(3)}, {
        "segment_frames": [lo, hi],
        "frames_named_by_both": int(window.sum()),
        "permutation_code_to_label": {f"id{c}": LABELS[best[c]] for c in range(3)},
        "agreement_in_window": round(best_agree / max(3 * int(window.sum()), 1), 4),
    }


def seed_events(label: np.ndarray, start: int, fish_ids: list[str], session: str) -> tuple[pd.DataFrame, dict]:
    """Ledger rows from the per-frame label index of each package id (-1 = not named)."""
    full = (label >= 0).all(axis=1) & (np.sort(label, axis=1) == np.arange(3)).all(axis=1)
    full[:start] = False
    idx = np.flatnonzero(full)
    if idx.size == 0:
        raise SystemExit("the run names all three fish nowhere after the start")
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    rows = []

    def add(kind, fish, frame, value, frame_end=""):
        rows.append({"event_id": uuid.uuid4().hex[:10], "group": uuid.uuid4().hex[:8], "kind": kind,
                     "fish": fish, "frame": int(frame), "frame_end": frame_end, "frame_marked": int(frame),
                     "value": value, "risk_id": "", "session": session, "created": now, "note": "seed"})

    first = int(idx[0])
    add("analysis_start", "*", first, "1")
    cur = [int(x) for x in label[first]]
    for k, pid in enumerate(fish_ids):
        add("label", pid, first, LABELS[cur[k]])
    labs = label[idx]
    changes = np.flatnonzero((labs[1:] != labs[:-1]).any(axis=1)) + 1
    swaps = gaps = 0
    for c in changes:
        f, before = int(idx[c]), int(idx[c - 1])
        target = [int(x) for x in label[f]]
        if f - before > 1:  # the run names nobody in between: who is who there is not known
            add("danger", "*", before + 1, "1", frame_end=f - 1)
            gaps += 1
        while cur != target:
            i = next(k for k in range(3) if cur[k] != target[k])
            j = next(k for k in range(3) if cur[k] == target[i])
            add("swap", f"{fish_ids[min(i, j)]}|{fish_ids[max(i, j)]}", f, "1")
            cur[i], cur[j] = cur[j], cur[i]
            swaps += 1
    return pd.DataFrame(rows, columns=EVENT_COLUMNS), {
        "first_named_frame": first, "name_changes": int(changes.size), "swap_events": swaps,
        "unnamed_changes_marked_x": gaps,
        "fully_named_fraction_after_start": round(float(full[start:].mean()), 4)}


def per_frame_labels(code: np.ndarray, mapping: dict[int, int]) -> np.ndarray:
    lut = np.array([mapping[0], mapping[1], mapping[2]], np.int8)
    return np.where(code >= 0, lut[np.clip(code, 0, 2)], -1).astype(np.int8)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("package", type=Path, help="<review_root>/<exp>/<package>")
    ap.add_argument("--tracks", type=Path, required=True, help="<run>/evaluation/identity_tracks_<S|G>.npz")
    ap.add_argument("--start-s", type=float, default=60.0)
    ap.add_argument("--match-mm", type=float, default=1.0)
    args = ap.parse_args(argv)
    cand = args.tracks.stem.rsplit("_", 1)[-1]
    run_name = args.tracks.parent.parent.name
    out = args.package / f"appearance_pass_{cand}__{run_name}"
    if out.exists():
        raise SystemExit(f"{out} exists; remove or rename it first (it may hold review marks)")
    manifest = json.loads((args.package / "review_manifest.json").read_text(encoding="utf-8"))
    fps = float(manifest["fps"])
    with np.load(args.package / "review_data.npz") as z:
        fish_ids = [str(f) for f in z["fish_ids"]]
        pkg_xyz = z["xyz"].astype(float)
    with np.load(args.tracks) as z:
        id_xyz = z["xyz_by_identity"].astype(float)
    if id_xyz.shape[0] != pkg_xyz.shape[0]:
        raise SystemExit(f"frames differ: package {pkg_xyz.shape[0]}, run {id_xyz.shape[0]}")
    n = pkg_xyz.shape[0]
    code = match_codes(pkg_xyz, id_xyz, args.match_mm)
    ref, review_start = id_pass_labels(args.package / "id_pass", n, fish_ids)
    start = max(int(round(args.start_s * fps)), review_start)
    mapping, alignment = align(code, ref, start)
    label = per_frame_labels(code, mapping)
    events, counts = seed_events(label, start, fish_ids, f"seed-appearance-{cand}")
    out.mkdir(parents=True)
    events.to_csv(out / "human_events.csv", index=False)
    pd.DataFrame(columns=COVERAGE_COLUMNS).to_csv(out / "coverage.csv", index=False)
    pd.DataFrame(columns=SESSION_COLUMNS).to_csv(out / "session_log.csv", index=False)
    record = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "tool": "scripts.review.appearance_pass",
              "candidate": cand, "run": run_name, "start_frame": start, "start_s_setting": args.start_s, "fps": fps,
              "match_mm": args.match_mm,
              "inputs": {"identity_tracks": {"path": str(args.tracks), "sha256": sha256(args.tracks)},
                         "review_data": {"path": str(args.package / "review_data.npz"),
                                         "sha256": sha256(args.package / "review_data.npz")},
                         "id_segments (alignment only)": {
                             "path": str(args.package / "id_pass" / "id_segments.csv"),
                             "sha256": sha256(args.package / "id_pass" / "id_segments.csv")}},
              "package_ids_matched_fraction": round(float((code >= 0).mean()), 4),
              "alignment": alignment, **counts}
    (out / "seed.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(json.dumps({k: record[k] for k in ("candidate", "start_frame", "package_ids_matched_fraction",
                                             "alignment", "name_changes", "swap_events", "unnamed_changes_marked_x",
                                             "fully_named_fraction_after_start")}, indent=1))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
