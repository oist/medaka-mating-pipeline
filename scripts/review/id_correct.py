"""Correction pass after an ID-pass: resolve the frames the ID-pass left unusable, check names against appearance.

The ID-pass (``id_pass_gui``) ends with usable segments; the rest (danger runs holding an identity
change, X ranges) is unusable, and the human names were never compared with the appearance model.
The correction pass works on a **copy** of the ID-pass ledger, ``<package>/id_verified/`` (the human
ID-pass in ``id_pass/`` is never written again)::

    python -m scripts.review.id_correct init <package>                  # copy id_pass -> id_verified
    python -m scripts.review.id_pass_gui <package> --ledger-dir <package>/id_verified ^
        --appearance <package>/appearance/<run>                          # see appearance_evidence
    python -m scripts.review.export_verified <package>                   # complete named 3D, no gaps

In the GUI every unusable range, unwatched stretch and appearance disagreement is an *issue* (N /
Shift+N). Each is resolved as a range (``resolved`` events, value = method):

* ``checked`` (V ... V) - the names shown were checked frame by frame and are right; positions kept;
* ``interp`` (I ... I) - the names on both sides are right, the positions inside are not trusted: the
  export bridges every fish across the range by interpolation (flagged per row);
* ``appearance`` (A) - over an appearance disagreement the names are taken from the appearance model:
  a swap at the closest approach where the disagreement starts and the inverse swap where it ends,
  so names outside it do not change. The swap frames lie in contacts, which then show as unusable
  until checked (V) or bridged (I).

This module holds the computations; the keys are in ``id_pass_gui``.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.review import id_segments as S

LABELS = ("F", "M1", "M2")
PERMS = list(itertools.permutations(range(3)))            # label index per package track
VERIFIED_FOLDER = "id_verified"
SOURCE_FOLDER = "id_pass"
BIN_S = 0.25            # appearance timeline bins
MIN_DISAGREE_S = 0.5    # shorter appearance disagreements are not issues
MIN_VOTES = 2           # crop observations a track needs in a bin to have a majority name
MAX_SNAP_S = 10.0       # a switch is looked for at most this far outside a disagreement run
MIN_START_S = 60.0      # medaka-3d decision 2026-11-27: analyses start at max(60 s, the reviewer's start)
COPIED = ("human_events.csv", "coverage.csv", "session_log.csv", "human_events_removed.csv", "id_pass_clock.json",
          "id_pass_summary.json")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def init_ledger(package: Path, source: str = SOURCE_FOLDER, dest: str = VERIFIED_FOLDER) -> Path:
    """Copy the ID-pass ledger to the correction folder; refuses to overwrite one."""
    src, out = Path(package) / source, Path(package) / dest
    if out.exists():
        raise SystemExit(f"{out} exists; it may hold correction marks")
    if not (src / "human_events.csv").is_file():
        raise SystemExit(f"no ID-pass ledger in {src}")
    out.mkdir(parents=True)
    copied = {}
    for name in COPIED:
        if (src / name).is_file():
            shutil.copy2(src / name, out / name)
            copied[name] = sha256(out / name)
    (out / "origin.json").write_text(json.dumps({
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "tool": "scripts.review.id_correct init",
        "copied_from": str(src), "sha256": copied}, indent=1), encoding="utf-8")
    return out


# --------------------------------------------------------------------------- appearance
@dataclass
class Appearance:
    """``appearance_evidence`` output: per frame and package track, log-posterior of F/M1/M2."""

    folder: Path
    logp: np.ndarray          # (n, pid, label) float, NaN without a crop
    n_views: np.ndarray       # (n, pid)
    cand_label: np.ndarray    # (n, pid) candidate's names
    crop_row: np.ndarray      # (view, n, pid)
    crop_part: np.ndarray     # (view, n, pid)
    gallery: np.ndarray       # (label, view, k, 64, 64, 3) RGB? see record
    record: dict

    @classmethod
    def load(cls, folder: Path) -> "Appearance":
        folder = Path(folder)
        if folder.suffix == ".npz":
            folder = folder.parent
        with np.load(folder / "evidence.npz") as z:
            d = {k: z[k] for k in z.files}
        record = json.loads((folder / "evidence.json").read_text(encoding="utf-8"))
        return cls(folder, d["logp"].astype(np.float32), d["n_views"], d["cand_label"], d["crop_row"],
                   d["crop_part"], d["gallery"], record)

    @property
    def run_name(self) -> str:
        return Path(self.record["run"]).name

    def window(self, a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
        """Summed log-posterior ``(pid, label)`` and crop observations per track over frames ``[a, b)``."""
        lp = self.logp[max(0, a):max(0, b)]
        return np.nansum(lp, axis=0), np.isfinite(lp[:, :, 0]).sum(axis=0)

    def mean_posterior(self, a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
        """Mean per-observation posterior ``(pid, label)`` over ``[a, b)`` and the observation counts."""
        lp = self.logp[max(0, a):max(0, b)].astype(float)
        ok = np.isfinite(lp[:, :, 0])
        lp = np.where(ok[:, :, None], lp, 0.0)
        p = np.exp(lp - lp.max(axis=2, keepdims=True))
        p /= p.sum(axis=2, keepdims=True)
        p[~ok] = 0.0
        n = ok.sum(axis=0)
        return p.sum(axis=0) / np.maximum(n, 1)[:, None], n


def perm_scores(logp_sum: np.ndarray) -> np.ndarray:
    """``(..., 6)`` summed log-posterior of every naming of the three tracks."""
    return np.stack([sum(logp_sum[..., k, perm[k]] for k in range(3)) for perm in PERMS], axis=-1)


def perm_index(labels) -> int:
    t = tuple(int(x) for x in labels)
    return PERMS.index(t) if t in PERMS else -1


def appearance_bins(app: Appearance, first: int, fps: float) -> dict:
    """Per ``BIN_S`` bin and package track, the votes of the crop observations: each observation (one
    frame, all views summed) votes for its most likely name. ``votes`` (bins, pid, label), ``major``
    (bins, pid) the majority name (-1 with fewer than ``MIN_VOTES`` votes), ``start`` frame of each bin."""
    n = app.logp.shape[0]
    step = max(1, int(round(BIN_S * fps)))
    starts = np.arange(0, n, step)
    ok = np.isfinite(app.logp[:, :, 0])
    arg = np.argmax(np.where(ok[:, :, None], app.logp, -np.inf), axis=2)
    onehot = (arg[:, :, None] == np.arange(3)) & ok[:, :, None]
    votes = np.add.reduceat(onehot.astype(np.int32), starts, axis=0)
    total = votes.sum(axis=2)
    major = np.where(total >= MIN_VOTES, votes.argmax(axis=2), -1).astype(np.int8)
    return {"start": starts + first, "step": step, "votes": votes, "major": major}


def agreement_codes(bins: dict, ledger_label: np.ndarray, first: int) -> np.ndarray:
    """Per bin: 0 no evidence, 1 appearance agrees with the ledger's names, 2 disagrees.

    A bin disagrees when at least two tracks with votes have a majority name other than the
    ledger's (a naming error moves at least two names). It agrees when at least two tracks have votes
    and none deviates. Everything else says nothing (code 0): one deviating track alone, or votes on one
    track only (that track can be right while the other two are exchanged). Bins saying nothing keep a
    disagreement run open but never start one.
    """
    mid = np.minimum(bins["start"] - first + bins["step"] // 2, len(ledger_label) - 1)
    led = ledger_label[mid]
    major = bins["major"]
    seen = major >= 0
    wrong = seen & (major != led)
    n_wrong = wrong.sum(axis=1)
    code = np.where(n_wrong >= 2, 2, np.where((n_wrong == 0) & (seen.sum(axis=1) >= 2), 1, 0))
    code[(led < 0).any(axis=1)] = 0
    return code.astype(np.int8)


def run_names(bins: dict, k: int, j: int, ledger_label: tuple[int, ...]) -> tuple[int, ...]:
    """Appearance names of the three tracks over bins ``k..j``: each track's majority vote; a track
    without votes takes the one name left, else keeps the ledger's."""
    votes = bins["votes"][k:j + 1].sum(axis=0)
    names = [int(v.argmax()) if v.sum() >= MIN_VOTES else -1 for v in votes]
    known = [x for x in names if x >= 0]
    if len(set(known)) != len(known):                 # two tracks vote for one name: keep the stronger
        for x in set(known):
            ks = [i for i in range(3) if names[i] == x]
            if len(ks) > 1:
                keep = max(ks, key=lambda i: votes[i, x])
                for i in ks:
                    if i != keep:
                        names[i] = -1
    if names.count(-1) == 1:
        names[names.index(-1)] = ({0, 1, 2} - set(names)).pop()
    if -1 in names:
        return tuple(ledger_label)
    return tuple(names)


def disagreement_runs(bins: dict, codes: np.ndarray, fps: float, ledger_label: np.ndarray, first: int,
                      min_s: float = MIN_DISAGREE_S) -> list[dict]:
    """Runs of disagreeing bins (bins without evidence inside a run keep it open), at least ``min_s`` long,
    with the appearance names over the run (``perm``: label per track)."""
    out = []
    dis = codes == 2
    k, nb = 0, len(codes)
    while k < nb:
        if not dis[k]:
            k += 1
            continue
        j = k
        while j + 1 < nb and codes[j + 1] != 1:
            j += 1
        while not dis[j]:
            j -= 1
        a = int(bins["start"][k])
        b = int(bins["start"][j] + bins["step"] - 1)
        if (b - a + 1) / fps >= min_s:
            led = tuple(int(x) for x in ledger_label[a - first])
            perm = run_names(bins, k, j, led)
            if perm != led:
                # Where the evidence flips: from the end of the last agreeing bin before the run to the end
                # of its first bin, and from the start of its last bin to the start of the next agreeing bin.
                agree = np.flatnonzero(codes == 1)
                before, after = agree[agree < k], agree[agree > j]
                step, cap = bins["step"], int(MAX_SNAP_S * fps)
                in_lo = int(bins["start"][before[-1]] + step) if len(before) else a - cap
                out_hi = int(bins["start"][after[0]]) if len(after) else b + cap
                out.append({"start": a, "end": b, "perm": perm,
                            "switch_in": (max(in_lo, a - cap), a + step - 1),
                            "switch_out": (b - step + 1, min(out_hi, b + cap))})
        k = j + 1
    return out


# --------------------------------------------------------------------------- swaps
def transpositions(current: tuple[int, ...], target: tuple[int, ...]) -> list[tuple[int, int]]:
    """Track pairs whose exchange, in order, turns the names ``current`` (label per track) into ``target``."""
    cur, out = list(current), []
    while cur != list(target):
        i = next(k for k in range(len(cur)) if cur[k] != target[k])
        j = next(k for k in range(len(cur)) if cur[k] == target[i])
        out.append((min(i, j), max(i, j)))
        cur[i], cur[j] = cur[j], cur[i]
    return out


def closest_approach(xyz: np.ndarray, tracks: list[int], lo: int, hi: int) -> int:
    """Index in ``[lo, hi]`` where the given tracks are closest together (sum over their pairs)."""
    lo, hi = max(0, lo), min(len(xyz) - 1, hi)
    if hi <= lo or len(tracks) < 2:
        return lo
    seg = xyz[lo:hi + 1].astype(float)
    d = sum(np.linalg.norm(seg[:, a] - seg[:, b], axis=1) for a, b in itertools.combinations(tracks, 2))
    if not np.isfinite(d).any():
        return lo
    return lo + int(np.nanargmin(d))


def appearance_plan(run: dict, ledger_label: np.ndarray, xyz: np.ndarray, first: int, fps: float) -> dict:
    """Swaps that give the ledger the appearance names over ``run`` and restore them after it.

    Each switch goes to the closest approach of the tracks involved inside the run's ``switch_in`` /
    ``switch_out`` window, where the appearance evidence flips (``disagreement_runs``).
    """
    a, b = run["start"] - first, run["end"] - first
    current = tuple(int(x) for x in ledger_label[a])
    target = tuple(run["perm"])
    pairs = transpositions(current, target)
    tracks = sorted({k for p in pairs for k in p})
    if not pairs:
        return {"pairs": [], "back": [], "start": run["start"], "end": run["end"], "tracks": []}
    # A swap inserted at frame f renames the fish on its two tracks from f on (whatever tracks they take
    # later), so the start swaps rename by ``current -> target`` and the end swaps undo that renaming.
    # The snap may not cross a ledger name change, which would change ``current`` or the names after.
    lo = closest_approach(xyz, tracks, run["switch_in"][0] - first, run["switch_in"][1] - first)
    if (ledger_label[min(lo, a):max(lo, a) + 1] != ledger_label[a]).any():
        lo = a
    hi = closest_approach(xyz, tracks, run["switch_out"][0] - first, run["switch_out"][1] - first) + 1
    hi = min(max(hi, lo + 1), len(ledger_label) - 1)
    if (ledger_label[min(hi, b + 1):max(hi, b + 1) + 1] != ledger_label[min(b + 1, len(ledger_label) - 1)]).any():
        hi = min(b + 1, len(ledger_label) - 1)
    after = tuple(int(x) for x in ledger_label[hi])
    dist = {f"{p}": float(np.linalg.norm(xyz[lo, p[0]] - xyz[lo, p[1]])) for p in pairs}
    return {"pairs": pairs, "back": transpositions(target_after(after, current, target), after),
            "start": lo + first, "end": hi + first, "tracks": tracks, "distance_mm_at_start": dist}


def target_after(after: tuple[int, ...], current: tuple[int, ...], target: tuple[int, ...]) -> tuple[int, ...]:
    """Names right after the end once the start swaps are in: the same relabelling applied to ``after``."""
    relabel = {current[k]: target[k] for k in range(len(current))}
    return tuple(relabel[x] if x in relabel else x for x in after)


# --------------------------------------------------------------------------- issues
def display_codes(bins: dict, codes: np.ndarray, status: np.ndarray, first: int) -> np.ndarray:
    """Agreement codes for drawing: 0 nothing, 1 agrees, 2 disagrees inside a discarded (unusable) or
    unanalysed bin - a hint only, 3 disagrees where the ID-pass kept the frames or they were resolved."""
    mid = np.minimum(bins["start"] - first + bins["step"] // 2, len(status) - 1)
    kept = np.isin(status[mid], S.USABLE_CODES)
    out = codes.astype(np.int8).copy()
    out[(codes == 2) & kept] = 3
    return out


def issue_list(status: np.ndarray, first: int, disagreements: list[dict], min_frame: int = 0) -> list[dict]:
    """Every stretch still to resolve, in frame order: unusable, unwatched, appearance disagreement.

    An appearance disagreement is an issue only where it touches frames the ID-pass kept (watched,
    usable, not yet resolved): there it questions names the reviewer accepted. Inside frames the
    ID-pass discarded the names are unreliable by the reviewer's own judgement; a disagreement there
    is only a hint for rescuing them, and the discarded range is already an ``unusable`` issue.
    Stretches ending before ``min_frame`` (the 60-s analysis start) are not issues.
    """
    out = []
    for code, kind in ((S.UNUSABLE, "unusable"), (S.UNWATCHED, "unwatched")):
        for a, b in S.runs_of(status == code):
            out.append({"kind": kind, "start": first + int(a), "end": first + int(b) - 1})
    for r in disagreements:
        seg = status[r["start"] - first:r["end"] - first + 1]
        if np.isin(seg, (S.WATCHED_SAFE, S.WATCHED_DANGER)).any():
            out.append({"kind": "appearance", **r})
    return sorted((r for r in out if r["end"] >= min_frame), key=lambda r: (r["start"], r["kind"]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init", help="copy <package>/id_pass to <package>/id_verified")
    p.add_argument("package", type=Path)
    p.add_argument("--source", default=SOURCE_FOLDER)
    p.add_argument("--dest", default=VERIFIED_FOLDER)
    args = ap.parse_args(argv)
    if args.cmd == "init":
        print(f"wrote {init_ledger(args.package, args.source, args.dest)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
