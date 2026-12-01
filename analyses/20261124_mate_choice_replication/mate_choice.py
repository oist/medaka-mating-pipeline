"""Does the female associate with one male from the start, and is it the male she spawns with?

Replicates the K-1 association metric (time the female's pectoral node is within 30 mm
of each male, F/M1/M2 from the human ID-pass) on every recording of ``config.toml`` that
has a finished ID-pass, and adds what PRIOR_FINDINGS 1.1/1.8 asked for: a distance sweep,
a block-bootstrap interval, the time course in fixed bins, the spawn male from BORIS, and
a check that the ID-pass M1/M2 are the males BORIS calls m1/m2.

Only frames inside an ID-pass usable segment count (``id_pass/id_segments.csv``); the
naming F/M1/M2 is read per segment. Frames before the analysis start (config
``analysis_start_s``) are outside coverage and are
reported separately, never pooled into the headline numbers. Missing, unusable and
unwatched time stays in the denominators that are printed.

Usage (from the repository root)::

    .venv\\Scripts\\python.exe analyses/20261124_mate_choice_replication/mate_choice.py \\
        --review-root <folder with <recording>/<package>/id_pass> \\
        --boris-root <folder with the BORIS csv files> \\
        --out <work_dir>/analyses/mate_choice_replication

    # record input hashes of a recording whose ID-pass is finished (computes nothing):
    ... mate_choice.py --review-root ... --boris-root ... --pin 20260109_O_1_1_FCMC
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
# medaka-3d is a separate checkout (see analyses/medaka3d_checkout.py); REPO names it.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medaka3d_checkout import MEDAKA3D as REPO  # noqa: E402
from medaka3d_checkout import require_medaka3d_python  # noqa: E402

require_medaka3d_python()
sys.path.insert(0, str(REPO / "src"))

from medaka3d.cohort import ExperimentId  # noqa: E402
from medaka3d.provenance import provenance  # noqa: E402

ROLES = ("F", "M1", "M2")
LOCK = HERE / "inputs.lock.json"


# ------------------------------------------------------------------ inputs and pins
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def input_files(rec: str, rc: dict, review_root: Path, boris_root: Path) -> dict[str, Path]:
    pkg = review_root / rec / rc["package"]
    return {
        "id_segments": pkg / "id_pass" / "id_segments.csv",
        "id_pass_summary": pkg / "id_pass" / "id_pass_summary.json",
        "human_events": pkg / "id_pass" / "human_events.csv",
        "review_data": pkg / "review_data.npz",
        "proxy_manifest": review_root / rec / "proxy" / "proxy_manifest.json",
        "boris": boris_root / rc["boris"],
    }


def id_pass_state(files: dict[str, Path]) -> str:
    """``finished`` when the ID-pass export exists and says everything was watched."""
    if not files["id_segments"].is_file() or not files["id_pass_summary"].is_file():
        return "no ID-pass export"
    summary = json.loads(files["id_pass_summary"].read_text(encoding="utf-8"))
    if float(summary.get("watched_pct", 0.0)) < 99.0:
        return f"ID-pass open (watched {summary.get('watched_pct')}%)"
    return "finished"


def load_lock() -> dict:
    return json.loads(LOCK.read_text(encoding="utf-8")) if LOCK.is_file() else {}


def verify(rec: str, files: dict[str, Path], lock: dict) -> dict[str, str]:
    if rec not in lock:
        raise SystemExit(
            f"{rec}: no pin in {LOCK.name}; run with --pin {rec} after checking its ID-pass"
        )
    got = {}
    for key, path in files.items():
        want = lock[rec].get(key)
        if not path.is_file():
            raise SystemExit(f"{rec}: missing input {path}")
        have = sha256(path)
        if have != want:
            raise SystemExit(
                f"{rec}: {key} changed since it was pinned ({path}): {have} != {want}. "
                "A new input is a new run: pin it under a new run_id after a recorded comparison."
            )
        got[key] = have
    return got


# ------------------------------------------------------------------ BORIS
def load_boris(path: Path, fps: float) -> tuple[pd.DataFrame, float]:
    """Bouts (subject, behaviour, f0, f1, point) in recording frames, and the file's FPS."""
    d = pd.read_csv(path)
    file_fps = float(str(d["FPS"].iloc[0]).split("|")[0])
    if abs(file_fps - fps) > 1e-6:
        raise SystemExit(f"{path}: BORIS FPS {file_fps} differs from {fps}")
    d["beh"] = d["Behavior"].astype(str).str.lower().str.strip()
    d["subj"] = d["Subject"].astype(str).str.lower().str.strip()
    rows = []
    se = d[d["Behavior type"].isin(["START", "STOP"])]
    for (beh, subj), g in se.groupby(["beh", "subj"], sort=False):
        g = g.sort_values("Time", kind="stable")
        starts = g[g["Behavior type"] == "START"]["Time"].to_numpy(float)
        stops = g[g["Behavior type"] == "STOP"]["Time"].to_numpy(float)
        if len(starts) != len(stops):
            raise SystemExit(
                f"{path}: {beh}/{subj} has {len(starts)} START and {len(stops)} STOP rows"
            )
        for a, b in zip(starts, stops, strict=False):
            rows.append((subj, beh, round(a * fps), round(b * fps), False))
    for r in d[d["Behavior type"] == "POINT"].itertuples():
        f = round(float(r.Time) * fps)
        rows.append((r.subj, r.beh, f, f, True))
    out = pd.DataFrame(rows, columns=["subject", "behaviour", "f0", "f1", "point"])
    return out.sort_values("f0", kind="stable").reset_index(drop=True), file_fps


def spawn_and_male(bouts: pd.DataFrame) -> tuple[int | None, str, int | None]:
    """Spawn frame, the male BORIS names in the wrap that holds it, and that wrap's first frame."""
    sp = bouts[bouts.behaviour == "spawn"]
    if sp.empty:
        return None, "", None
    f = int(sp.f0.iloc[0])
    wraps = bouts[(bouts.behaviour == "wrap") & (bouts.f0 <= f) & (bouts.f1 >= f)]
    if wraps.empty:
        return f, "unresolved (no wrap holds the spawn)", None
    w = wraps.assign(dur=wraps.f1 - wraps.f0).sort_values("dur").iloc[-1]
    male = {"m1tf": "M1", "m2tf": "M2"}.get(w.subject, f"unresolved ({w.subject})")
    return f, male, int(w.f0)


# ------------------------------------------------------------------ ID-pass
def parse_names(text: str, fish_ids: list[str]) -> dict[str, int]:
    out = {}
    for tok in str(text).split():
        role, fid = tok.split("=")
        out[role] = fish_ids.index(fid)
    if sorted(out) != sorted(ROLES) or len(set(out.values())) != 3:
        raise SystemExit(f"segment names {text!r} do not name F, M1, M2 on three tracks")
    return out


def load_recording(files: dict[str, Path], fps: float, node: str) -> dict:
    manifest = json.loads(files["proxy_manifest"].read_text(encoding="utf-8"))
    src_fps = float(manifest["views"]["top_cam"]["source_fps"])
    if abs(src_fps - fps) > 1e-6:
        raise SystemExit(f"{files['proxy_manifest']}: source fps {src_fps} != {fps}")
    with np.load(files["review_data"]) as z:
        frames = np.asarray(z["frames"], np.int64)
        fish_ids = [str(x) for x in z["fish_ids"]]
        node_names = [str(x) for x in z["node_names"]]
        ni = node_names.index(node)
        pos = np.asarray(z["nodes3d_filled"][:, :, ni, :], np.float64)
        source = np.asarray(z["node_source"][:, :, ni])
    if not (np.diff(frames) == 1).all():
        raise SystemExit("review frames are not contiguous")
    first = int(frames[0])
    seg = pd.read_csv(files["id_segments"])
    T = len(frames)
    track = np.full((T, 3), -1, np.int64)  # track index of F, M1, M2 per frame (-1 = not usable)
    seg_id = np.full(T, -1, np.int64)
    for i, r in enumerate(seg.itertuples()):
        a, b = int(r.start) - first, int(r.end) - first + 1
        names = parse_names(r.names, fish_ids)
        for k, role in enumerate(ROLES):
            track[a:b, k] = names[role]
        seg_id[a:b] = i
    usable = (track >= 0).all(axis=1)
    idx = np.arange(T)
    p = np.full((T, 3, 3), np.nan)
    src = np.full((T, 3), -1, np.int64)
    p[usable] = pos[idx[usable][:, None], track[usable]]
    src[usable] = source[idx[usable][:, None], track[usable]]
    d1 = np.linalg.norm(p[:, 1] - p[:, 0], axis=1)
    d2 = np.linalg.norm(p[:, 2] - p[:, 0], axis=1)
    valid = usable & np.isfinite(d1) & np.isfinite(d2)
    summary = json.loads(files["id_pass_summary"].read_text(encoding="utf-8"))
    return {
        "frames": frames,
        "d1": d1,
        "d2": d2,
        "valid": valid,
        "usable": usable,
        "seg_id": seg_id,
        "measured": valid & (src == 0).all(axis=1),
        "fish_ids": fish_ids,
        "segments": seg,
        "analysis_start": int(summary["analysis_start"]),
        "summary": summary,
        "n_frames": T,
    }


# ------------------------------------------------------------------ metrics
def association(d1, d2, mask, thr):
    """Near-time (frames) with M1 and with M2, and M1's share; NaN share when neither is near."""
    n1 = int((mask & (d1 < thr)).sum())
    n2 = int((mask & (d2 < thr)).sum())
    share = n1 / (n1 + n2) if n1 + n2 else float("nan")
    return n1, n2, share


def block_bootstrap(d1, d2, mask, frames, thr, block, reps, rng):
    """95% interval of M1's share, resampling whole time blocks inside ``mask``."""
    sel = np.flatnonzero(mask)
    if sel.size == 0:
        return float("nan"), float("nan"), 0
    b = (frames[sel] - frames[sel][0]) // block
    uniq, inv = np.unique(b, return_inverse=True)
    a1 = np.bincount(inv, weights=(d1[sel] < thr).astype(float), minlength=len(uniq))
    a2 = np.bincount(inv, weights=(d2[sel] < thr).astype(float), minlength=len(uniq))
    pick = rng.integers(0, len(uniq), size=(reps, len(uniq)))
    s1, s2 = a1[pick].sum(1), a2[pick].sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = s1 / (s1 + s2)
    share = share[np.isfinite(share)]
    if share.size == 0:
        return float("nan"), float("nan"), len(uniq)
    lo, hi = np.percentile(share, [2.5, 97.5])
    return float(lo), float(hi), len(uniq)


def naming_check(rec: dict, bouts: pd.DataFrame, fps: float, cfg: dict) -> pd.DataFrame:
    """For each BORIS male->female bout: is the male BORIS names the nearer ID-pass male?"""
    first = int(rec["frames"][0])
    pad = round(cfg["naming_point_pad_s"] * fps)
    rows = []
    for r in bouts[bouts.subject.isin(["m1tf", "m2tf"])].itertuples():
        a, b = (r.f0 - pad, r.f1 + pad) if r.point else (r.f0, r.f1)
        a, b = max(a - first, 0), min(b - first + 1, rec["n_frames"])
        m = rec["valid"][a:b]
        n = int(m.sum())
        row = {
            "subject": r.subject,
            "behaviour": r.behaviour,
            "f0": r.f0,
            "f1": r.f1,
            "usable_frames": n,
        }
        if n >= cfg["naming_min_frames"]:
            e1, e2 = float(np.median(rec["d1"][a:b][m])), float(np.median(rec["d2"][a:b][m]))
            boris_male = "M1" if r.subject == "m1tf" else "M2"
            nearer = "M1" if e1 < e2 else "M2"
            row.update(
                median_d_F_M1=round(e1, 2),
                median_d_F_M2=round(e2, 2),
                nearer=nearer,
                agrees=bool(nearer == boris_male),
            )
        rows.append(row)
    return pd.DataFrame(
        rows,
        columns=[
            "subject",
            "behaviour",
            "f0",
            "f1",
            "usable_frames",
            "median_d_F_M1",
            "median_d_F_M2",
            "nearer",
            "agrees",
        ],
    )


def naming_verdict(check: pd.DataFrame, cfg: dict) -> tuple[str, float, int]:
    scored = check.dropna(subset=["agrees"])
    if scored.empty:
        return "no evidence (no scorable m1tf/m2tf bout)", float("nan"), 0
    share = float(scored.agrees.astype(bool).mean())
    if share >= cfg["naming_agree_min"]:
        verdict = "consistent"
    elif share <= cfg["naming_invert_max"]:
        verdict = "inverted"
    else:
        verdict = "ambiguous"
    return verdict, share, len(scored)


def boris_courtship_seconds(
    bouts: pd.DataFrame, fps: float, behaviours: list[str], stop: int | None
):
    out = {}
    for subj in ("m1tf", "m2tf"):
        b = bouts[(bouts.subject == subj) & bouts.behaviour.isin(behaviours) & ~bouts.point]
        f1 = b.f1.clip(upper=stop) if stop is not None else b.f1
        out[subj] = float(((f1 - b.f0).clip(lower=0)).sum() / fps)
    return out["m1tf"], out["m2tf"]


def analyse(name: str, rec: dict, bouts: pd.DataFrame, cfg: dict, rng):
    fps = cfg["fps"]
    frames, d1, d2, valid = rec["frames"], rec["d1"], rec["d2"], rec["valid"]
    t = frames / fps
    after_start = t >= cfg["analysis_start_s"]
    spawn_f, spawn_male, wrap0 = spawn_and_male(bouts)
    wraps = np.zeros(len(frames), bool)
    for r in bouts[(bouts.behaviour == "wrap") & ~bouts.point].itertuples():
        wraps[max(r.f0 - frames[0], 0) : max(r.f1 - frames[0] + 1, 0)] = True
    pre_spawn_end = wrap0 if wrap0 is not None else spawn_f
    windows = {
        "post_start": valid & after_start,
        "post_start_prespawn": valid
        & after_start
        & ~wraps
        & ((frames < pre_spawn_end) if pre_spawn_end is not None else np.ones(len(frames), bool)),
        "post_start_measured": rec["measured"] & after_start,
        "before_start": valid & ~after_start,
    }
    check = naming_check(rec, bouts, fps, cfg)
    verdict, agree_share, n_scored = naming_verdict(check, cfg)
    c1, c2 = boris_courtship_seconds(bouts, fps, cfg["courtship_behaviours"], None)
    pc1, pc2 = boris_courtship_seconds(bouts, fps, cfg["courtship_behaviours"], pre_spawn_end)
    exp = ExperimentId.parse(name)
    post_start_frames = int(after_start.sum())
    row = {
        "recording": name,
        "group": exp.group,
        "trial": exp.trial,
        "day": exp.day,
        "analysis_start_s": round(rec["analysis_start"] / fps, 1),
        "post_start_planned_s": round(post_start_frames / fps, 1),
        "post_start_valid_s": round(int(windows["post_start"].sum()) / fps, 1),
        "post_start_valid_pct": round(
            100 * int(windows["post_start"].sum()) / max(post_start_frames, 1), 2
        ),
        "post_start_measured_pct": round(
            100 * int(windows["post_start_measured"].sum()) / max(post_start_frames, 1), 2
        ),
        "id_segments": len(rec["segments"]),
        "id_usable_pct": rec["summary"].get("usable_pct"),
        "spawn_s": None if spawn_f is None else round(spawn_f / fps, 1),
        "spawn_male_boris": spawn_male,
        "naming_check": verdict,
        "naming_agree_share": None if not np.isfinite(agree_share) else round(agree_share, 3),
        "naming_bouts_scored": n_scored,
        "boris_courtship_m1_s": round(c1, 1),
        "boris_courtship_m2_s": round(c2, 1),
        "boris_courtship_m1_prespawn_s": round(pc1, 1),
        "boris_courtship_m2_prespawn_s": round(pc2, 1),
    }
    sweep = []
    block = round(cfg["bootstrap_block_s"] * fps)
    for wname, mask in windows.items():
        for thr in cfg["thresholds_mm"]:
            n1, n2, share = association(d1, d2, mask, thr)
            lo, hi, nb = block_bootstrap(
                d1, d2, mask, frames, thr, block, cfg["bootstrap_reps"], rng
            )
            nearer = float((d1[mask] < d2[mask]).mean()) if mask.any() else float("nan")
            sweep.append(
                {
                    "recording": name,
                    "window": wname,
                    "threshold_mm": thr,
                    "window_valid_s": round(mask.sum() / fps, 1),
                    "near_M1_s": round(n1 / fps, 1),
                    "near_M2_s": round(n2 / fps, 1),
                    "share_M1": round(share, 4) if np.isfinite(share) else None,
                    "ci_lo": round(lo, 4) if np.isfinite(lo) else None,
                    "ci_hi": round(hi, 4) if np.isfinite(hi) else None,
                    "blocks": nb,
                    "female_nearer_M1_frac": round(nearer, 4) if np.isfinite(nearer) else None,
                }
            )
    prim = next(
        s
        for s in sweep
        if s["window"] == "post_start" and s["threshold_mm"] == cfg["primary_threshold_mm"]
    )
    share = prim["share_M1"]
    preferred = "" if share is None else ("M1" if share > 0.5 else "M2")
    excludes_half = prim["ci_lo"] is not None and (prim["ci_lo"] > 0.5 or prim["ci_hi"] < 0.5)
    row.update(
        share_M1_30mm=share,
        ci_lo=prim["ci_lo"],
        ci_hi=prim["ci_hi"],
        preferred_male=preferred,
        ci_excludes_half=excludes_half,
        near_M1_s=prim["near_M1_s"],
        near_M2_s=prim["near_M2_s"],
    )
    if spawn_male in ("M1", "M2") and share is not None:
        row["preferred_is_spawn_male"] = bool(preferred == spawn_male)
        row["share_spawn_male_30mm"] = round(share if spawn_male == "M1" else 1 - share, 4)
    else:
        row["preferred_is_spawn_male"] = None
        row["share_spawn_male_30mm"] = None
    # fixed 3-min bins after the analysis start, plus the stretch before it as its own row
    bins = []
    thr = cfg["primary_threshold_mm"]
    edges = np.arange(cfg["analysis_start_s"], t[-1] + 1e-9, cfg["bin_s"])
    spans = [("before_start", rec["analysis_start"] / fps, cfg["analysis_start_s"])] + [
        (f"b{i:02d}", a, a + cfg["bin_s"])
        for i, a in enumerate(edges)
        if a + cfg["bin_s"] <= t[-1] + 1 / fps + 1e-9
    ]
    for label, a, b in spans:
        m = valid & (t >= a) & (t < b)
        n1, n2, s = association(d1, d2, m, thr)
        bins.append(
            {
                "recording": name,
                "bin": label,
                "t0_s": round(a, 1),
                "t1_s": round(b, 1),
                "valid_s": round(m.sum() / fps, 1),
                "planned_s": round(((t >= a) & (t < b)).sum() / fps, 1),
                "near_M1_s": round(n1 / fps, 1),
                "near_M2_s": round(n2 / fps, 1),
                "share_M1": round(s, 4) if np.isfinite(s) else None,
                "readable": bool((n1 + n2) / fps >= cfg["min_bin_near_s"]),
                "contains_spawn": bool(spawn_f is not None and a * fps <= spawn_f < b * fps),
            }
        )
    post = [
        b
        for b in bins
        if b["bin"] != "before_start" and b["readable"] and b["share_M1"] is not None
    ]
    if preferred and post:
        other = [b for b in post if (b["share_M1"] < 0.5) == (preferred == "M1")]
        row["bins_readable"] = len(post)
        row["bins_favouring_other"] = len(other)
        row["first_readable_bin_share_M1"] = post[0]["share_M1"]
        x = np.array([b["t0_s"] for b in post])
        y = np.array([b["share_M1"] for b in post])
        row["slope_share_M1_per_10min"] = (
            round(float(np.polyfit(x / 600.0, y, 1)[0]), 4) if len(post) > 2 else None
        )
    pb = []
    width = cfg["poster_duration_s"] / cfg["poster_bins"]
    for i in range(cfg["poster_bins"]):
        a, b = i * width, (i + 1) * width
        m = valid & (t >= a) & (t < b)
        n1, n2, s = association(d1, d2, m, thr)
        pb.append(
            {
                "recording": name,
                "bin": i,
                "t0_s": a,
                "t1_s": b,
                "valid_s": round(m.sum() / fps, 1),
                "near_M1_s": round(n1 / fps, 1),
                "near_M2_s": round(n2 / fps, 1),
                "share_M1": round(s, 4) if np.isfinite(s) else None,
            }
        )
    return row, sweep, bins, pd.DataFrame(pb), check


# ------------------------------------------------------------------ figures
def figures(
    per: pd.DataFrame, bins: pd.DataFrame, sweep: pd.DataFrame, trials: dict, out: Path, cfg: dict
) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = []
    have = [t for t, recs in trials.items() if any(r in set(per.recording) for r in recs)]
    fig, axes = plt.subplots(
        len(have), 1, figsize=(12, 2.6 * len(have)), squeeze=False, sharex=True
    )
    colours = ["#4C78A8", "#E45756", "#54A24B"]
    for ax, trial in zip(axes[:, 0], have, strict=False):
        for k, rec in enumerate(trials[trial]):
            if rec not in set(per.recording):
                continue
            b = bins[(bins.recording == rec)].copy()
            r = per[per.recording == rec].iloc[0]
            x = (b.t0_s + b.t1_s) / 2 / 60.0
            y = b.share_M1.astype(float).where(b.readable)
            pre = (b.bin == "before_start").to_numpy()
            ax.plot(
                x[~pre],
                y[~pre],
                "-o",
                color=colours[k % 3],
                ms=4,
                label=f"day {r.day} (spawn male: {r.spawn_male_boris or 'none'})",
            )
            ax.plot(x[pre], y[pre], "o", mfc="white", color=colours[k % 3], ms=6)
            ax.plot(
                x[~b.readable], [0.5] * int((~b.readable).sum()), "x", color=colours[k % 3], ms=5
            )
            if r.spawn_s is not None and np.isfinite(r.spawn_s):
                ax.axvline(r.spawn_s / 60.0, color=colours[k % 3], ls=":", lw=1.2)
        ax.axhline(0.5, color="k", lw=0.8, ls="--")
        ax.axvspan(0, cfg["analysis_start_s"] / 60.0, color="0.85", lw=0)
        ax.set_ylim(-0.02, 1.02)
        ax.set_ylabel("share of <30 mm time\nwith M1")
        ax.set_title(
            f"{trial}: female association with M1 (vs M2), 3-min bins; dotted line = BORIS spawn",
            fontsize=9,
        )
        ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0)
    axes[-1, 0].set_xlabel(
        f"recording time (min); grey = first {cfg['analysis_start_s']:g} s, outside coverage "
        "(open circle = that stretch, "
        "descriptive only); x = bin with < 10 s near-time"
    )
    fig.tight_layout()
    p = out / "timeline_share_M1.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    paths.append(p)

    s = sweep[sweep.window == "post_start"]
    recs = list(per.recording)
    fig, ax = plt.subplots(figsize=(max(8, 0.65 * len(recs)), 4))
    w = 0.8 / len(cfg["thresholds_mm"])
    for j, thr in enumerate(cfg["thresholds_mm"]):
        q = s[s.threshold_mm == thr].set_index("recording").reindex(recs)
        x = np.arange(len(recs)) + (j - (len(cfg["thresholds_mm"]) - 1) / 2) * w
        y = q.share_M1.astype(float)
        err = np.vstack([y - q.ci_lo.astype(float), q.ci_hi.astype(float) - y])
        ax.bar(x, y, width=w, label=f"< {thr:g} mm", alpha=0.85)
        ax.errorbar(x, y, yerr=err, fmt="none", ecolor="k", lw=0.8, capsize=2)
    ax.axhline(0.5, color="k", ls="--", lw=0.8)
    ax.set_xticks(np.arange(len(recs)))
    ax.set_xticklabels(
        [r.split("_", 1)[1].replace("_FCMC", "") for r in recs], rotation=45, ha="right"
    )
    ax.set_ylabel("share of near-time with M1")
    ax.set_title(
        f"Association with M1 after {cfg['analysis_start_s']:g} s, distance sweep; "
        "bars = 95% block-bootstrap interval (60-s blocks)",
        fontsize=9,
    )
    ax.legend(fontsize=7, ncol=4)
    fig.tight_layout()
    p = out / "sweep_share_M1.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    paths.append(p)
    return paths


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", type=Path, default=HERE / "config.toml")
    ap.add_argument("--review-root", type=Path, required=True)
    ap.add_argument("--boris-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, help="parent folder; the run writes <out>/<run_id>/")
    ap.add_argument(
        "--pin",
        nargs="+",
        metavar="RECORDING",
        help="record input hashes of these recordings and stop",
    )
    args = ap.parse_args()
    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    trials = cfg["trials"]
    recs = cfg["recordings"]

    if args.pin:
        lock = load_lock()
        for rec in args.pin:
            files = input_files(rec, recs[rec], args.review_root, args.boris_root)
            state = id_pass_state(files)
            if state != "finished":
                raise SystemExit(f"{rec}: {state}; not pinned")
            lock[rec] = {k: sha256(p) for k, p in files.items()}
            print(f"pinned {rec}")
        LOCK.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return

    if args.out is None:
        raise SystemExit("--out is required for a run")
    out = args.out / cfg["run_id"]
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty; a new run needs a new run_id")
    out.mkdir(parents=True, exist_ok=True)
    lock = load_lock()
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    per, sweep, bins, poster, status = [], [], [], [], []
    with provenance("mate_choice_replication", out) as prov:
        for key in (
            "run_id",
            "fps",
            "analysis_start_s",
            "node",
            "primary_threshold_mm",
            "thresholds_mm",
            "bin_s",
            "min_bin_near_s",
            "bootstrap_block_s",
            "bootstrap_reps",
            "bootstrap_seed",
            "naming_agree_min",
            "naming_invert_max",
            "courtship_behaviours",
        ):
            prov.param(key, cfg[key])
        prov.input("config", args.config, sha256=sha256(args.config))
        prov.input("inputs_lock", LOCK, sha256=sha256(LOCK))
        prov.input("script", Path(__file__), sha256=sha256(Path(__file__)))
        for trial, names in trials.items():
            for name in names:
                files = input_files(name, recs[name], args.review_root, args.boris_root)
                state = id_pass_state(files)
                if state != "finished" or name not in lock:
                    reason = state if state != "finished" else "finished but not pinned"
                    status.append({"recording": name, "trial": trial, "status": reason})
                    print(f"{name}: skipped ({reason})", flush=True)
                    continue
                hashes = verify(name, files, lock)
                for k, pth in files.items():
                    prov.input(f"{name}:{k}", pth, sha256=hashes[k])
                rec = load_recording(files, cfg["fps"], cfg["node"])
                bouts, _ = load_boris(files["boris"], cfg["fps"])
                row, sw, bn, pb, check = analyse(name, rec, bouts, cfg, rng)
                row["trial_key"] = trial
                per.append(row)
                sweep += sw
                bins += bn
                poster.append(pb)
                check.assign(recording=name).to_csv(out / f"naming_check__{name}.csv", index=False)
                status.append({"recording": name, "trial": trial, "status": "analysed"})
                print(
                    f"{name}: share M1 {row['share_M1_30mm']} [{row['ci_lo']}, {row['ci_hi']}], "
                    f"spawn "
                    f"{row['spawn_male_boris'] or 'none'}, naming {row['naming_check']} "
                    f"({row['naming_agree_share']}, n={row['naming_bouts_scored']})",
                    flush=True,
                )
        per_df, sweep_df, bins_df = pd.DataFrame(per), pd.DataFrame(sweep), pd.DataFrame(bins)
        poster_df = pd.concat(poster, ignore_index=True) if poster else pd.DataFrame()
        tables = {
            "per_recording.csv": per_df,
            "threshold_sweep.csv": sweep_df,
            "bins_3min.csv": bins_df,
            "poster_bins.csv": poster_df,
            "status.csv": pd.DataFrame(status),
        }
        for fname, df in tables.items():
            df.to_csv(out / fname, index=False)
            prov.output(fname, out / fname)
        if not per_df.empty:
            for p in figures(per_df, bins_df, sweep_df, trials, out, cfg):
                prov.output(p.name, p)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
