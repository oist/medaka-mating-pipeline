"""Who drives female-male approaches and departures, and how does the female respond to courtship?

Two analyses on the recordings of ``analyses/20261124_mate_choice_replication`` (same
review packages, BORIS files and SHA-256 pins; F/M1/M2 from the human ID-pass):

1.3  Approach and departure events.
     For each female-male pair, a *close bout* is a run of frames with the pectoral
     distance below ``threshold_mm`` (short apart gaps merged). Its first frame is an
     approach, the frame after its last is a departure. Around each crossing
     (+- ``window_half_s``) the distance change is split between the two fish:
     the per-frame movement of each fish along the line joining them. The fish that
     contributed more led the event.

1.2  Female response to courtship.
     Each BORIS male->female courtship bout is followed from its start to its end +
     ``response_post_s``. Outcome, in this order: ``wrap`` (the same male starts a wrap),
     ``female_left`` / ``male_left`` (the first departure from that male, by who led it),
     ``left_unscored`` (a departure whose window is not usable), ``stayed`` (close at
     some point and no departure), ``never_close``, or ``unscorable`` (too few usable
     frames).

Usage (from the repository root)::

    .venv\\Scripts\\python.exe analyses/20261208_approach_initiative/approach_initiative.py \\
        --review-root G:/20261110/review_packages \\
        --boris-root D:/githubdesk/medaka-mating-pipeline/archive/boris \\
        --association-csv G:/20261110/work/analyses/mate_choice_replication/mate_choice_20261127_r4/per_recording.csv \\
        --out G:/20261110/work/analyses/approach_initiative
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MATE_CHOICE = HERE.parent / "20261124_mate_choice_replication" / "mate_choice.py"


def _import_mate_choice():
    """The input, pin and BORIS helpers of the mate-choice analysis (one definition each).

    Importing it also re-runs this script under medaka-3d's interpreter when needed and
    puts medaka-3d's ``src`` on the path.
    """
    spec = importlib.util.spec_from_file_location("mate_choice", MATE_CHOICE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mc = _import_mate_choice()

from medaka3d.provenance import provenance

FEMALE = 0
MALES = {"M1": 1, "M2": 2}
BORIS_SUBJECT = {"m1tf": "M1", "m2tf": "M2"}
OUTCOMES = [
    "wrap",
    "female_left",
    "male_left",
    "stayed",
    "left_unscored",
    "never_close",
    "unscorable",
]

# Fixed table columns, so an empty table (e.g. G_1 has no courtship bout) has the same shape.
BOUT_COLUMNS = [
    "male",
    "bout",
    "start_frame",
    "stop_frame",
    "duration_s",
    "after_start",
    "approach_female_led",
    "departure_female_led",
]
EVENT_COLUMNS = [
    "male",
    "bout",
    "kind",
    "frame",
    "time_s",
    "scored",
    "female_mm",
    "male_mm",
    "female_share",
    "female_led",
    "window_measured",
]
RESPONSE_COLUMNS = [
    "male",
    "behaviour",
    "f0",
    "f1",
    "duration_s",
    "valid_frac",
    "min_dist_mm",
    "female_away_mm",
    "male_toward_mm",
    "outcome",
]


# ------------------------------------------------------------------ loading
def load_positions(files: dict[str, Path], fps: float, node: str) -> dict:
    """Positions of F, M1, M2 (frame, role, xyz) in mm; NaN outside usable ID-pass segments."""
    manifest = json.loads(files["proxy_manifest"].read_text(encoding="utf-8"))
    if abs(float(manifest["views"]["top_cam"]["source_fps"]) - fps) > 1e-6:
        raise SystemExit(f"{files['proxy_manifest']}: source fps differs from {fps}")
    with np.load(files["review_data"]) as z:
        frames = np.asarray(z["frames"], np.int64)
        fish_ids = [str(x) for x in z["fish_ids"]]
        ni = [str(x) for x in z["node_names"]].index(node)
        track_pos = np.asarray(z["nodes3d_filled"][:, :, ni, :], np.float64)
        track_measured = np.asarray(z["node_source"][:, :, ni]) == 0
    if not (np.diff(frames) == 1).all():
        raise SystemExit("review frames are not contiguous")

    n = len(frames)
    track_of_role = np.full((n, 3), -1, np.int64)
    seg_id = np.full(n, -1, np.int64)
    for i, seg in enumerate(pd.read_csv(files["id_segments"]).itertuples()):
        a, b = int(seg.start) - frames[0], int(seg.end) - frames[0] + 1
        names = mc.parse_names(seg.names, fish_ids)
        for role_index, role in enumerate(mc.ROLES):
            track_of_role[a:b, role_index] = names[role]
        seg_id[a:b] = i

    usable = (track_of_role >= 0).all(axis=1)
    rows = np.flatnonzero(usable)[:, None]
    pos = np.full((n, 3, 3), np.nan)
    measured = np.zeros((n, 3), bool)
    pos[usable] = track_pos[rows, track_of_role[usable]]
    measured[usable] = track_measured[rows, track_of_role[usable]]
    return {
        "frames": frames,
        "pos": pos,
        "measured": measured,
        "seg_id": seg_id,
        "n": n,
    }


# ------------------------------------------------------------------ geometry
def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, stop) of every run of True; stop is exclusive."""
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(
        zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True)
    )


def close_bouts(
    dist: np.ndarray,
    valid: np.ndarray,
    seg_id: np.ndarray,
    threshold: float,
    merge_gap: int,
) -> list[tuple[int, int]]:
    """Close bouts (start, stop) of one pair: start = approach frame, stop = departure frame.

    Two close runs are merged when the apart stretch between them is shorter than
    ``merge_gap`` frames, fully usable, and inside one ID-pass segment.
    """
    bouts: list[tuple[int, int]] = []
    for a, b in runs(valid & (dist < threshold)):
        if bouts:
            prev_a, prev_b = bouts[-1]
            short_clean_gap = (
                a - prev_b < merge_gap
                and valid[prev_b:a].all()
                and seg_id[prev_b - 1] == seg_id[a]
            )
            if short_clean_gap:
                bouts[-1] = (prev_a, b)
                continue
        bouts.append((a, b))
    return bouts


def movement_toward(p_f: np.ndarray, p_m: np.ndarray) -> tuple[float, float]:
    """How far the female moved toward the male, and the male toward the female (mm).

    Summed over the steps of the given frames. For the step i -> i+1, ``u`` is the unit
    vector from F to M at frame i; the step changes the distance by -(f + m) to first
    order, so f and m split that change between the two fish. Negative = moved away.
    """
    u = p_m[:-1] - p_f[:-1]
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    f = np.einsum("ij,ij->i", np.diff(p_f, axis=0), u)
    m = -np.einsum("ij,ij->i", np.diff(p_m, axis=0), u)
    return float(f.sum()), float(m.sum())


def crossing_window(
    rec: dict, pair_valid: np.ndarray, frame: int, half: int
) -> slice | None:
    """Frames frame-half .. frame+half if all are usable and in one ID-pass segment."""
    lo, hi = frame - half, frame + half + 1
    if lo < 0 or hi > rec["n"] or not pair_valid[lo:hi].all():
        return None
    if len(set(rec["seg_id"][lo:hi])) != 1:
        return None
    return slice(lo, hi)


def who_led(
    rec: dict, male: int, pair_valid, frame: int, half: int, kind: str
) -> dict | None:
    """Female and male contribution (mm) to an approach (closing) or departure (opening)."""
    window = crossing_window(rec, pair_valid, frame, half)
    if window is None:
        return None
    f_toward, m_toward = movement_toward(
        rec["pos"][window, FEMALE], rec["pos"][window, male]
    )
    sign = 1.0 if kind == "approach" else -1.0  # a departure is led by moving away
    female_mm, male_mm = sign * f_toward, sign * m_toward
    total = female_mm + male_mm
    return {
        "female_mm": round(female_mm, 2),
        "male_mm": round(male_mm, 2),
        "female_share": round(female_mm / total, 3) if total > 0 else None,
        "female_led": bool(female_mm > male_mm),
        "window_measured": bool(rec["measured"][window][:, [FEMALE, male]].all()),
    }


# ------------------------------------------------------------------ 1.3 approach / departure
def approach_events(rec: dict, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per close bout, and one row per approach / departure event."""
    fps = cfg["fps"]
    half = round(cfg["window_half_s"] * fps)
    sens_halves = {h: round(h * fps) for h in cfg["sensitivity_window_half_s"]}
    start_frame = cfg["analysis_start_s"] * fps
    bout_rows, event_rows = [], []
    for male_name, male in MALES.items():
        dist = np.linalg.norm(rec["pos"][:, male] - rec["pos"][:, FEMALE], axis=1)
        pair_valid = np.isfinite(dist)
        bouts = close_bouts(
            dist,
            pair_valid,
            rec["seg_id"],
            cfg["threshold_mm"],
            round(cfg["merge_gap_s"] * fps),
        )
        for bout_index, (a, b) in enumerate(bouts):
            ends = {"approach": a, "departure": b}
            # a crossing is observed only if the frame on its other side is usable
            observed = {
                "approach": a > 0
                and pair_valid[a - 1]
                and rec["seg_id"][a - 1] == rec["seg_id"][a],
                "departure": b < rec["n"]
                and pair_valid[b]
                and rec["seg_id"][b] == rec["seg_id"][b - 1],
            }
            bout = {
                "male": male_name,
                "bout": bout_index,
                "start_frame": int(rec["frames"][a]),
                "stop_frame": int(rec["frames"][b - 1]) + 1,
                "duration_s": round((b - a) / fps, 3),
                "after_start": bool(rec["frames"][a] >= start_frame),
            }
            for kind, frame in ends.items():
                if not observed[kind] or rec["frames"][frame] < start_frame:
                    bout[f"{kind}_female_led"] = None
                    continue
                led = who_led(rec, male, pair_valid, frame, half, kind)
                event = {
                    "male": male_name,
                    "bout": bout_index,
                    "kind": kind,
                    "frame": int(rec["frames"][frame]),
                    "time_s": round(rec["frames"][frame] / fps, 3),
                    "scored": led is not None,
                    **(led or {}),
                }
                for h_s, h in sens_halves.items():
                    alt = who_led(rec, male, pair_valid, frame, h, kind)
                    event[f"female_led_half{h_s:g}s"] = (
                        None if alt is None else alt["female_led"]
                    )
                event_rows.append(event)
                bout[f"{kind}_female_led"] = None if led is None else led["female_led"]
            bout_rows.append(bout)
    sens_columns = [f"female_led_half{h:g}s" for h in sens_halves]
    return (
        pd.DataFrame(bout_rows, columns=BOUT_COLUMNS),
        pd.DataFrame(event_rows, columns=EVENT_COLUMNS + sens_columns),
    )


# ------------------------------------------------------------------ 1.2 courtship response
def courtship_response(
    rec: dict, boris: pd.DataFrame, events: pd.DataFrame, cfg: dict
) -> pd.DataFrame:
    """One row per BORIS male->female courtship bout, with the female's response."""
    fps = cfg["fps"]
    post = round(cfg["response_post_s"] * fps)
    first = int(rec["frames"][0])
    courtship = boris[
        boris.subject.isin(BORIS_SUBJECT)
        & boris.behaviour.isin(cfg["courtship_behaviours"])
        & ~boris.point
        & (boris.f0 >= cfg["analysis_start_s"] * fps)
    ]
    wraps = boris[(boris.behaviour == cfg["wrap_behaviour"]) & ~boris.point]
    rows = []
    for r in courtship.itertuples():
        male_name = BORIS_SUBJECT[r.subject]
        male = MALES[male_name]
        lo, hi = r.f0, r.f1 + post  # recording frames, inclusive
        window = slice(max(lo - first, 0), min(hi - first + 1, rec["n"]))
        dist = np.linalg.norm(
            rec["pos"][window, male] - rec["pos"][window, FEMALE], axis=1
        )
        valid_frac = float(np.isfinite(dist).mean()) if dist.size else 0.0

        row = {
            "male": male_name,
            "behaviour": r.behaviour,
            "f0": r.f0,
            "f1": r.f1,
            "duration_s": round((r.f1 - r.f0) / fps, 2),
            "valid_frac": round(valid_frac, 3),
            "min_dist_mm": round(float(np.nanmin(dist)), 1)
            if np.isfinite(dist).any()
            else None,
        }
        row.update(female_movement_during(rec, male, r.f0 - first, r.f1 - first))

        same_male_wrap = wraps[(wraps.subject == r.subject) & wraps.f0.between(lo, hi)]
        departures = events[
            (events.male == male_name)
            & (events.kind == "departure")
            & events.frame.between(lo, hi)
        ]
        if valid_frac < cfg["response_min_valid_frac"]:
            outcome = "unscorable"
        elif not same_male_wrap.empty:
            outcome = "wrap"
        elif not departures.empty:
            dep = departures.sort_values("frame").iloc[0]
            if not dep.scored:
                outcome = "left_unscored"
            else:
                outcome = "female_left" if dep.female_led else "male_left"
        elif (dist < cfg["threshold_mm"]).any():
            outcome = "stayed"
        else:
            outcome = "never_close"
        row["outcome"] = outcome
        rows.append(row)
    return pd.DataFrame(rows, columns=RESPONSE_COLUMNS)


def female_movement_during(rec: dict, male: int, a: int, b: int) -> dict:
    """Female movement away from, and male movement toward, the partner over a bout (mm).

    Only steps whose two frames are usable and in one ID-pass segment are summed.
    """
    a, b = max(a, 0), min(b + 1, rec["n"])
    p_f, p_m, seg = rec["pos"][a:b, FEMALE], rec["pos"][a:b, male], rec["seg_id"][a:b]
    ok = np.isfinite(p_f).all(1) & np.isfinite(p_m).all(1)
    step_ok = ok[:-1] & ok[1:] & (seg[:-1] == seg[1:])
    if not step_ok.any():
        return {"female_away_mm": None, "male_toward_mm": None}
    female_away = male_toward = 0.0
    for s, e in runs(step_ok):  # each run of usable steps covers frames s .. e
        f, m = movement_toward(p_f[s : e + 1], p_m[s : e + 1])
        female_away -= f
        male_toward += m
    return {
        "female_away_mm": round(female_away, 1),
        "male_toward_mm": round(male_toward, 1),
    }


# ------------------------------------------------------------------ context: swimming speed
def median_speeds(rec: dict, cfg: dict) -> dict:
    """Median and mean speed (mm/s) of F, M1, M2 over steps of ``speed_step_s``.

    A slower fish leads fewer crossings by chance, so the female-led shares are read
    against these speeds.
    """
    step = round(cfg["speed_step_s"] * cfg["fps"])
    pos = rec["pos"][::step]
    speed = np.linalg.norm(np.diff(pos, axis=0), axis=2) / (step / cfg["fps"])
    after_start = rec["frames"][::step][1:] >= cfg["analysis_start_s"] * cfg["fps"]
    ok = np.isfinite(speed).all(axis=1) & after_start
    out = {"steps": int(ok.sum())}
    for role_index, role in enumerate(("F", "M1", "M2")):
        out[f"median_speed_{role}"] = round(float(np.median(speed[ok, role_index])), 1)
        out[f"mean_speed_{role}"] = round(float(speed[ok, role_index].mean()), 1)
    return out


# ------------------------------------------------------------------ summaries
def wilson(k: int, n: int) -> tuple[float | None, float | None]:
    """95% Wilson interval of a proportion k/n."""
    if n == 0:
        return None, None
    z, p = 1.96, k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(centre - half, 3), round(centre + half, 3)


def share_led(events: pd.DataFrame, kind: str, column: str = "female_led") -> dict:
    """How many scored events of one kind the female led, with a 95% Wilson interval."""
    led = events.loc[(events.kind == kind) & events[column].notna(), column].astype(
        bool
    )
    k, n = int(led.sum()), len(led)
    lo, hi = wilson(k, n)
    return {
        "n": n,
        "female_led": k,
        "frac": round(k / n, 3) if n else None,
        "ci_lo": lo,
        "ci_hi": hi,
    }


def male_role(male: str, preferred: str) -> str:
    """'preferred' / 'other' by the r4 association share; '' when r4 names no male."""
    return (
        ""
        if preferred not in MALES
        else ("preferred" if male == preferred else "other")
    )


def median_or_none(values: pd.Series, digits: int) -> float | None:
    values = values.dropna()
    return round(float(values.median()), digits) if len(values) else None


def summarise_approach(
    bouts: pd.DataFrame, events: pd.DataFrame, preferred: str, cfg: dict
) -> list[dict]:
    """Per male: close time, who led approaches and departures, bout length by who approached."""
    rows = []
    for male in MALES:
        b = bouts[(bouts.male == male) & bouts.after_start]
        e = events[events.male == male]
        row = {
            "male": male,
            "role": male_role(male, preferred),
            "close_bouts": len(b),
            "close_s": round(float(b.duration_s.sum()), 1),
            "median_bout_s": median_or_none(b.duration_s, 2),
        }
        for kind in ("approach", "departure"):
            row.update({f"{kind}_{k}": v for k, v in share_led(e, kind).items()})
            row[f"{kind}_frac_measured_only"] = share_led(
                e[e.window_measured == True], kind
            )["frac"]
            for h in cfg["sensitivity_window_half_s"]:
                row[f"{kind}_frac_half{h:g}s"] = share_led(
                    e, kind, f"female_led_half{h:g}s"
                )["frac"]
        # does the female stay longer after an approach she led herself?
        row["median_bout_s_after_female_led_approach"] = median_or_none(
            b.duration_s[b.approach_female_led == True], 2
        )
        row["median_bout_s_after_male_led_approach"] = median_or_none(
            b.duration_s[b.approach_female_led == False], 2
        )
        rows.append(row)
    return rows


def summarise_courtship(response: pd.DataFrame, preferred: str) -> list[dict]:
    """Per male: outcome counts of his courtship bouts and the share the female left."""
    rows = []
    for male in MALES:
        r = response[response.male == male]
        counts = {o: int((r.outcome == o).sum()) for o in OUTCOMES}
        decided = (
            counts["wrap"]
            + counts["female_left"]
            + counts["male_left"]
            + counts["stayed"]
        )
        lo, hi = wilson(counts["female_left"], decided)
        rows.append(
            {
                "male": male,
                "role": male_role(male, preferred),
                "courtship_bouts": len(r),
                **counts,
                "decided": decided,
                "female_left_frac": round(counts["female_left"] / decided, 3)
                if decided
                else None,
                "female_left_ci_lo": lo,
                "female_left_ci_hi": hi,
                "median_female_away_mm": median_or_none(r.female_away_mm, 1),
            }
        )
    return rows


# ------------------------------------------------------------------ figure
def figure(per_male: pd.DataFrame, courtship: pd.DataFrame, out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    recs = list(dict.fromkeys(per_male.recording))
    labels = [r.split("_", 1)[1].replace("_FCMC", "") for r in recs]
    colours = {"preferred": "#E45756", "other": "#4C78A8", "": "#999999"}
    fig, axes = plt.subplots(3, 1, figsize=(max(9, 0.7 * len(recs)), 10), sharex=True)
    x = np.arange(len(recs))
    panels = [
        ("approach", "female-led share of approaches\n(<30 mm entries)"),
        ("departure", "female-led share of departures\n(<30 mm exits)"),
    ]
    for ax, (kind, ylabel) in zip(axes[:2], panels, strict=True):
        for offset, role in ((-0.18, "preferred"), (0.18, "other")):
            q = per_male[per_male.role == role].set_index("recording").reindex(recs)
            y = q[f"{kind}_frac"].astype(float)
            err = np.vstack(
                [
                    y - q[f"{kind}_ci_lo"].astype(float),
                    q[f"{kind}_ci_hi"].astype(float) - y,
                ]
            )
            ax.bar(x + offset, y, width=0.36, color=colours[role], label=f"{role} male")
            ax.errorbar(
                x + offset, y, yerr=err, fmt="none", ecolor="k", lw=0.8, capsize=2
            )
        ax.axhline(0.5, color="k", ls="--", lw=0.8)
        ax.set_ylim(0, 1)
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=7, loc="upper right")
    axes[0].set_title(
        "Who led the crossing: preferred male = higher <30 mm association share (mate_choice r4); "
        "bars = 95% Wilson interval",
        fontsize=9,
    )

    ax = axes[2]
    shown = ["wrap", "stayed", "male_left", "female_left"]
    shade = {
        "wrap": "#54A24B",
        "stayed": "#B8D8A6",
        "male_left": "#9D9D9D",
        "female_left": "#E45756",
    }
    for offset, role in ((-0.18, "preferred"), (0.18, "other")):
        q = courtship[courtship.role == role].set_index("recording").reindex(recs)
        decided = q.decided.astype(float).replace(0, np.nan)
        bottom = np.zeros(len(recs))
        for outcome in shown:
            frac = (q[outcome].astype(float) / decided).fillna(0).to_numpy()
            ax.bar(
                x + offset,
                frac,
                width=0.36,
                bottom=bottom,
                color=shade[outcome],
                edgecolor=colours[role],
                linewidth=1.2,
                label=outcome if role == "preferred" else None,
            )
            bottom += frac
        for xi, n in zip(x + offset, q.decided.fillna(0).astype(int), strict=True):
            ax.text(xi, 1.01, str(n), ha="center", fontsize=6)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("female response to BORIS\ncourtship bouts (share)")
    ax.set_title(
        "left bar = preferred male, right bar = other male; number = scored bouts",
        fontsize=8,
    )
    ax.legend(fontsize=7, ncol=4, loc="lower right")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    fig.tight_layout()
    path = out / "approach_and_courtship.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", type=Path, default=HERE / "config.toml")
    ap.add_argument("--review-root", type=Path, required=True)
    ap.add_argument("--boris-root", type=Path, required=True)
    ap.add_argument(
        "--association-csv",
        type=Path,
        required=True,
        help="mate_choice r4 per_recording.csv",
    )
    ap.add_argument(
        "--out",
        type=Path,
        required=True,
        help="parent folder; the run writes <out>/<run_id>/",
    )
    args = ap.parse_args()

    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    source_config_path = (args.config.parent / cfg["source_config"]).resolve()
    source = tomllib.loads(source_config_path.read_text(encoding="utf-8"))
    if (
        abs(source["fps"] - cfg["fps"]) > 1e-9
        or source["analysis_start_s"] != cfg["analysis_start_s"]
    ):
        raise SystemExit(
            "fps / analysis start differ from the source mate-choice configuration"
        )
    if mc.sha256(args.association_csv) != cfg["association_csv_sha256"]:
        raise SystemExit(
            f"{args.association_csv} is not the pinned mate_choice r4 output"
        )
    association = pd.read_csv(args.association_csv).set_index("recording")

    out = args.out / cfg["run_id"]
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty; a new run needs a new run_id")
    out.mkdir(parents=True, exist_ok=True)
    lock = mc.load_lock()

    # per-recording tables, concatenated at the end
    all_bouts, all_events, all_response = [], [], []
    # summary rows
    per_male, courtship, speeds, status = [], [], [], []
    with provenance("approach_initiative", out) as prov:
        for key, value in cfg.items():
            prov.param(key, value)
        prov.input("config", args.config, sha256=mc.sha256(args.config))
        prov.input(
            "source_config", source_config_path, sha256=mc.sha256(source_config_path)
        )
        prov.input("inputs_lock", mc.LOCK, sha256=mc.sha256(mc.LOCK))
        prov.input("mate_choice_script", MATE_CHOICE, sha256=mc.sha256(MATE_CHOICE))
        prov.input("script", Path(__file__), sha256=mc.sha256(Path(__file__)))
        prov.input(
            "association_csv",
            args.association_csv,
            sha256=cfg["association_csv_sha256"],
        )

        for trial in cfg["trials"]:
            for name in source["trials"][trial]:
                files = mc.input_files(
                    name, source["recordings"][name], args.review_root, args.boris_root
                )
                state = mc.id_pass_state(files)
                if state != "finished" or name not in lock:
                    status.append({"recording": name, "trial": trial, "status": state})
                    print(f"{name}: skipped ({state})", flush=True)
                    continue
                for key, digest in mc.verify(name, files, lock).items():
                    prov.input(f"{name}:{key}", files[key], sha256=digest)

                rec = load_positions(files, cfg["fps"], cfg["node"])
                boris, _ = mc.load_boris(files["boris"], cfg["fps"])
                bouts, events = approach_events(rec, cfg)
                response = courtship_response(rec, boris, events, cfg)
                preferred = str(association.loc[name, "preferred_male"])

                tag = {"recording": name, "trial": trial}
                all_bouts.append(bouts.assign(**tag))
                all_events.append(events.assign(**tag))
                all_response.append(response.assign(**tag))
                per_male += [
                    {**tag, **r}
                    for r in summarise_approach(bouts, events, preferred, cfg)
                ]
                courtship += [
                    {**tag, **r} for r in summarise_courtship(response, preferred)
                ]
                speeds.append({**tag, **median_speeds(rec, cfg)})
                status.append({**tag, "status": "analysed"})
                print(
                    f"{name}: {len(events)} events, {len(response)} courtship bouts",
                    flush=True,
                )

        per_male_df, courtship_df = pd.DataFrame(per_male), pd.DataFrame(courtship)
        tables = {
            "close_bouts.csv": pd.concat(all_bouts, ignore_index=True),
            "events.csv": pd.concat(all_events, ignore_index=True),
            "courtship_response.csv": pd.concat(all_response, ignore_index=True),
            "per_male_approach.csv": per_male_df,
            "per_male_courtship.csv": courtship_df,
            "speeds.csv": pd.DataFrame(speeds),
            "status.csv": pd.DataFrame(status),
        }
        for fname, df in tables.items():
            df.to_csv(out / fname, index=False)
            prov.output(fname, out / fname)
        fig = figure(per_male_df, courtship_df, out)
        prov.output(fig.name, fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
