"""Approach and courtship measures by spawn male and by period, normalised by time.

The r2 summaries label males "preferred / other" by the r4 association share. That label
is not a mate choice: it exists in recordings without spawning (G_1, P_1_2), and in
P_1_3, E_1_1 and E_1_3 it names the male the female did not spawn with. This script
regroups the r2 events (no event is recomputed) and adds time-normalised measures from
the same pinned positions:

- male role: in a recording with a BORIS spawn, the *spawn male* (the male of the BORIS
  wrap that holds the spawn point, as in mate_choice) and the *non-spawn male*; in a
  recording without spawn, M1 and M2 with no role.
- period: ``before`` = analysis start .. start of the spawning wrap, ``wrap`` = during
  that wrap, ``after`` = from the end of that wrap, ``whole`` = analysis start .. end;
  ``no_spawn`` = analysis start .. end of a recording without spawn. Events are placed by
  their crossing frame, close bouts by their first frame, courtship bouts by their start.
- normalisation: the periods differ in length (175 s to 2030 s before spawning), so no
  count is compared raw. Close time is a share of the pair's tracked time (both fish in a
  usable ID-pass segment), close bouts are per tracked minute, BORIS courtship bouts are
  per minute of the period, speeds are medians within the period. Who-led and courtship
  outcomes are already shares of events.

Outputs: per_male.csv, per_period.csv, spawn_periods.csv, spawn_vs_no_spawn_*.csv and
three figures (by_period.png, courtship_response.png, spawn_vs_no_spawn.png).

Usage (from the repository root)::

    .venv\\Scripts\\python.exe analyses/20261208_approach_initiative/spawn_split.py \\
        --run-dir G:/20261110/work/analyses/approach_initiative/approach_20261208_r2 \\
        --review-root G:/20261110/review_packages \\
        --boris-root D:/githubdesk/medaka-mating-pipeline/archive/boris \\
        --association-csv G:/.../mate_choice_20261127_r4/per_recording.csv \\
        --out G:/20261110/work/analyses/approach_initiative/<new folder>
"""

from __future__ import annotations

import argparse
import importlib.util
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "approach", HERE / "approach_initiative.py"
)
ai = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ai)
mc = ai.mc

from medaka3d.provenance import provenance

RUN_TABLES = ["events.csv", "close_bouts.csv", "courtship_response.csv"]
MIN_EVENTS_PLOTTED = 5  # a who-led share from fewer scored events is not drawn
TRIO_ORDER = ["K_1", "P_1", "E_1", "O_1", "G_1"]

# One colour per entity, fixed across every figure.
SPAWN_MALE, NON_SPAWN_MALE = "#257de0", "#f47230"
M1_NO_SPAWN, M2_NO_SPAWN = "#555555", "#aaaaaa"
NO_SPAWN = "#aaaaaa"
OUTCOME_COLOURS = {
    "stayed": "#00b894",
    "wrap": "#f2a600",
    "male_left": "#b4b4b4",
    "female_left": "#6a4ce2",
}
OUTCOME_LABELS = {
    "stayed": "female stayed",
    "wrap": "wrap",
    "male_left": "male left",
    "female_left": "female left",
}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


# ------------------------------------------------------------------ spawn and periods
def spawning_wrap(boris: pd.DataFrame) -> dict | None:
    """Spawn frame, spawn male and the frames of the wrap holding the spawn; None if no spawn.

    The wrap is chosen as in ``mc.spawn_and_male`` (the longest wrap holding the spawn
    point); its male is taken from that function so the two cannot drift apart.
    """
    spawn_f, male, wrap0 = mc.spawn_and_male(boris)
    if spawn_f is None:
        return None
    if male not in ai.MALES or wrap0 is None:
        raise SystemExit(f"spawn male unresolved: {male}")
    wraps = boris[
        (boris.behaviour == "wrap") & (boris.f0 <= spawn_f) & (boris.f1 >= spawn_f)
    ]
    wrap = wraps.assign(dur=wraps.f1 - wraps.f0).sort_values("dur").iloc[-1]
    assert int(wrap.f0) == wrap0
    return {"spawn_f": spawn_f, "male": male, "wrap_f0": wrap0, "wrap_f1": int(wrap.f1)}


def period_masks(frames: np.ndarray, spawn: dict | None, start: float) -> dict:
    """Boolean mask over ``frames`` for every period of one recording."""
    after_start = frames >= start
    if spawn is None:
        return {"no_spawn": after_start}
    return {
        "before": after_start & (frames < spawn["wrap_f0"]),
        "wrap": (frames >= spawn["wrap_f0"]) & (frames < spawn["wrap_f1"]),
        "after": frames >= spawn["wrap_f1"],
        "whole": after_start,
    }


def in_period(values: pd.Series, period: str, spawn: dict | None, start: float):
    """Which of these frame numbers fall in ``period`` (same rule as period_masks)."""
    v = values.to_numpy()
    masks = period_masks(v, spawn, start)
    return masks[period]


def role_of(male: str, spawn: dict | None) -> str:
    if spawn is None:
        return ""
    return "spawn" if male == spawn["male"] else "non_spawn"


# ------------------------------------------------------------------ measures
def period_speeds(rec: dict, mask: np.ndarray, cfg: dict) -> dict:
    """Median speed (mm/s) of F, M1, M2 over ``speed_step_s`` steps ending in the period."""
    step = round(cfg["speed_step_s"] * cfg["fps"])
    pos = rec["pos"][::step]
    speed = np.linalg.norm(np.diff(pos, axis=0), axis=2) / (step / cfg["fps"])
    ok = np.isfinite(speed).all(axis=1) & mask[::step][1:]
    return {
        f"speed_{role}": round(float(np.median(speed[ok, i])), 1) if ok.any() else None
        for i, role in enumerate(mc.ROLES)
    }


def measure_recording(rec, spawn, events, bouts, response, boris_annotated, cfg):
    """Per period: one row per male (per_male) and one row for the trio (per_period)."""
    fps, start = cfg["fps"], cfg["analysis_start_s"] * cfg["fps"]
    frames = rec["frames"]
    female = rec["pos"][:, ai.FEMALE]
    dist = {
        m: np.linalg.norm(rec["pos"][:, i] - female, axis=1)
        for m, i in ai.MALES.items()
    }
    all_valid = np.isfinite(rec["pos"]).all(axis=(1, 2))
    male_rows, period_rows = [], []
    for period, mask in period_masks(frames, spawn, start).items():
        duration_s = mask.sum() / fps
        close_any = np.zeros(len(frames), bool)
        for male, d in dist.items():
            valid = mask & np.isfinite(d)
            close = valid & (d < cfg["threshold_mm"])
            close_any |= close & all_valid
            tracked_s, close_s = valid.sum() / fps, close.sum() / fps
            e = events[
                (events.male == male) & in_period(events.frame, period, spawn, start)
            ]
            b = bouts[
                (bouts.male == male)
                & in_period(bouts.start_frame, period, spawn, start)
            ]
            r = response[
                (response.male == male) & in_period(response.f0, period, spawn, start)
            ]
            row = {
                "period": period,
                "male": male,
                "role": role_of(male, spawn),
                "duration_s": round(duration_s, 1),
                "tracked_s": round(tracked_s, 1),
                "close_s": round(close_s, 1),
                "close_frac": round(close_s / tracked_s, 4) if tracked_s else None,
                "close_bouts": len(b),
                "close_bouts_per_tracked_min": round(len(b) / (tracked_s / 60), 3)
                if tracked_s
                else None,
            }
            for kind in ("approach", "departure"):
                row.update({f"{kind}_{k}": v for k, v in ai.share_led(e, kind).items()})
            # BORIS courtship: a rate only where the file was annotated at all
            row["courtship_bouts"] = len(r) if boris_annotated else None
            row["courtship_per_min"] = (
                round(len(r) / (duration_s / 60), 3)
                if boris_annotated and duration_s
                else None
            )
            row.update({o: int((r.outcome == o).sum()) for o in ai.OUTCOMES})
            male_rows.append(row)

        tracked_all_s = (mask & all_valid).sum() / fps
        speeds = period_speeds(rec, mask, cfg)
        males_mean = (
            (speeds["speed_M1"] + speeds["speed_M2"]) / 2
            if speeds["speed_M1"] is not None
            else None
        )
        period_rows.append(
            {
                "period": period,
                "duration_s": round(duration_s, 1),
                "tracked_all_s": round(tracked_all_s, 1),
                "close_any_frac": round(close_any.sum() / fps / tracked_all_s, 4)
                if tracked_all_s
                else None,
                **speeds,
                "female_speed_ratio": round(speeds["speed_F"] / males_mean, 3)
                if males_mean
                else None,
            }
        )
    return male_rows, period_rows


# ------------------------------------------------------------------ spawned vs not
# Role-free measures, so recordings with and without spawning compare. Spawned recordings
# contribute their `before` period (neither female has spawned yet); `whole` is the
# sensitivity.
MEASURES = {
    "approach_female_led": "Approaches led by the female (%)",
    "departure_female_led": "Departures led by the female (%)",
    "close_any_frac": "Time within 30 mm of a male\n(% of tracked time)",
    "close_bouts_per_tracked_min": "Close bouts per tracked minute\n(both males summed)",
    "top_male_close_share": "Close time with the male she\nis near more (% of close time)",
    "female_speed_ratio": "Female speed / mean male speed\n(median, same period)",
}
PERCENT_MEASURES = {
    "approach_female_led",
    "departure_female_led",
    "close_any_frac",
    "top_male_close_share",
}
TRIO_MARKERS = {"K_1": "o", "P_1": "s", "E_1": "^", "O_1": "D", "G_1": "v"}


def recording_measures(
    per_male: pd.DataFrame, per_period: pd.DataFrame
) -> pd.DataFrame:
    rows = []
    for (recording, trial), pp in per_period.groupby(
        ["recording", "trial"], sort=False
    ):
        spawned = "no_spawn" not in set(pp.period)
        for window, period in [
            ("primary", "before" if spawned else "no_spawn"),
            ("whole", "whole" if spawned else "no_spawn"),
        ]:
            p = pp[pp.period == period].iloc[0]
            m = per_male[
                (per_male.recording == recording) & (per_male.period == period)
            ]
            row = {
                "recording": recording,
                "trial": trial,
                "spawned": spawned,
                "window": window,
                "period": period,
                "duration_s": p.duration_s,
                "close_any_frac": p.close_any_frac,
                "close_bouts_per_tracked_min": round(
                    m.close_bouts_per_tracked_min.sum(), 3
                ),
                "top_male_close_share": round(m.close_s.max() / m.close_s.sum(), 3),
                "female_speed_ratio": p.female_speed_ratio,
            }
            for kind in ("approach", "departure"):
                row[f"{kind}_n"] = int(m[f"{kind}_n"].sum())
                row[f"{kind}_female_led"] = round(
                    m[f"{kind}_female_led"].sum() / m[f"{kind}_n"].sum(), 3
                )
            rows.append(row)
    return pd.DataFrame(rows)


def compare(measures: pd.DataFrame) -> pd.DataFrame:
    """Spawned vs not spawned, per measure and window, at two levels.

    Recording level: exact two-sided Mann-Whitney U, recordings treated as independent,
    which they are not (three days of the same trio), so it overstates the evidence.
    Trio level: the only trio without any spawn is G_1; its mean is ranked among the
    five trio means (spawning trios averaged over their spawned recordings). With one
    such trio the smallest possible two-sided permutation p is 2/5 = 0.4.
    """
    from scipy.stats import mannwhitneyu

    rows = []
    for window in ("primary", "whole"):
        m = measures[measures.window == window]
        yes, no = m[m.spawned], m[~m.spawned]
        trio = m[m.spawned | (m.trial == "G_1")].groupby("trial")
        for measure in MEASURES:
            means = trio[measure].mean()
            rows.append(
                {
                    "window": window,
                    "measure": measure,
                    "spawned_n": len(yes),
                    "no_spawn_n": len(no),
                    "spawned_mean": round(yes[measure].mean(), 3),
                    "no_spawn_mean": round(no[measure].mean(), 3),
                    "mann_whitney_p_recordings": round(
                        mannwhitneyu(yes[measure], no[measure], method="exact").pvalue,
                        4,
                    ),
                    "g1_rank_of_5_trios": int((means >= means["G_1"]).sum()),
                    "trio_means": "; ".join(f"{t} {v:.3f}" for t, v in means.items()),
                }
            )
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figure helpers
def style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=TEXT, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def day_label(recording: str) -> str:
    return "d" + recording.split("_")[3]


def x_positions(recordings, trial_of: dict) -> dict[str, float]:
    """Recordings left to right by trio then day, a gap between trios."""
    xpos, x = {}, 0.0
    for trio in TRIO_ORDER:
        recs = sorted((r for r in recordings if trial_of[r] == trio), key=day_label)
        for rec in recs:
            xpos[rec] = x
            x += 1.0
        if recs:
            x += 0.8
    return xpos


def recording_axis(ax, xpos: dict, trial_of: dict) -> None:
    ax.set_xticks(list(xpos.values()), [day_label(r) for r in xpos], fontsize=7)
    ax.set_xlim(min(xpos.values()) - 0.7, max(xpos.values()) + 0.7)
    for trio in TRIO_ORDER:
        xs = [x for r, x in xpos.items() if trial_of[r] == trio]
        if xs:
            ax.annotate(
                trio,
                ((min(xs) + max(xs)) / 2, 0),
                xycoords=("data", "axes fraction"),
                xytext=(0, -22),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                color=TEXT,
                fontweight="bold",
            )


def percent_axis(ax, top: float = 1.0) -> None:
    ticks = [t for t in (0, 0.25, 0.5, 0.75, 1.0) if t <= top + 1e-9]
    ax.set_ylim(0, top)
    ax.set_yticks(ticks, [f"{t * 100:.0f}" for t in ticks])


# ------------------------------------------------------------------ figure 1
ROWS = [
    ("approach_frac", "Approaches led\nby the female (%)", "share"),
    ("departure_frac", "Departures led\nby the female (%)", "share"),
    ("close_frac", "Time within 30 mm\n(% of tracked time)", "percent"),
    ("close_bouts_per_tracked_min", "Close bouts per\ntracked minute", "rate"),
    ("courtship_per_min", "BORIS courtship bouts\nper minute", "rate"),
]
COLUMNS = [
    ("before", "Before spawning"),
    ("after", "After spawning"),
    ("no_spawn", "No spawn (whole recording)"),
]


def figure_by_period(per_male: pd.DataFrame, out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    trial_of = dict(zip(per_male.recording, per_male.trial))
    spawned = sorted(per_male.loc[per_male.period == "before", "recording"].unique())
    unspawned = sorted(
        per_male.loc[per_male.period == "no_spawn", "recording"].unique()
    )
    xpos = {
        "before": x_positions(spawned, trial_of),
        "after": x_positions(spawned, trial_of),
        "no_spawn": x_positions(unspawned, trial_of),
    }
    series = {
        "before": [("spawn", SPAWN_MALE, -0.15), ("non_spawn", NON_SPAWN_MALE, 0.15)],
        "after": [("spawn", SPAWN_MALE, -0.15), ("non_spawn", NON_SPAWN_MALE, 0.15)],
        "no_spawn": [("M1", M1_NO_SPAWN, -0.15), ("M2", M2_NO_SPAWN, 0.15)],
    }
    tops = {
        column: per_male.loc[
            per_male.period.isin(["before", "after", "no_spawn"]), column
        ].max()
        for column, _, kind in ROWS
        if kind != "share"
    }

    fig = plt.figure(figsize=(16, 17))
    gs = fig.add_gridspec(
        len(ROWS), 3, width_ratios=[11, 11, 5.5], hspace=0.55, wspace=0.12, top=0.92
    )
    for r, (column, ylabel, kind) in enumerate(ROWS):
        for c, (period, title) in enumerate(COLUMNS):
            ax = fig.add_subplot(gs[r, c])
            d = per_male[per_male.period == period]
            for key, colour, dx in series[period]:
                s = d[(d.role == key) if period != "no_spawn" else (d.male == key)]
                if kind == "share":
                    prefix = column.split("_")[0]
                    s = s[s[f"{prefix}_n"] >= MIN_EVENTS_PLOTTED]
                    y = s[column]
                    ax.errorbar(
                        s.recording.map(xpos[period]) + dx,
                        y,
                        yerr=[y - s[f"{prefix}_ci_lo"], s[f"{prefix}_ci_hi"] - y],
                        fmt="none",
                        ecolor=colour,
                        elinewidth=1,
                        alpha=0.6,
                    )
                s = s[s[column].notna()]
                ax.scatter(
                    s.recording.map(xpos[period]) + dx,
                    s[column],
                    s=34,
                    color=colour,
                    edgecolor="white",
                    linewidth=1,
                    zorder=3,
                )
            if kind == "share":
                ax.axhline(0.5, color=MUTED, linestyle="--", linewidth=1)
                percent_axis(ax)
            elif kind == "percent":
                percent_axis(ax, top=min(1.0, np.ceil(tops[column] * 4) / 4))
            else:
                ax.set_ylim(0, tops[column] * 1.1)
            if column == "courtship_per_min" and period == "no_spawn":
                ax.text(
                    0.5,
                    0.5,
                    "G_1: BORIS files hold\nno behaviour",
                    transform=ax.transAxes,
                    ha="center",
                    fontsize=8,
                    color=MUTED,
                )
            style(ax)
            recording_axis(ax, xpos[period], trial_of)
            if c == 0:
                ax.set_ylabel(ylabel, fontsize=9, color=TEXT)
            else:
                ax.tick_params(labelleft=False)
            if r == 0:
                ax.set_title(title, loc="left", fontsize=11, color=TEXT)

    fig.legend(
        handles=[
            plt.Line2D(
                [],
                [],
                marker="o",
                ls="",
                color=SPAWN_MALE,
                ms=7,
                label="spawn male (BORIS wrap holding the spawn)",
            ),
            plt.Line2D(
                [],
                [],
                marker="o",
                ls="",
                color=NON_SPAWN_MALE,
                ms=7,
                label="non-spawn male",
            ),
            plt.Line2D(
                [],
                [],
                marker="o",
                ls="",
                color=M1_NO_SPAWN,
                ms=7,
                label="M1 (no spawn)",
            ),
            plt.Line2D(
                [],
                [],
                marker="o",
                ls="",
                color=M2_NO_SPAWN,
                ms=7,
                label="M2 (no spawn)",
            ),
        ],
        ncol=4,
        frameon=False,
        fontsize=9,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
    )
    fig.suptitle(
        "Approaches, association and courtship per female-male pair, by period "
        "(normalised by time)",
        x=0.1,
        ha="left",
        y=0.985,
        fontsize=13,
        color=TEXT,
        fontweight="bold",
    )
    fig.text(
        0.1,
        0.06,
        "'Before' = 60 s .. start of the spawning wrap; 'after' = from its end (the wrap "
        "itself is left out). E_1 d2 spawns at the end of the recording, so it has no "
        "'after'. Tracked time = frames where both fish of the pair are in a usable "
        "ID-pass segment.\n"
        f"Who-led shares from < {MIN_EVENTS_PLOTTED} scored events are not drawn; "
        "whiskers are 95 % Wilson intervals treating events as independent (too narrow). "
        "'Led' = the fish that covered more of the distance change within +-0.5 s of "
        "the 30 mm crossing.",
        fontsize=8,
        color=MUTED,
        ha="left",
    )
    path = out / "by_period.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ------------------------------------------------------------------ figure 2
def figure_courtship_response(per_male: pd.DataFrame, out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = per_male[per_male.period.isin(["before", "after", "no_spawn"])]
    c = c.assign(group=np.where(c.role == "", c.male, c.role))
    pooled = c.groupby(["trial", "period", "group"])[list(OUTCOME_COLOURS)].sum()
    names = {
        "spawn": "spawn male",
        "non_spawn": "non-spawn male",
        "M1": "M1",
        "M2": "M2",
    }
    labels = []
    for trio in TRIO_ORDER:
        for period in ("before", "after", "no_spawn"):
            for group in ("spawn", "non_spawn", "M1", "M2"):
                key = (trio, period, group)
                if key in pooled.index and pooled.loc[key].sum() > 0:
                    labels.append((key, pooled.loc[key]))

    fig, ax = plt.subplots(figsize=(13, 0.42 * len(labels) + 1.8))
    for i, ((trio, period, group), counts) in enumerate(labels):
        total, left = counts.sum(), 0.0
        for outcome, colour in OUTCOME_COLOURS.items():
            share = counts[outcome] / total
            if share > 0:
                ax.barh(
                    i,
                    share,
                    left=left,
                    color=colour,
                    edgecolor="white",
                    linewidth=2,
                    height=0.7,
                )
                if share >= 0.1 and total >= 5:
                    ax.text(
                        left + share / 2,
                        i,
                        f"{share:.0%}",
                        ha="center",
                        va="center",
                        fontsize=7,
                        color=TEXT if outcome == "male_left" else "white",
                    )
            left += share
        ax.text(1.01, i, f"n = {total}", va="center", fontsize=8, color=MUTED)
    period_name = {
        "before": "before spawning",
        "after": "after spawning",
        "no_spawn": "no spawn",
    }
    ax.set_yticks(
        range(len(labels)),
        [f"{t}  {names[g]}, {period_name[p]}" for (t, p, g), _ in labels],
        fontsize=8,
    )
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "25", "50", "75", "100 %"])
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(colors=MUTED, labelcolor=TEXT, labelsize=8, left=False)
    ax.legend(
        [plt.Rectangle((0, 0), 1, 1, color=v) for v in OUTCOME_COLOURS.values()],
        OUTCOME_LABELS.values(),
        ncol=4,
        frameon=False,
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.03),
    )
    ax.set_title(
        "Female response to BORIS courtship bouts, by courting male and period "
        "(3 days pooled; n = bouts; shares, so period length does not enter). "
        "G_1 has no BORIS behaviour.",
        loc="left",
        fontsize=10,
        color=TEXT,
    )
    path = out / "courtship_response.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ------------------------------------------------------------------ figure 3
def figure_spawn_vs_none(
    measures: pd.DataFrame, tests: pd.DataFrame, out: Path
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = measures[measures.window == "primary"]
    t = tests[tests.window == "primary"].set_index("measure")
    rng = np.random.default_rng(0)  # horizontal jitter of the dots only
    fig, axes = plt.subplots(2, 3, figsize=(14, 10))
    for ax, (measure, label) in zip(axes.flat, MEASURES.items()):
        for x, (spawned, colour) in enumerate([(True, SPAWN_MALE), (False, NO_SPAWN)]):
            d = m[m.spawned == spawned]
            ax.bar(
                x,
                d[measure].mean(),
                width=0.6,
                color=colour,
                alpha=0.35,
                edgecolor=colour,
                linewidth=1.5,
            )
            for _, r in d.iterrows():
                ax.scatter(
                    x + rng.uniform(-0.17, 0.17),
                    r[measure],
                    s=42,
                    marker=TRIO_MARKERS[r.trial],
                    color=TEXT,
                    edgecolor="white",
                    linewidth=0.8,
                    zorder=3,
                )
        if measure in PERCENT_MEASURES:
            top = (
                1.0
                if measure != "close_any_frac"
                else np.ceil(m[measure].max() * 4) / 4
            )
            percent_axis(ax, top=top)
            if measure in {
                "approach_female_led",
                "departure_female_led",
                "top_male_close_share",
            }:
                ax.axhline(0.5, color=MUTED, linestyle="--", linewidth=1)
        elif measure == "female_speed_ratio":
            ax.axhline(1.0, color=MUTED, linestyle="--", linewidth=1)
            ax.set_ylim(0, 1.6)
        else:
            ax.set_ylim(0, m[measure].max() * 1.15)
        row = t.loc[measure]
        ax.set_xticks(
            [0, 1],
            [
                f"spawned\n(before spawning)\nn = {row.spawned_n}",
                f"no spawn\n(whole recording)\nn = {row.no_spawn_n}",
            ],
            fontsize=8,
        )
        ax.set_xlim(-0.6, 1.6)
        ax.set_title(label, loc="left", fontsize=10, color=TEXT)
        ax.text(
            0.5,
            -0.3,
            f"Mann-Whitney p = {row.mann_whitney_p_recordings:.3f} (recordings)\n"
            f"G_1 rank {row.g1_rank_of_5_trios} of 5 trios (1 = highest)",
            transform=ax.transAxes,
            va="top",
            ha="center",
            fontsize=8,
            color=MUTED,
        )
        style(ax)
    fig.legend(
        handles=[
            plt.Line2D([], [], marker=mk, ls="", color=TEXT, ms=7, label=tr)
            for tr, mk in TRIO_MARKERS.items()
        ],
        ncol=5,
        frameon=False,
        fontsize=9,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
    )
    fig.suptitle(
        "Recordings with and without spawning (normalised by time)",
        x=0.06,
        ha="left",
        y=0.99,
        fontsize=13,
        color=TEXT,
        fontweight="bold",
    )
    fig.text(
        0.06,
        -0.08,
        "Bars: mean of recordings; dots: recordings (marker = trio). No spawn = P_1 d2 "
        "and G_1 d1-d3; G_1 is the only trio that never spawned.\n"
        "The Mann-Whitney p treats recordings as independent (they are three days of the "
        "same trios) and overstates the evidence. At the trio level there is one "
        "non-spawning trio,\nso no test can reach p < 0.4 (two-sided); the rank says "
        "whether G_1 is the extreme trio. Courtship cannot be compared: G_1's BORIS files "
        "hold no behaviour.",
        fontsize=8,
        color=MUTED,
        ha="left",
    )
    fig.subplots_adjust(top=0.88, hspace=0.75, wspace=0.3)
    path = out / "spawn_vs_no_spawn.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", type=Path, default=HERE / "config.toml")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--review-root", type=Path, required=True)
    ap.add_argument("--boris-root", type=Path, required=True)
    ap.add_argument(
        "--association-csv",
        type=Path,
        required=True,
        help="mate_choice r4 per_recording.csv (cross-check of spawn male)",
    )
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    source_path = (args.config.parent / cfg["source_config"]).resolve()
    source = tomllib.loads(source_path.read_text(encoding="utf-8"))
    if mc.sha256(args.association_csv) != cfg["association_csv_sha256"]:
        raise SystemExit(
            f"{args.association_csv} is not the pinned mate_choice r4 output"
        )
    association = pd.read_csv(args.association_csv).set_index("recording")
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} exists and is not empty")
    args.out.mkdir(parents=True, exist_ok=True)

    run = {name: pd.read_csv(args.run_dir / name) for name in RUN_TABLES}
    events, bouts, response = (
        run["events.csv"],
        run["close_bouts.csv"],
        run["courtship_response.csv"],
    )
    bouts = bouts[bouts.after_start]
    lock = mc.load_lock()
    fps = cfg["fps"]

    spawn_rows, male_rows, period_rows = [], [], []
    with provenance("approach_spawn_split", args.out) as prov:
        prov.param("min_events_plotted", MIN_EVENTS_PLOTTED)
        prov.input("script", Path(__file__), sha256=mc.sha256(Path(__file__)))
        prov.input("config", args.config, sha256=mc.sha256(args.config))
        prov.input(
            "association_csv",
            args.association_csv,
            sha256=cfg["association_csv_sha256"],
        )
        for name in RUN_TABLES:
            prov.input(
                f"run:{name}",
                args.run_dir / name,
                sha256=mc.sha256(args.run_dir / name),
            )

        for recording in events.recording.unique():
            trial = events.loc[events.recording == recording, "trial"].iloc[0]
            files = mc.input_files(
                recording,
                source["recordings"][recording],
                args.review_root,
                args.boris_root,
            )
            for key, digest in mc.verify(recording, files, lock).items():
                prov.input(f"{recording}:{key}", files[key], sha256=digest)
            rec = ai.load_positions(files, fps, cfg["node"])
            boris, _ = mc.load_boris(files["boris"], fps)
            spawn = spawning_wrap(boris)

            expected = association.loc[recording, "spawn_male_boris"]
            expected = "" if pd.isna(expected) else str(expected)
            got = "" if spawn is None else spawn["male"]
            if got != expected:
                raise SystemExit(f"{recording}: spawn male {got!r} != r4 {expected!r}")
            spawn_rows.append(
                {
                    "recording": recording,
                    "trial": trial,
                    "spawn_male": got,
                    **{
                        f"{k}_s": None if spawn is None else round(spawn[f] / fps, 1)
                        for k, f in [
                            ("spawn", "spawn_f"),
                            ("wrap_start", "wrap_f0"),
                            ("wrap_end", "wrap_f1"),
                        ]
                    },
                    "recording_end_s": round((rec["frames"][-1] + 1) / fps, 1),
                }
            )

            tag = {"recording": recording, "trial": trial}
            m_rows, p_rows = measure_recording(
                rec,
                spawn,
                events[events.recording == recording],
                bouts[bouts.recording == recording],
                response[response.recording == recording],
                # G_1's files hold only a 'Ready' (and one 'Jerk') point: not annotated
                boris_annotated=bool(
                    boris.behaviour.isin(
                        [*cfg["courtship_behaviours"], cfg["wrap_behaviour"]]
                    ).any()
                ),
                cfg=cfg,
            )
            male_rows += [{**tag, **r} for r in m_rows]
            period_rows += [{**tag, **r} for r in p_rows]
            print(f"{recording}: spawn {got or 'none'}", flush=True)

        per_male, per_period = pd.DataFrame(male_rows), pd.DataFrame(period_rows)
        measures = recording_measures(per_male, per_period)
        tests = compare(measures)
        tables = {
            "spawn_periods.csv": pd.DataFrame(spawn_rows),
            "per_male.csv": per_male,
            "per_period.csv": per_period,
            "spawn_vs_no_spawn_measures.csv": measures,
            "spawn_vs_no_spawn_tests.csv": tests,
        }
        for fname, df in tables.items():
            df.to_csv(args.out / fname, index=False)
            prov.output(fname, args.out / fname)
        for fig in (
            figure_by_period(per_male, args.out),
            figure_courtship_response(per_male, args.out),
            figure_spawn_vs_none(measures, tests, args.out),
        ):
            prov.output(fig.name, fig)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
