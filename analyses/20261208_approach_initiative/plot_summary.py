"""Summary figure of one approach_initiative run, for reporting.

    .venv\\Scripts\\python.exe analyses/20261208_approach_initiative/plot_summary.py ^
        --run-dir G:/.../approach_20261208_r2 --out G:/.../approach_20261208_r2_figures

Reads only the run's summary tables (per_male_approach.csv, per_male_courtship.csv,
speeds.csv); computes nothing new except pooling courtship outcomes per trio.
Writes summary.png and summary.inputs.json (SHA-256 of every table read) to --out,
which must not already hold a summary.png.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

TABLES = ["per_male_approach.csv", "per_male_courtship.csv", "speeds.csv"]
TRIO_ORDER = ["K_1", "P_1", "E_1", "O_1", "G_1"]
UNVERIFIED = {"G_1"}  # F identity not yet checked on video (see README)

# Colours: one per entity, fixed across every panel.
PREFERRED = "#257de0"  # preferred male (higher association share, mate_choice r4)
OTHER = "#f47230"  # the other male
FEMALE = "#00b894"
OUTCOME_COLOURS = {  # courtship outcomes, in stacking order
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
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def recording_axis(per_male: pd.DataFrame) -> tuple[list[str], dict[str, float]]:
    """x position per recording: trios left to right, a gap between trios."""
    labels, xpos, x = [], {}, 0.0
    for trio in TRIO_ORDER:
        recs = sorted(
            per_male.loc[per_male.trial == trio, "recording"].unique(), key=day_label
        )  # by experimental day, not by date in the name
        for rec in recs:
            xpos[rec] = x
            labels.append(rec)
            x += 1.0
        x += 0.8
    return labels, xpos


def day_label(recording: str) -> str:
    """'20251225_K_1_2_FCMC' -> 'd2'."""
    return "d" + recording.split("_")[3]


def style(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=TEXT, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def trio_axis(ax: plt.Axes, xpos: dict[str, float], per_male: pd.DataFrame) -> None:
    """Day ticks per recording, trio names underneath, grey band behind G_1."""
    recs = list(xpos)
    ax.set_xticks([xpos[r] for r in recs], [day_label(r) for r in recs], fontsize=7)
    for trio in TRIO_ORDER:
        trio_recs = set(per_male.loc[per_male.trial == trio, "recording"])
        xs = [xpos[r] for r in recs if r in trio_recs]
        if not xs:
            continue
        mid = (min(xs) + max(xs)) / 2
        ax.annotate(
            trio,
            (mid, 0),
            xycoords=("data", "axes fraction"),
            xytext=(0, -22),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            color=TEXT,
            fontweight="bold",
        )
        if trio in UNVERIFIED:
            ax.axvspan(min(xs) - 0.5, max(xs) + 0.5, color="#f2f2f2", zorder=0)


def share_panel(ax, per_male, xpos, kind: str, title: str) -> None:
    for role, colour, dx in [("preferred", PREFERRED, -0.15), ("other", OTHER, 0.15)]:
        d = per_male[per_male.role == role]
        x = d.recording.map(xpos) + dx
        y = d[f"{kind}_frac"]
        err = [y - d[f"{kind}_ci_lo"], d[f"{kind}_ci_hi"] - y]
        ax.errorbar(x, y, yerr=err, fmt="none", ecolor=colour, elinewidth=1, alpha=0.6)
        ax.scatter(
            x,
            y,
            s=34,
            color=colour,
            edgecolor="white",
            linewidth=1,
            zorder=3,
            label=f"{role} male",
        )
    ax.axhline(0.5, color=MUTED, linestyle="--", linewidth=1)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "25", "50", "75", "100 %"])
    ax.set_title(title, loc="left", fontsize=10, color=TEXT)
    style(ax)
    trio_axis(ax, xpos, per_male)


def bouts_panel(ax, per_male, xpos) -> None:
    wide = per_male.pivot(index="recording", columns="role", values="close_bouts")
    for rec, row in wide.iterrows():
        x = xpos[rec]
        ax.plot([x, x], [row.other, row.preferred], color=GRID, linewidth=2, zorder=1)
        ax.scatter(x, row.preferred, s=34, color=PREFERRED, edgecolor="white", zorder=3)
        ax.scatter(x, row.other, s=34, color=OTHER, edgecolor="white", zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(5, 1000)
    ax.set_yticks([10, 30, 100, 300, 1000], ["10", "30", "100", "300", "1000"])
    ax.minorticks_off()
    ax.set_title(
        "C  Close bouts (<30 mm) per recording, log scale",
        loc="left",
        fontsize=10,
        color=TEXT,
    )
    style(ax)
    trio_axis(ax, xpos, per_male)


def speed_panel(ax, per_male, speeds, xpos) -> None:
    role_of = per_male.set_index(["recording", "male"]).role
    for _, row in speeds.iterrows():
        rec, x = row.recording, xpos[row.recording]
        pref = "M1" if role_of[(rec, "M1")] == "preferred" else "M2"
        oth = "M2" if pref == "M1" else "M1"
        ax.scatter(
            x - 0.2,
            row[f"median_speed_{pref}"],
            s=30,
            color=PREFERRED,
            edgecolor="white",
            zorder=3,
        )
        ax.scatter(
            x + 0.2,
            row[f"median_speed_{oth}"],
            s=30,
            color=OTHER,
            edgecolor="white",
            zorder=3,
        )
        ax.scatter(
            x,
            row.median_speed_F,
            s=40,
            marker="D",
            color=FEMALE,
            edgecolor="white",
            zorder=4,
        )
    ax.set_ylim(0, 70)
    ax.set_ylabel("median speed (mm/s)", fontsize=8, color=TEXT)
    ax.set_title("D  Swimming speed", loc="left", fontsize=10, color=TEXT)
    style(ax)
    trio_axis(ax, xpos, per_male)


def courtship_panel(ax, courtship) -> None:
    pref = courtship[courtship.role == "preferred"]
    pooled = pref.groupby("trial")[list(OUTCOME_COLOURS)].sum()
    trios = [t for t in TRIO_ORDER if t in pooled.index and pooled.loc[t].sum() > 0]
    for i, trio in enumerate(trios):
        counts = pooled.loc[trio]
        total = counts.sum()
        left = 0.0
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
                    height=0.6,
                )
                if share >= 0.05:
                    ax.text(
                        left + share / 2,
                        i,
                        f"{share:.0%}",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="white" if outcome != "male_left" else TEXT,
                    )
            left += share
        ax.text(1.01, i, f"n = {total}", va="center", fontsize=8, color=MUTED)
    ax.set_yticks(range(len(trios)), trios, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "25", "50", "75", "100 %"])
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(colors=MUTED, labelcolor=TEXT, labelsize=8, left=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in OUTCOME_COLOURS.values()]
    ax.legend(
        handles,
        OUTCOME_LABELS.values(),
        ncol=4,
        frameon=False,
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
    )
    ax.set_title(
        "E  Female response to the preferred male's BORIS courtship bouts "
        "(3 days pooled; the other male courted too rarely to compare)",
        loc="left",
        fontsize=10,
        color=TEXT,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    out_png = args.out / "summary.png"
    if out_png.exists():
        raise SystemExit(f"refusing to overwrite {out_png}")
    paths = {name: args.run_dir / name for name in TABLES}
    per_male = pd.read_csv(paths["per_male_approach.csv"])
    courtship = pd.read_csv(paths["per_male_courtship.csv"])
    speeds = pd.read_csv(paths["speeds.csv"])

    _, xpos = recording_axis(per_male)
    fig = plt.figure(figsize=(13, 13))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.75], hspace=0.5, wspace=0.18)
    ax_a, ax_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_c, ax_d = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    ax_e = fig.add_subplot(gs[2, :])

    share_panel(
        ax_a,
        per_male,
        xpos,
        "approach",
        "A  Approaches (>=30 -> <30 mm) led by the female",
    )
    share_panel(
        ax_b,
        per_male,
        xpos,
        "departure",
        "B  Departures (<30 -> >=30 mm) led by the female",
    )
    bouts_panel(ax_c, per_male, xpos)
    speed_panel(ax_d, per_male, speeds, xpos)
    courtship_panel(ax_e, courtship)

    handles = [
        plt.Line2D(
            [], [], marker="o", ls="", color=PREFERRED, ms=7, label="preferred male"
        ),
        plt.Line2D([], [], marker="o", ls="", color=OTHER, ms=7, label="other male"),
        plt.Line2D(
            [], [], marker="D", ls="", color=FEMALE, ms=7, label="female (D only)"
        ),
        plt.Rectangle(
            (0, 0),
            1,
            1,
            color="#f2f2f2",
            label="G_1: female identity not yet video-checked",
        ),
    ]
    fig.legend(
        handles=handles,
        ncol=4,
        frameon=False,
        fontsize=9,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.965),
    )
    fig.suptitle(
        "Who closes the gap? Males lead approaches, the female leads departures",
        x=0.125,
        ha="left",
        y=0.985,
        fontsize=13,
        color=TEXT,
        fontweight="bold",
    )
    fig.text(
        0.125,
        0.012,
        "Preferred male = higher <30 mm association share (mate_choice r4). "
        "Whiskers: 95 % Wilson intervals treating events as independent (too narrow; "
        "the independent unit is the trio, n = 4 + G_1).\n"
        "'Led' = the fish that covered more of the closing (or opening) distance "
        "within +-0.5 s of the 30 mm crossing. No chance baseline yet: "
        "the female swims slower, which alone pushes A down.",
        fontsize=8,
        color=MUTED,
        ha="left",
    )

    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    (args.out / "summary.inputs.json").write_text(
        json.dumps(
            {
                "run_dir": str(args.run_dir),
                "sha256": {n: sha256(pth) for n, pth in paths.items()},
            },
            indent=2,
        )
    )
    print(out_png)


if __name__ == "__main__":
    main()
