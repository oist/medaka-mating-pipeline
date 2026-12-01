"""Summary figures of the 60-s appearance-identity scores, all five first trials.

Every value is read from this registration's run ``identity60_20261127_r1``
(``scores/<variant>/summary_table.csv`` and ``contact_episodes.csv``).

    .venv/Scripts/python.exe analyses/20261127_identity_scoring_60s/plot_summary.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# medaka-3d is a separate checkout (see analyses/medaka3d_checkout.py); REPO names it.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medaka3d_checkout import MEDAKA3D as REPO  # noqa: E402
from medaka3d_checkout import require_medaka3d_python  # noqa: E402

require_medaka3d_python()
sys.path.insert(0, str(REPO / "src"))
from medaka3d import load_paths  # noqa: E402

RUN = "20261110/work/identity_scoring_60s/identity60_20261127_r1"
TRIOS = ["K_1", "P_1", "E_1", "G_1", "O_1"]
ORDER = [f"{t}_{d}" for t in TRIOS for d in (1, 2, 3)]
# Reference palette (dataviz skill, categorical slots 1-2), neutral for the chain, text tokens.
COLOR = {"S": "#2a78d6", "G": "#eb6834", "A0": "#b9b8b2"}
MARKER = {"S": "o", "G": "s"}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
THRESHOLD_WRONG, THRESHOLD_NAMED = 1.0, 90.0


def load() -> pd.DataFrame:
    root = load_paths().raw_data_dir.parent / RUN / "scores"
    rows = []
    for variant in ("per_recording", "per_group"):
        d = pd.read_csv(root / variant / "summary_table.csv")
        ep = pd.read_csv(root / variant / "contact_episodes.csv")
        for frame in (d, ep):
            frame["recording"] = frame.recording.str.slice(9, 14)
        counts = ep.groupby(["recording", "candidate"]).verdict.value_counts().unstack(fill_value=0)
        for r in d[d.candidate.isin(["A0", "S", "G"])].itertuples():
            key = (r.recording, r.candidate)
            c = counts.loc[key] if key in counts.index else {}
            rows.append({
                "recording": r.recording, "variant": variant, "candidate": r.candidate,
                "named_pct": 100 * r.named_fraction, "wrong_pct": 100 * r.wrong_of_named,
                "wrong_fish_s": r.wrong_fish_s, "ep_correct": int(c.get("correct", 0)),
                "ep_wrong": int(c.get("wrong_male", 0)) + int(c.get("wrong", 0)),
                "ep_withheld": int(c.get("withheld", 0)), "thresholds_met": r.thresholds_met,
            })
    return pd.DataFrame(rows)


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def figure_accuracy(t: pd.DataFrame, out: Path):
    x = {r: i for i, r in enumerate(ORDER)}
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6.6), sharex=True, facecolor=SURFACE)
    for ax in (a1, a2):
        style(ax)
        for i, trio in enumerate(TRIOS):
            if i % 2:
                ax.axvspan(x[f"{trio}_1"] - 0.5, x[f"{trio}_1"] + 2.5, color="#f2f1ee", zorder=0)
    for cand, dx in (("S", -0.13), ("G", 0.13)):
        s = t[t.candidate == cand]
        xs = [x[r] + dx for r in s.recording]
        kw = dict(color=COLOR[cand], marker=MARKER[cand], s=46, edgecolor=SURFACE, linewidth=1.5,
                  zorder=3, label=cand)
        a1.scatter(xs, s.named_pct, **kw)
        a2.scatter(xs, s.wrong_pct, **kw)
    a1.set_ylim(95, 100.4)
    a1.set_ylabel("Named (% of review-known\nfish-seconds after 60 s)", color=INK, fontsize=9)
    a1.set_title("Appearance identity against the human ID-pass, per recording (60-s start)",
                 color=INK, fontsize=12, loc="left", pad=22)
    a1.text(0, 1.02, "Threshold: named >= 90% (below this axis). Higher is better.",
            transform=a1.transAxes, color=INK2, fontsize=9)
    a2.axhline(THRESHOLD_WRONG, color=INK2, linestyle="--", linewidth=1)
    a2.text(len(ORDER) - 0.45, THRESHOLD_WRONG + 0.08, "threshold 1%", color=INK2, fontsize=8,
            ha="right", va="bottom")
    a2.set_ylim(-0.15, 4.0)
    a2.set_ylabel("Wrong (% of named time)", color=INK, fontsize=9)
    p12 = t[(t.recording == "P_1_2") & (t.candidate == "S")].wrong_pct.iloc[0]
    a2.annotate("P_1_2: 1417-1513 s, males exchanged against\nthe review (unresolved conflict)",
                (x["P_1_2"], p12), (x["P_1_2"] + 0.6, 3.2), color=INK2, fontsize=8,
                arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.8))
    a1.text(x["G_1_2"], 95.25, "no G", color=INK2, fontsize=7.5, ha="center")
    a2.set_xticks(range(len(ORDER)), ORDER, fontsize=8.5)
    a2.set_xlabel("All fifteen chains and appearance runs made on this PC, 2026-11-27/28. "
                  "One encoder per recording.", color=INK2, fontsize=8.5)
    a1.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 1.0), fontsize=9,
              labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def figure_trio(t: pd.DataFrame, out: Path):
    """Wrong share of named time per trio: chain alone (A0) versus S and G."""
    fig, ax = plt.subplots(figsize=(9, 3.8), facecolor=SURFACE)
    style(ax)
    width = 0.26
    cands = [("A0", "chain only (first names carried)"), ("S", "S"), ("G", "G")]
    for j, (cand, label) in enumerate(cands):
        vals = [t[(t.candidate == cand) & t.recording.str.startswith(trio)].wrong_pct.mean()
                for trio in TRIOS]
        xs = [i + (j - 1) * (width + 0.02) for i in range(len(TRIOS))]
        ax.bar(xs, vals, width, color=COLOR[cand], label=label, edgecolor=SURFACE, linewidth=2)
        for xi, v in zip(xs, vals, strict=True):
            if v == v:
                ax.text(xi, v + 1.5, f"{v:.1f}%" if v >= 1 else f"{v:.2f}%", ha="center",
                        color=INK, fontsize=8)
    labels = [f"{trio} ({'2 rec. for G' if trio == 'G_1' else '3 rec.'})" for trio in TRIOS]
    ax.set_xticks(range(len(TRIOS)), labels, fontsize=9)
    ax.set_ylabel("Wrong (% of named time,\nmean over recordings)", color=INK, fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_title("Without appearance, the chain alone names much of the time wrongly", color=INK,
                 fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="upper right")
    fig.tight_layout()
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def main():
    t = load()
    out = load_paths().raw_data_dir.parent / RUN / "figures"
    out.mkdir(exist_ok=True)
    t.to_csv(out / "summary_values.csv", index=False)
    rec = t[t.variant == "per_recording"]
    sg = rec[rec.candidate.isin(["S", "G"])]
    figure_accuracy(sg, out / "identity_accuracy_per_recording.png")
    figure_trio(rec, out / "chain_vs_appearance_per_trio.png")
    print(out)


if __name__ == "__main__":
    main()
