"""Summary figures of appearance-identity accuracy.

K_1/P_1 come from the six-recording study, E_1/G_1/O_1 from this run.

K_1 and P_1 values are the per-recording phase-2 table of
``analyses/20261108_six_recording_identity/README.md`` (bucket runs of 2026-11-08), copied below.
E_1, G_1 and O_1 values are read from this registration's run ``ego_identity_20261127_r3``.

    .venv\\Scripts\\python.exe analyses/20261126_ego_identity_scoring/plot_summary.py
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

RUN = "20261110/work/ego_identity_scoring/ego_identity_20261127_r3"
# recording, candidate, named %, wrong/named %, episodes correct, wrong male, withheld
SIX_STUDY = [
    ("K_1_1", "S", 99.9, 0.00, 153, 0, 2), ("K_1_1", "G", 99.3, 0.00, 154, 0, 1),
    ("K_1_2", "S", 99.8, 0.04, 207, 0, 2), ("K_1_2", "G", 99.9, 0.14, 207, 1, 1),
    ("K_1_3", "S", 99.97, 0.02, 193, 0, 1), ("K_1_3", "G", 99.3, 0.02, 190, 0, 4),
    ("P_1_1", "S", 100.0, 0.00, 149, 0, 0), ("P_1_1", "G", 98.8, 0.00, 147, 0, 2),
    ("P_1_2", "S", 99.9, 3.6, 138, 9, 0), ("P_1_2", "G", 99.99, 3.6, 138, 9, 0),
    ("P_1_3", "S", 100.0, 0.00, 101, 0, 0), ("P_1_3", "G", 100.0, 0.00, 101, 0, 0),
]
ORDER = ["K_1_1", "K_1_2", "K_1_3", "P_1_1", "P_1_2", "P_1_3", "E_1_1", "E_1_2", "E_1_3",
         "G_1_1", "G_1_2", "G_1_3", "O_1_1", "O_1_2", "O_1_3"]
NOTE = {"E_1_1": "not scored", "G_1_1": "no G", "G_1_2": "no G"}
# Reference palette (dataviz skill, categorical slots 1-2) and text tokens.
COLOR = {"S": "#2a78d6", "G": "#eb6834"}
MARKER = {"S": "o", "G": "s"}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
THRESHOLD_WRONG, THRESHOLD_NAMED = 1.0, 90.0


def load() -> pd.DataFrame:
    root = load_paths().raw_data_dir.parent / RUN
    d = pd.read_csv(root / "scores/per_recording/summary_table.csv")
    d = d[d.candidate.isin(["S", "G", "A0"])].copy()
    ep = pd.read_csv(root / "scores/per_recording/contact_episodes.csv")
    d["recording"] = d.recording.str.slice(9, 14)
    ep["recording"] = ep.recording.str.slice(9, 14)
    counts = ep.groupby(["recording", "candidate"]).verdict.value_counts().unstack(fill_value=0)
    rows = []
    for r in d.itertuples():
        key = (r.recording, r.candidate)
        c = counts.loc[key] if key in counts.index else {}
        rows.append((r.recording, r.candidate, 100 * r.named_fraction, 100 * r.wrong_of_named,
                     int(c.get("correct", 0)), int(c.get("wrong_male", 0)) + int(c.get("wrong", 0)),
                     int(c.get("withheld", 0))))
    cols = ["recording", "candidate", "named_pct", "wrong_pct",
            "ep_correct", "ep_wrong", "ep_withheld"]
    ego = pd.DataFrame(rows, columns=cols).assign(source="ego_identity_20261127_r3")
    six = pd.DataFrame(SIX_STUDY, columns=cols).assign(source="six_identity_20261108_r2")
    return pd.concat([six, ego], ignore_index=True)


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def trio_bands(ax, x):
    for i, trio in enumerate(["K_1", "P_1", "E_1", "G_1", "O_1"]):
        lo = x[f"{trio}_1"] - 0.5
        if i % 2:
            ax.axvspan(lo, lo + 3, color="#f2f1ee", zorder=0)


def figure_accuracy(t: pd.DataFrame, out: Path):
    x = {r: i for i, r in enumerate(ORDER)}
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6.6), sharex=True, facecolor=SURFACE)
    for ax in (a1, a2):
        style(ax)
        trio_bands(ax, x)
    for cand, dx in (("S", -0.13), ("G", 0.13)):
        s = t[t.candidate == cand]
        xs = [x[r] + dx for r in s.recording]
        kw = dict(color=COLOR[cand], marker=MARKER[cand], s=46, edgecolor=SURFACE, linewidth=1.5,
                  zorder=3, label=cand)
        a1.scatter(xs, s.named_pct, **kw)
        a2.scatter(xs, s.wrong_pct, **kw)
    a1.axhline(THRESHOLD_NAMED, color=INK2, linestyle="--", linewidth=1)
    a1.set_ylim(95, 100.4)
    a1.set_ylabel("Named (% of review-known\nfish-seconds after 300 s)", color=INK, fontsize=9)
    a1.set_title("Appearance identity against the human ID-pass, per recording", color=INK,
                 fontsize=12, loc="left", pad=22)
    a1.text(0, 1.02, "Threshold: named >= 90% (below this axis). Higher is better.",
            transform=a1.transAxes, color=INK2, fontsize=9)
    a2.axhline(THRESHOLD_WRONG, color=INK2, linestyle="--", linewidth=1)
    a2.text(len(ORDER) - 0.45, THRESHOLD_WRONG + 0.08, "threshold 1%", color=INK2, fontsize=8,
            ha="right", va="bottom")
    a2.set_ylim(-0.15, 4.0)
    a2.set_ylabel("Wrong (% of named time)", color=INK, fontsize=9)
    p12 = t[(t.recording == "P_1_2") & (t.candidate == "S")].wrong_pct.iloc[0]
    a2.annotate("P_1_2: 9 contact episodes with\nthe two males exchanged",
                (x["P_1_2"], p12), (x["P_1_2"] + 0.6, 3.2), color=INK2, fontsize=8,
                arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.8))
    e12 = t[(t.recording == "E_1_2") & (t.candidate == "S")].wrong_pct.iloc[0]
    a2.annotate("E_1_2: 1 episode (24.6 s)", (x["E_1_2"], e12), (x["E_1_2"] + 0.5, 1.8),
                color=INK2, fontsize=8, arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.8))
    for r, note in NOTE.items():
        a1.text(x[r], 95.25, note, color=INK2, fontsize=7.5, ha="center")
    a2.set_xticks(range(len(ORDER)), ORDER, rotation=0, fontsize=8.5)
    a2.set_xlabel("K_1, P_1: six-recording study (2026-11-08).  E_1, G_1, O_1: rerun on this PC "
                  "(2026-11-27).  One encoder per recording.", color=INK2, fontsize=8.5)
    a1.legend(title=None, frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 1.0),
              fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def figure_trio(t: pd.DataFrame, out: Path):
    """Wrong share of named time per trio: chain alone (A0) versus S and G, E/G/O only."""
    ego = t[t.source.str.startswith("ego")]
    trios = ["E_1", "G_1", "O_1"]
    fig, ax = plt.subplots(figsize=(7.5, 3.6), facecolor=SURFACE)
    style(ax)
    width = 0.26
    cands = [("A0", "#b9b8b2", "chain only (first names carried)"), ("S", COLOR["S"], "S"),
             ("G", COLOR["G"], "G")]
    for j, (cand, color, label) in enumerate(cands):
        vals = []
        for trio in trios:
            s = ego[(ego.candidate == cand) & ego.recording.str.startswith(trio)]
            vals.append(s.wrong_pct.mean() if len(s) else float("nan"))
        xs = [i + (j - 1) * (width + 0.02) for i in range(len(trios))]
        ax.bar(xs, vals, width, color=color, label=label, edgecolor=SURFACE, linewidth=2)
        for xi, v in zip(xs, vals, strict=True):
            if v == v:
                ax.text(xi, v + 1.5, f"{v:.1f}%" if v >= 1 else f"{v:.2f}%", ha="center",
                        color=INK, fontsize=8)
    ax.set_xticks(range(len(trios)), [f"{t_} ({'2 rec.' if t_ == 'E_1' else '3 rec.'})"
                                       for t_ in trios], fontsize=9)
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
    figure_accuracy(t[t.candidate.isin(["S", "G"])], out / "identity_accuracy_per_recording.png")
    figure_trio(t, out / "chain_vs_appearance_per_trio.png")
    print(out)


if __name__ == "__main__":
    main()
