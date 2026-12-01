"""Figure: how the appearance model names the fish against how the human ID-pass named them, over a window.

``python -m scripts.review.appearance_figure <package> --appearance <package>/appearance/<run> --start-s 1400 --end-s 1530``

Rows (shared time axis): the names the ledger puts on each package track (default the human ID-pass,
``--ledger-dir`` another ledger), with its unusable ranges hatched; the appearance model's majority
vote per 0.25 s on each track (``id_correct.appearance_bins``); whether the two agree; the distance
between the two tracks the disagreement involves (contacts are where a tracker can exchange fish).
Below: the model's reference crops of F, M1 and M2, and the crops it saw of the disputed tracks at
three moments (before, inside, after the window's disagreement). Names are written on every band,
so the figure does not rely on colour alone. Writes ``<appearance folder>/figures/<recording>_<a>-<b>s.png``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from scripts.review import id_correct as C, id_segments as S  # noqa: E402
from scripts.review.appearance_evidence import VIEWS, npz_memmap  # noqa: E402
from scripts.review.id_names import load_ledger_names  # noqa: E402

COLOURS = {"F": "#e04646", "M1": "#2f8fe0", "M2": "#e0a800"}       # the review GUIs' F / M1 / M2
AGREE, DISAGREE, NONE = "#3fa34d", "#d03cc0", "#ececec"


def bands(ax, t, labels, title, fish_ids, min_label_s=4.0):
    """One horizontal band per track, coloured and labelled by its name per time step."""
    for k in range(3):
        lab = labels[:, k]
        edges = np.flatnonzero(np.diff(lab)) + 1
        for a, b in zip(np.r_[0, edges], np.r_[edges, len(lab)]):
            if lab[a] < 0:
                continue
            name = C.LABELS[lab[a]]
            ax.axvspan(t[a], t[b - 1], ymin=(2 - k) / 3 + 0.04, ymax=(3 - k) / 3 - 0.04, color=COLOURS[name], lw=0)
            if t[b - 1] - t[a] >= min_label_s:
                ax.text((t[a] + t[b - 1]) / 2, 2.5 - k, name, ha="center", va="center", fontsize=9, color="white",
                        weight="bold")
    ax.set_ylim(0, 3)
    ax.set_yticks([2.5, 1.5, 0.5], fish_ids)
    ax.set_title(title, loc="left", fontsize=10)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(left=False)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("package", type=Path)
    ap.add_argument("--appearance", type=Path, required=True)
    ap.add_argument("--ledger-dir", type=Path, default=None, help="default <package>/id_pass (the human ID-pass)")
    ap.add_argument("--start-s", type=float, required=True)
    ap.add_argument("--end-s", type=float, required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    pkg, ledger = args.package, args.ledger_dir or args.package / "id_pass"
    app = C.Appearance.load(args.appearance)
    with np.load(pkg / "review_data.npz") as z:
        frames = z["frames"].astype(int)
        fish_ids = [str(f) for f in z["fish_ids"]]
        xyz = z["xyz"].astype(float)
    fps = float(__import__("json").loads((pkg / "review_manifest.json").read_text(encoding="utf-8"))["fps"])
    names = load_ledger_names(ledger, fish_ids, frames)
    bins = C.appearance_bins(app, int(frames[0]), fps)
    codes = C.agreement_codes(bins, names.label, int(frames[0]))
    runs = C.disagreement_runs(bins, codes, fps, names.label, int(frames[0]))
    a, b = int(args.start_s * fps), int(args.end_s * fps)
    t = frames[a:b] / fps
    in_bins = (bins["start"] >= a) & (bins["start"] < b)
    bt = bins["start"][in_bins] / fps
    major = bins["major"][in_bins]
    inside = [r for r in runs if r["end"] >= a and r["start"] <= b]
    pair = [0, 1]
    if inside:
        moved = [k for k in range(3) if inside[0]["perm"][k] != names.label[inside[0]["start"], k]]
        pair = moved[:2] if len(moved) >= 2 else pair

    fig = plt.figure(figsize=(13, 10.5), dpi=110)
    gs = fig.add_gridspec(6, 1, height_ratios=[1.1, 1.1, 0.35, 1.0, 0.15, 2.6], hspace=0.55)
    ax1 = fig.add_subplot(gs[0])
    bands(ax1, t, names.label[a:b], f"Human ID-pass ({ledger.name}): name the reviewer put on each track "
          "(hatched: frames the review left unusable)", fish_ids)
    for lo, hi in S.runs_of(names.unusable[a:b] | ~names.verified[a:b]):
        ax1.axvspan(t[lo], t[hi - 1], color="none", hatch="////", edgecolor="#555555", lw=0)
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    bands(ax2, np.r_[bt, bt[-1] + bins["step"] / fps] if len(bt) else bt,
          np.r_[major, major[-1:]] if len(major) else major,
          f"Appearance model ({app.run_name}): majority vote of each track's crops per 0.25 s (blank: no crops)",
          fish_ids)
    ax3 = fig.add_subplot(gs[2], sharex=ax1)
    for x, c in zip(bt, codes[in_bins]):
        ax3.axvspan(x, x + bins["step"] / fps, color={1: AGREE, 2: DISAGREE}.get(int(c), NONE), lw=0)
    ax3.set_yticks([])
    ax3.set_title("Agreement: green appearance = human names, magenta = they differ, grey = not enough crops",
                  loc="left", fontsize=10)
    ax4 = fig.add_subplot(gs[3], sharex=ax1)
    d = np.linalg.norm(xyz[a:b, pair[0]] - xyz[a:b, pair[1]], axis=1)
    ax4.plot(t, d, color="#333333", lw=1.2)
    ax4.axhline(15, color="#888888", lw=1, ls="--")
    ax4.text(t[0], 16, "15 mm: danger threshold of the ID-pass", fontsize=8, color="#555555", va="bottom")
    ax4.set_ylabel("mm")
    ax4.set_ylim(0, min(250, np.nanmax(d) * 1.05 if np.isfinite(d).any() else 250))
    ax4.set_title(f"Distance between {fish_ids[pair[0]]} and {fish_ids[pair[1]]} (the tracks whose names differ)",
                  loc="left", fontsize=10)
    ax4.set_xlabel("recording time (s)")
    for ax in (ax1, ax2, ax3, ax4):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for r in inside:
            plan = C.appearance_plan(r, names.label, xyz, int(frames[0]), fps)
            for f in (plan["start"], plan["end"]):
                if a <= f < b:
                    ax.axvline(f / fps, color=DISAGREE, lw=1, ls=":")
    ax1.set_xlim(t[0], t[-1])
    # crops
    sub = gs[5].subgridspec(1, 2, width_ratios=[1.0, 1.25], wspace=0.08)
    axg = fig.add_subplot(sub[0])
    tiles = []
    for j in range(3):
        tiles.append(np.concatenate([app.gallery[j, 0, i] for i in range(6)], axis=1))
    axg.imshow(np.concatenate(tiles, axis=0)[:, :, ::-1])
    axg.set_yticks([32 + 64 * j for j in range(3)], C.LABELS)
    axg.set_xticks([])
    axg.set_title("The model's reference crops of each fish (top view)", loc="left", fontsize=10)
    axc = fig.add_subplot(sub[1])
    moments = ([("before", inside[0]["start"] - int(8 * fps)), ("inside", (inside[0]["start"] + inside[0]["end"]) // 2),
                ("after", inside[0]["end"] + int(8 * fps))] if inside else
               [("start", a), ("middle", (a + b) // 2), ("end", b - 1)])
    # Move each moment to the nearest frame where every view has a crop of both tracks.
    full = (app.crop_row[:, :, pair] >= 0).all(axis=(0, 2))
    ok = np.flatnonzero(full[a:b]) + a
    if len(ok):
        moments = [(name, int(ok[np.argmin(np.abs(ok - f))])) for name, f in moments]
    crops = {key: npz_memmap(Path(p), "crops") for key, p in app.record["crop_files"].items() if Path(p).is_file()}
    rows, ylabels = [], []
    for k in pair:
        row = []
        for _name, f in moments:
            r = int(0.3 * fps)
            got = np.zeros((64, 64 * 3, 3), np.uint8)
            for v in range(3):
                idx = np.flatnonzero(app.crop_row[v, f - r:f + r + 1, k] >= 0)
                if len(idx):
                    i = idx[np.argmin(np.abs(idx - r))]
                    part = app.crop_part[v, f - r + i, k]
                    arr = crops.get(f"{'clean' if part == 0 else 'clean_warning'}/{VIEWS[v]}.npz")
                    if arr is not None:
                        got[:, 64 * v:64 * v + 64] = arr[int(app.crop_row[v, f - r + i, k])]
            row.append(got)
            row.append(np.full((64, 8, 3), 255, np.uint8))
        rows.append(np.concatenate(row[:-1], axis=1))
        lab_h = C.LABELS[names.label[moments[1][1], k]]
        major_k = bins["major"][min(moments[1][1] // bins["step"], len(bins["major"]) - 1), k]
        ylabels.append(f"{fish_ids[k]}\nhuman: {lab_h}\nappearance: {C.LABELS[major_k] if major_k >= 0 else '-'}")
    axc.imshow(np.concatenate(rows, axis=0)[:, :, ::-1])
    axc.set_yticks([32 + 64 * i for i in range(len(pair))], ylabels, fontsize=8)
    axc.set_xticks([96 + 200 * i for i in range(3)], [f"{n} ({f / fps:.0f} s)" for n, f in moments], fontsize=8)
    axc.set_title("Crops the model saw of the disputed tracks (top | side 1 | side 2); names at 'inside'",
                  loc="left", fontsize=10)
    exp = pkg.parent.name
    fig.suptitle(f"{exp}: appearance identity against the human ID-pass, {args.start_s:g}-{args.end_s:g} s",
                 x=0.01, ha="left", fontsize=12, weight="bold")
    out = args.out or Path(app.folder) / "figures" / f"{exp}_{args.start_s:g}-{args.end_s:g}s.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
