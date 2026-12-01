"""Where do the G8 quick-circle / attack detectors disagree with BORIS, and why?

Three steps on a run of :mod:`scripts.analysis.behavior_g8` (frame scores already on disk):

``candidates``
    Turns the scores into machine runs and BORIS bouts and lists every disagreement:

    * **FN**: a BORIS bout of the pair, fewer than half of its usable frames detected (v8's rule);
    * **FP**: a machine run touching no BORIS frame of the class but at least one "none" frame
      (v8's false alarm);
    * **FP_other**: a machine run that lies only on frames where BORIS has *another* behaviour of
      the pair (follow, approach, chase, display...). v8 did not score these (label -1); they are
      listed because they are exactly where a criterion difference would show;
    * **TP**: found BORIS bouts, a random sample, as controls for the blind review.

    Every candidate carries label-free context from the tracks (distances, speeds, how much of it
    is review-blocked) and the BORIS behaviours around it. The review order is a seeded shuffle
    stratified by target and kind, so any prefix of the queue is a balanced sample.

``sweep``
    Bouts found against false-alarm runs per pair-minute over a grid of threshold, score
    smoothing and minimum run duration, from the cross-fitted / held-out raw scores. BORIS is the
    reference here; after the review, ``summary`` repeats it with the reviewed corrections.

``summary``
    Reads the review labels written by :mod:`scripts.analysis.behavior_fpfn_gui` and writes the
    cause tables, the context comparison and the sweep against corrected labels.

::

    .venv\\Scripts\\python.exe -m scripts.analysis.behavior_fpfn candidates --run <g8 run folder>
    .venv\\Scripts\\python.exe -m scripts.analysis.behavior_fpfn sweep --run <g8 run folder>
    .venv\\Scripts\\python.exe -m scripts.analysis.behavior_fpfn summary --run <g8 run folder>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

FPS = 166.0
TARGETS = ("qc", "att")
TARGET_NAME = {"qc": "quick circle", "att": "attack"}
EVAL_COPIES = {"qc": [0, 1], "att": [0]}
PAIR_OF_COPY = {("qc", 0): "M1->F", ("qc", 1): "M2->F", ("att", 0): "M1<->M2"}
SEED = 20261124
TP_CONTROLS = 20          # found BORIS bouts per target shown blind among the disagreements
FP_OTHER_MAX = 40         # FP_other runs per target in the queue (all are listed in the table)
PAD_S = {"qc": 1.0, "att": 1.0}
MIN_OVERLAP = 0.5         # v8: a bout is found when at least half of its usable frames are detected
FPFN_DIR = "fpfn"
# Labels written by the GUI.
Q1 = {"yes": "behaviour present, clear", "partial": "present but incomplete / borderline",
      "other": "no: a different interaction", "none": "no: nothing between these fish",
      "cant": "cannot judge (video / tracking)"}


def runs(mask: np.ndarray) -> np.ndarray:
    """``(n, 2)`` half-open runs of ``mask``."""
    d = np.diff(np.r_[0, np.asarray(mask, np.int8), 0])
    return np.c_[np.flatnonzero(d == 1), np.flatnonzero(d == -1)]


def merge_runs(r: np.ndarray, gap: int) -> np.ndarray:
    if len(r) == 0 or gap <= 0:
        return r
    out = [list(r[0])]
    for a, b in r[1:]:
        if a - out[-1][1] <= gap:
            out[-1][1] = b
        else:
            out.append([a, b])
    return np.asarray(out, dtype=np.int64)


def load_scores(run: Path) -> dict[str, dict]:
    out = {}
    for p in sorted(run.glob("scores__*.npz")):
        with np.load(p, allow_pickle=False) as z:
            out[str(z["experiment"])] = {k: z[k] for k in z.files}
    if not out:
        raise SystemExit(f"no scores__*.npz in {run}")
    return out


def thresholds(run: Path) -> dict:
    return json.loads((run / "thresholds.json").read_text(encoding="utf-8"))["thresholds"]


def smooth_block(x: np.ndarray, window: int) -> np.ndarray:
    """Centred moving mean (NaN ignored, ``min_periods=1``), as ``P4.rolling_mean_blocks`` on one block."""
    if window <= 1:
        return np.asarray(x, float).copy()
    return pd.Series(np.asarray(x, float)).rolling(int(window), center=True, min_periods=1).mean().to_numpy()


def classify(y: np.ndarray, yb: np.ndarray, valid: np.ndarray, pred: np.ndarray):
    """Machine runs and BORIS bouts of one block, with v8's bookkeeping.

    Returns ``(machine, bouts)``: machine rows (a, b, kind, n_pos, n_neg, n_other, n_invalid) and
    bout rows (a, b, usable, detected_frac, found).
    """
    machine = []
    for a, b in runs(pred):
        seg = y[a:b]
        n_pos, n_neg = int((seg == 1).sum()), int((seg == 0).sum())
        n_other = int(((seg == -1) & valid[a:b]).sum())
        n_invalid = int((~valid[a:b]).sum())
        if n_pos:
            kind = "TP_run"
        elif n_neg:
            kind = "FP"
        elif n_other:
            kind = "FP_other"
        else:
            kind = "invalid_only"
        machine.append((int(a), int(b), kind, n_pos, n_neg, n_other, n_invalid))
    bouts = []
    for a, b in runs(yb == 1):
        use = y[a:b] == 1
        usable = int(use.sum())
        if usable == 0:
            continue
        frac = float(pred[a:b][use].mean())
        bouts.append((int(a), int(b), usable, frac, bool(frac >= MIN_OVERLAP)))
    return machine, bouts


# ---------------------------------------------------------------- BORIS context
def boris_bouts(experiment: str) -> pd.DataFrame:
    from scripts.analysis import microstate as M

    M.require_access = lambda *_a, **_k: None
    return M.bouts_of(experiment)


def boris_around(bouts: pd.DataFrame, f0: int, f1: int, pad: int) -> str:
    near = bouts[(bouts.end >= f0 - pad) & (bouts.start <= f1 + pad)]
    return "; ".join(f"{r.who} {str(r.behavior).lower()}" for r in near.itertuples())


# ---------------------------------------------------------------- candidates
CONTEXT_COLS = ["fD", "rD", "mD", "Fsp", "fsp", "rsp", "fdz", "rot", "dmin", "turn"]


def candidates(run: Path) -> pd.DataFrame:
    S = load_scores(run)
    thr = thresholds(run)
    rng = np.random.default_rng(SEED)
    rows = []
    for e, z in S.items():
        bouts = boris_bouts(e)
        frames = z["frame"]
        for target in TARGETS:
            t = float(thr[target]["threshold"])
            pad = int(round(PAD_S[target] * FPS))
            for c in EVAL_COPIES[target]:
                m = z["copy"] == c
                fr = frames[m]
                y, yb, valid = z[f"y_{target}"][m], z[f"yb_{target}"][m], z["valid"][m]
                sm = z[f"smooth_{target}"][m]
                pred = sm >= t
                machine, bts = classify(y, yb, valid, pred)
                ctx = {k: z[k][m] for k in CONTEXT_COLS}

                def context(a, b, ctx=ctx, pad=pad, valid=valid):
                    out = {}
                    for k, v in ctx.items():
                        seg = v[a:b]
                        out[f"ctx_{k}"] = float(np.nanmedian(seg)) if np.isfinite(seg).any() else np.nan
                    out["ctx_min_fD"] = float(np.nanmin(ctx["fD"][a:b])) if np.isfinite(ctx["fD"][a:b]).any() else np.nan
                    out["ctx_min_mD"] = float(np.nanmin(ctx["mD"][a:b])) if np.isfinite(ctx["mD"][a:b]).any() else np.nan
                    lo, hi = max(a - pad, 0), min(b + pad, len(valid))
                    out["blocked_frac_clip"] = float((~valid[lo:hi]).mean())
                    return out

                base = {"experiment": e, "split": str(z["split"]), "target": target, "copy": int(c),
                        "pair": PAIR_OF_COPY[(target, c)], "threshold": t}
                for a, b, kind, n_pos, n_neg, n_other, n_inv in machine:
                    if kind not in ("FP", "FP_other"):
                        continue
                    rows.append({**base, "kind": kind, "frame_start": int(fr[a]), "frame_end": int(fr[b - 1]),
                                 "duration_s": round((b - a) / FPS, 3), "score_max": float(np.nanmax(sm[a:b])),
                                 "detected_frac": 1.0, "boris_frames_pos": n_pos, "none_frames": n_neg,
                                 "other_frames": n_other, "invalid_frames": n_inv, **context(a, b),
                                 "boris_around": boris_around(bouts, int(fr[a]), int(fr[b - 1]), pad)})
                for a, b, usable, frac, found in bts:
                    rows.append({**base, "kind": "TP" if found else "FN", "frame_start": int(fr[a]),
                                 "frame_end": int(fr[b - 1]), "duration_s": round((b - a) / FPS, 3),
                                 "score_max": float(np.nanmax(sm[a:b])), "detected_frac": round(frac, 3),
                                 "boris_frames_pos": usable, "none_frames": 0, "other_frames": 0,
                                 "invalid_frames": int((~valid[a:b]).sum()), **context(a, b),
                                 "boris_around": boris_around(bouts, int(fr[a]), int(fr[b - 1]), pad)})
    df = pd.DataFrame(rows)
    df.insert(0, "candidate_id", [f"{r.target}-{r.experiment.split('_', 1)[1][:-5]}-{r.copy}-{r.frame_start}"
                                  for r in df.itertuples()])
    # review queue: all FP and FN, a capped random share of FP_other, a few TP controls; shuffled per target,
    # interleaved so that every prefix holds both targets and every kind in proportion.
    queue = []
    for target in TARGETS:
        d = df[df.target == target]
        parts = [d[d.kind == "FP"], d[d.kind == "FN"],
                 d[d.kind == "FP_other"].sample(n=min(FP_OTHER_MAX, int((d.kind == "FP_other").sum())),
                                                 random_state=SEED),
                 d[d.kind == "TP"].sample(n=min(TP_CONTROLS, int((d.kind == "TP").sum())), random_state=SEED)]
        q = pd.concat(parts)
        q = q.iloc[rng.permutation(len(q))]
        queue.append(list(q.candidate_id))
    order, i = [], 0
    while any(queue):
        for q in queue:
            if q:
                order.append(q.pop(0))
        i += 1
    rank = {cid: k for k, cid in enumerate(order)}
    df["review_order"] = df.candidate_id.map(rank).astype("Int64")
    df["clip_start"] = df.frame_start - (df.target.map(PAD_S) * FPS).round().astype(int)
    df["clip_end"] = df.frame_end + (df.target.map(PAD_S) * FPS).round().astype(int)
    return df.sort_values(["review_order", "target", "experiment", "frame_start"], na_position="last")


# ---------------------------------------------------------------- sweep
def sweep_table(S: dict, thr: dict, corrections: dict | None = None) -> pd.DataFrame:
    """Bouts found and false-alarm runs over a parameter grid.

    ``corrections`` (from the review) maps ``(experiment, target, copy)`` to frame ranges that are
    added as positives (an FP the reviewer saw as the behaviour) or removed (a BORIS bout the
    reviewer saw as not the behaviour).
    """
    grids = {"qc": {"smooth": [31, 62, 124, 186, 248], "min_s": [0.0, 0.25, 0.5, 0.75, 1.0], "gap_s": [0.0, 0.5]},
             "att": {"smooth": [1, 3, 5, 9, 17], "min_s": [0.0, 0.03, 0.06, 0.1], "gap_s": [0.0, 0.1]}}
    rows = []
    for target in TARGETS:
        g = grids[target]
        base_thr = float(thr[target]["threshold"])
        mults = np.round(np.geomspace(0.4, 2.5, 15), 3)
        for e, z in S.items():
            group = "K" if "_K_" in e else "P"
            for c in EVAL_COPIES[target]:
                m = z["copy"] == c
                y = z[f"y_{target}"][m].copy()
                yb = z[f"yb_{target}"][m].copy()
                valid = z["valid"][m]
                fr = z["frame"][m]
                if corrections:
                    for (f0, f1, sign) in corrections.get((e, target, c), []):
                        sel = (fr >= f0) & (fr <= f1)
                        if sign > 0:
                            y[sel & valid] = 1
                            yb[sel] = 1
                        else:
                            y[sel & (y == 1)] = -1
                            yb[sel & (yb == 1)] = 0
                raw = z[f"score_{target}"][m].astype(float)
                minutes = float((y >= 0).sum() / FPS / 60.0)
                for w in g["smooth"]:
                    sm = smooth_block(raw, w)
                    for mult in mults:
                        pred0 = sm >= base_thr * mult
                        for min_s in g["min_s"]:
                            for gap_s in g["gap_s"]:
                                r = merge_runs(runs(pred0), int(round(gap_s * FPS)))
                                keep = (r[:, 1] - r[:, 0]) >= max(1, int(round(min_s * FPS))) if len(r) else []
                                pred = np.zeros(len(pred0), bool)
                                for a, b in (r[keep] if len(r) else []):
                                    pred[a:b] = True
                                machine, bts = classify(y, yb, valid, pred)
                                fa = sum(1 for x in machine if x[2] == "FP")
                                runs_eval = sum(1 for x in machine if x[2] in ("FP", "TP_run"))
                                rows.append({"target": target, "experiment": e, "group": group, "split": str(z["split"]),
                                             "copy": c, "smooth": w, "thr_mult": float(mult),
                                             "threshold": base_thr * float(mult), "min_s": min_s, "gap_s": gap_s,
                                             "bouts": len(bts), "found": sum(1 for x in bts if x[4]),
                                             "false_alarms": fa, "runs_scored": runs_eval, "pair_minutes": minutes})
    return pd.DataFrame(rows)


def sweep_summary(tab: pd.DataFrame) -> pd.DataFrame:
    keys = ["target", "smooth", "thr_mult", "threshold", "min_s", "gap_s"]
    agg = tab.groupby(keys + ["group"], as_index=False)[["bouts", "found", "false_alarms", "runs_scored",
                                                         "pair_minutes"]].sum()
    tot = tab.groupby(keys, as_index=False)[["bouts", "found", "false_alarms", "runs_scored", "pair_minutes"]].sum()
    tot["group"] = "K+P"
    out = pd.concat([agg, tot], ignore_index=True)
    out["recall_bouts"] = out.found / out.bouts.clip(lower=1)
    out["fa_per_pair_min"] = out.false_alarms / out.pair_minutes.clip(lower=1e-9)
    out["run_precision"] = (out.runs_scored - out.false_alarms) / out.runs_scored.clip(lower=1)
    return out


def sweep_figure(summ: pd.DataFrame, path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shown = {"qc": ([62, 124, 248], [0.0, 0.5, 1.0]), "att": ([1, 5, 17], [0.0, 0.03, 0.06])}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, target in zip(axes, TARGETS, strict=True):
        d = summ[(summ.target == target) & (summ.group == "K+P") & (summ.gap_s == 0.0)]
        smooths, mins = shown[target]
        for (w, min_s), g in d.groupby(["smooth", "min_s"]):
            if w not in smooths or min_s not in mins:
                continue
            gs = g[g.fa_per_pair_min > 0].sort_values("fa_per_pair_min")   # log axis: no zero
            ls = {0: ":", 1: "--", 2: "-"}[mins.index(min_s)]
            ax.plot(gs.fa_per_pair_min, gs.recall_bouts, ls, marker="o", ms=3,
                    color=f"C{smooths.index(w)}", label=f"smooth {w} fr, min run {min_s:g} s")
        cur = d[(d.thr_mult == 1.0) & (d.smooth == (124 if target == "qc" else 5)) & (d.min_s == 0.0)]
        ax.plot(cur.fa_per_pair_min, cur.recall_bouts, "k*", ms=14, label="v8 setting")
        ax.set_xscale("log")
        ax.set_xlabel("false-alarm runs per pair-minute (log)")
        ax.set_ylabel("BORIS bouts found")
        ax.set_title(f"{TARGET_NAME[target]}: K_1 + P_1, threshold x0.4..x2.5", fontsize=9)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6, ncol=2)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- summary after review
def read_labels(run: Path) -> pd.DataFrame:
    p = run / FPFN_DIR / "review_labels.csv"
    if not p.is_file():
        raise SystemExit(f"no review labels yet: {p}")
    return pd.read_csv(p, dtype=str).fillna("")


REVIEWER_PRESENT = {"yes": True, "partial": True, "other": False, "none": False}   # "cant" is left out


def error_table(cand: pd.DataFrame, labels: pd.DataFrame, blind_only: bool = True) -> pd.DataFrame:
    """TP / FP / FN / TN of the machine and of BORIS, each against the blind reviewer, per target.

    The reviewer's answer is the reference: present = ``yes`` or ``partial``, absent = ``other`` or
    ``none``; ``cant`` items are counted apart. The items are the review queue (all disagreements and
    a few agreeing controls), so these are counts among reviewed candidates, not rates over the
    recordings. ``blind_only`` drops labels saved in browse mode (``blind == "0"``).
    """
    d = cand.merge(labels, on="candidate_id", how="inner")
    if blind_only and "blind" in d.columns:
        d = d[d["blind"].astype(str) != "0"]
    rows = []
    for target in TARGETS:
        t = d[d.target == target]
        cant = int((t.q1 == "cant").sum())
        t = t[t.q1.isin(list(REVIEWER_PRESENT))]
        truth = t.q1.map(REVIEWER_PRESENT).astype(bool)
        says = {"machine": t.kind.isin(["FP", "FP_other", "TP"]), "BORIS": t.kind.isin(["FN", "TP"])}
        for source, s in says.items():
            s = s.astype(bool)
            rows.append({"target": target, "source": source, "reviewed": int(len(t)), "cant_judge": cant,
                         "TP": int((s & truth).sum()), "FP": int((s & ~truth).sum()),
                         "FN": int((~s & truth).sum()), "TN": int((~s & ~truth).sum()),
                         "partial_among_present": int((t.q1 == "partial").sum())})
    return pd.DataFrame(rows)


def summary(run: Path) -> None:
    out = run / FPFN_DIR
    cand = pd.read_csv(out / "candidates.csv")
    lab = read_labels(run)
    tables_first = {"machine_and_boris_vs_reviewer": error_table(cand, lab)}
    d = cand.merge(lab, on="candidate_id", how="inner")
    if d.empty:
        raise SystemExit("no reviewed candidate yet")
    d["machine_says"] = d.kind.isin(["FP", "FP_other", "TP"]).map({True: "yes", False: "no"})
    d.loc[d.kind == "FN", "machine_says"] = "no"
    d["boris_says"] = d.kind.isin(["FN", "TP"]).map({True: "yes", False: "no"})
    d["reviewer_says"] = d.q1.map({"yes": "yes", "partial": "partial", "other": "no", "none": "no", "cant": "?"})

    def cause(r):
        if r.kind in ("FP", "FP_other"):
            return {"yes": "BORIS missed it (annotation incomplete / criterion)",
                    "partial": "borderline behaviour: criterion question",
                    "other": f"machine confused another interaction ({r.q1_other or 'unspecified'})",
                    "none": "machine noise (nothing happening)",
                    "cant": "cannot judge (tracking / view)"}.get(r.q1, "")
        if r.kind == "FN":
            return {"yes": "machine missed a clear behaviour",
                    "partial": "borderline behaviour: criterion question",
                    "other": f"BORIS label doubtful: looks like {r.q1_other or 'another interaction'}",
                    "none": "BORIS label doubtful: nothing seen",
                    "cant": "cannot judge (tracking / view)"}.get(r.q1, "")
        return {"yes": "control agrees", "partial": "control borderline", "other": "control disagrees",
                "none": "control disagrees", "cant": "control: cannot judge"}.get(r.q1, "")

    d["cause"] = d.apply(cause, axis=1)
    tables = dict(tables_first)
    tables["cause_counts"] = d.groupby(["target", "kind", "cause"]).size().rename("n").reset_index()
    tags = d.assign(tag=d.tags.str.split(";")).explode("tag")
    tags = tags[tags.tag.str.strip() != ""]
    tables["tag_counts"] = tags.groupby(["target", "kind", "tag"]).size().rename("n").reset_index()
    tables["by_recording"] = d.groupby(["target", "experiment", "kind", "q1"]).size().rename("n").reset_index()
    ctx = [c for c in cand.columns if c.startswith("ctx_")] + ["duration_s", "score_max", "blocked_frac_clip"]
    tables["context_medians_all_candidates"] = cand.groupby(["target", "kind"])[ctx].median().round(2).reset_index()
    tables["context_medians_by_cause"] = d.groupby(["target", "kind", "cause"])[ctx].median().round(2).reset_index()
    for name, t in tables.items():
        t.to_csv(out / f"summary_{name}.csv", index=False)
    # corrections for the sweep: reviewer "yes"/"partial" on FP -> positive; "other"/"none" on FN -> remove
    corr: dict = {}
    for r in d.itertuples():
        key = (r.experiment, r.target, int(r.copy))
        if r.kind in ("FP", "FP_other") and r.q1 in ("yes", "partial"):
            corr.setdefault(key, []).append((int(r.frame_start), int(r.frame_end), +1))
        if r.kind == "FN" and r.q1 in ("other", "none"):
            corr.setdefault(key, []).append((int(r.frame_start), int(r.frame_end), -1))
    S, thr = load_scores(run), thresholds(run)
    base = sweep_summary(sweep_table(S, thr))
    fixed = sweep_summary(sweep_table(S, thr, corr))
    both = base.merge(fixed, on=["target", "smooth", "thr_mult", "threshold", "min_s", "gap_s", "group"],
                      suffixes=("_boris", "_reviewed"))
    both.to_csv(out / "summary_sweep_boris_vs_reviewed.csv", index=False)
    sweep_figure(fixed, out / "summary_sweep_reviewed.png",
                 f"after review of {len(d)} candidates: FP judged real -> positive, FN judged absent -> removed")
    lines = [f"# FP/FN review summary ({time.strftime('%Y-%m-%d %H:%M')})", "",
             f"Reviewed candidates: {len(d)} of {int(cand.review_order.notna().sum())} in the queue.", "",
             "## Machine and BORIS against the blind reviewer (counts among reviewed candidates, not rates)", "",
             tables["machine_and_boris_vs_reviewer"].to_string(index=False), ""]
    for target in TARGETS:
        lines += [f"## {TARGET_NAME[target]}", ""]
        t = tables["cause_counts"][tables["cause_counts"].target == target]
        lines += [t.drop(columns="target").to_string(index=False) if len(t) else "(none reviewed)", ""]
        cur = both[(both.target == target) & (both.group == "K+P") & (both.thr_mult == 1.0) & (both.min_s == 0.0)
                   & (both.gap_s == 0.0) & (both.smooth == (124 if target == "qc" else 5))]
        if len(cur):
            r = cur.iloc[0]
            lines += [f"v8 setting: bouts found {int(r.found_boris)}/{int(r.bouts_boris)} against BORIS, "
                      f"{int(r.found_reviewed)}/{int(r.bouts_reviewed)} against reviewed labels; false alarms per "
                      f"pair-minute {r.fa_per_pair_min_boris:.3f} -> {r.fa_per_pair_min_reviewed:.3f}.", ""]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["candidates", "sweep", "summary"])
    ap.add_argument("--run", type=Path, required=True, help="folder written by scripts.analysis.behavior_g8")
    args = ap.parse_args()
    out = args.run / FPFN_DIR
    out.mkdir(parents=True, exist_ok=True)
    if args.step == "candidates":
        dest = out / "candidates.csv"
        if dest.exists():
            raise SystemExit(f"{dest} exists: review labels refer to it by candidate_id; do not rebuild it in place")
        df = candidates(args.run)
        df.to_csv(dest, index=False)
        meta = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": SEED, "tp_controls": TP_CONTROLS,
                "fp_other_max": FP_OTHER_MAX, "pad_s": PAD_S, "min_overlap": MIN_OVERLAP,
                "thresholds": thresholds(args.run), "candidates_sha256": sha256(dest),
                "scores": {p.name: sha256(p) for p in sorted(args.run.glob("scores__*.npz"))}}
        (out / "candidates_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(df.groupby(["target", "kind"]).size().to_string())
        print("in review queue:", int(df.review_order.notna().sum()))
    elif args.step == "sweep":
        S, thr = load_scores(args.run), thresholds(args.run)
        tab = sweep_table(S, thr)
        tab.to_csv(out / "sweep_per_recording.csv", index=False)
        summ = sweep_summary(tab)
        summ.to_csv(out / "sweep_summary.csv", index=False)
        sweep_figure(summ, out / "sweep_boris.png", "G8 detectors against BORIS (before review)")
        cur = summ[(summ.thr_mult == 1.0) & (summ.min_s == 0.0) & (summ.gap_s == 0.0)
                   & (((summ.target == "qc") & (summ.smooth == 124)) | ((summ.target == "att") & (summ.smooth == 5)))]
        print(cur[["target", "group", "bouts", "found", "recall_bouts", "false_alarms", "fa_per_pair_min",
                   "run_precision"]].round(3).to_string(index=False))
    else:
        summary(args.run)


if __name__ == "__main__":
    main()
