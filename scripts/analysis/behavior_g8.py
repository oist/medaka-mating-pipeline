"""Frame scores of the v8 continuous detectors (G8+rot = quick circle, G8+seq = attack) on K-1 and P-1.

Reproduces, outside the notebook, exactly the G8 path of
``archive/notebooks/experiment_workflows/20261110_KP_trio_focalB_discrete_continuous_v8.ipynb``:
same recordings, cleaning (v3b parameters), variables, gradient-boosting settings and class
weights, smoothing and train-F1 threshold. Nothing is re-tuned here. The point is to have the
machine's decisions on disk, frame by frame, so its false alarms and misses can be watched.

Scores are always out of sample:

* training recordings (K_1_1, K_1_2, P_1_1, P_1_2): cross-fitted, each scored by a model fitted on
  the other three (the scores v8 used to choose the threshold);
* test recordings (K_1_3, P_1_3): the model fitted on all four training recordings.

Repeated days of the same trio sit on both sides of that split (as in v8), so "out of sample" is
across recordings, not across fish.

The run checks itself against the numbers v8 printed (cross-fitted train F1 and threshold); a
difference is reported, not hidden.

::

    .venv\\Scripts\\python.exe -m scripts.analysis.behavior_g8 [--run-name 20261124_g8_fpfn]

Output: ``<runs_dir>/behavior_features/outputs/<run>/`` with one ``scores__<experiment>.npz`` per
recording, ``thresholds.json`` and ``provenance.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

from scripts.analysis import microstate as M
from scripts.analysis import pair_state4d as P4
from scripts.analysis import trio_state as TS
from scripts.analysis.behavior_dataset import resolve_roots

# ---------------------------------------------------------------- v8 parameters (verbatim)
TRAIN = ["20251225_K_1_1_FCMC", "20251225_K_1_2_FCMC", "20260112_P_1_1_FCMC", "20260113_P_1_2_FCMC"]
TEST = ["20251225_K_1_3_FCMC", "20260112_P_1_3_FCMC"]
LABEL_CLASSES = {"wrap": ["wrap"], "qc": ["quick circle", "incomplete qc", "courtship"],
                 "att": ["attack", "attempted att", "dash"]}
COPIES = [("M1", "M2"), ("M2", "M1")]
EVAL_COPIES = {"qc": [0, 1], "att": [0]}
ROT_WINDOW_S = 0.5
SEQ_SMOOTH_WINDOW = 5
SEQ_WINDOW_S = 0.1
SEQ = ["lead", "who", "dmin", "tmin", "turn", "dsp"]
RIV = ["rD", "rdz", "rthF", "rthM", "rsp"]
MMV = ["mD", "mthf", "mthr"]
ANGLES = ["fthF", "fthM", "rthF", "rthM", "mthf", "mthr"]
G_FEATURES = {
    "qc": ["fD", "fdz", "fthF", "fthM", "fsp", "Fsp", "rot"] + RIV + MMV,
    "att": ["mDxy", "mdz", "mthf", "mthr", "fsp", "rsp"] + SEQ + ["fD", "rD", "Fsp"],
}
G_PARAMS = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1.0,
                early_stopping=False, random_state=0)
CLASS_WEIGHT = {"qc": None, "att": "balanced"}   # chosen in v8 by LOEO AP on train
SMOOTH = {"qc": 124, "att": 5}
# v3b cleaning (20261108_pair_state6d_clean_sw11_v3b, parameter cell)
V3B = {"MIN_XY_MM": 1.0, "HEAD_PEC_MAX_MM": 12.0, "PEC_TAIL_MAX_MM": 25.0, "FILL_LIMIT": 5, "SMOOTH_WINDOW": 11,
       "SG_ORDER": 2, "SPEED_HALF_WINDOW": 3}
# What v8 printed for G8 (cross-fitted train F1, threshold), used as a reproduction check.
V8_REFERENCE = {"qc": (0.479, 0.1720), "att": (0.434, 0.8309)}
TARGETS = ("qc", "att")
FISH_IX = {f: i for i, f in enumerate(P4.FISH)}
# Context columns saved with the scores (copy-specific; see trio_state.trio_variables).
CONTEXT = ["fD", "fdz", "fsp", "rD", "rdz", "rsp", "mD", "Fsp", "rot", "mDxy", "mdz", "dmin", "turn", "lead", "who"]


def _allow(experiment, final):
    if experiment not in TRAIN + TEST:
        raise PermissionError(f"{experiment} is not part of this run")


M.require_access = _allow


def clean_nodes(tr: dict, window: int) -> np.ndarray:
    nodes = np.array(tr["named"], dtype=np.float64, copy=True)
    blocked = np.asarray(tr["blocked"], dtype=bool)
    hp = np.linalg.norm(nodes[:, :, P4.HEAD] - nodes[:, :, P4.PEC], axis=-1)
    pt = np.linalg.norm(nodes[:, :, P4.PEC] - nodes[:, :, P4.TAIL], axis=-1)
    bad = (np.isfinite(hp) & (hp > V3B["HEAD_PEC_MAX_MM"])) | (np.isfinite(pt) & (pt > V3B["PEC_TAIL_MAX_MM"]))
    nodes[bad] = np.nan
    nodes = M.fill_gaps(nodes, V3B["FILL_LIMIT"], blocked)
    return P4.smooth_tracks(nodes, window, V3B["SG_ORDER"])


def _win(x: np.ndarray, w: int) -> np.ndarray:
    h = w // 2
    xp = np.concatenate([np.full(h, np.nan), x, np.full(h, np.nan)])
    return sliding_window_view(xp, w + 1)


def seq_variables(nodes: np.ndarray, fps: float, f: str, r: str, w: int) -> dict[str, np.ndarray]:
    """v7b/v8 attack time-order variables (verbatim from the v8 notebook, Step 0c)."""
    i_f, i_r = FISH_IX[f], FISH_IX[r]
    pf, pr = nodes[:, i_f, P4.PEC], nodes[:, i_r, P4.PEC]
    vel = lambda p: np.gradient(p, axis=0) * fps  # noqa: E731
    u = pr - pf
    dist = np.linalg.norm(u, axis=1)
    u = u / np.where(dist > 0, dist, np.nan)[:, None]
    app_f = np.sum(vel(pf) * u, axis=1)
    app_r = -np.sum(vel(pr) * u, axis=1)
    hr = nodes[:, i_r, P4.HEAD, :2] - nodes[:, i_r, P4.PEC, :2]
    head_r = np.unwrap(np.nan_to_num(np.arctan2(hr[:, 1], hr[:, 0])))
    head_r[~np.isfinite(hr).all(axis=1)] = np.nan
    sp_r = np.linalg.norm(vel(pr), axis=1)
    h = w // 2
    Wd, Wf, Wr = _win(dist, w), _win(app_f, w), _win(app_r, w)
    ok = np.isfinite(Wd).all(axis=1) & np.isfinite(Wf).all(axis=1) & np.isfinite(Wr).all(axis=1)
    lead = np.nanmax(Wf[:, :h + 1], axis=1)
    who = lead - np.nanmax(Wr[:, :h + 1], axis=1)
    k = np.nanargmin(np.where(np.isfinite(Wd), Wd, np.inf), axis=1)
    dmin = Wd[np.arange(len(k)), k]
    tmin = (k - h) / max(h, 1)
    idx = np.arange(len(dist)) - h + k
    after = idx[:, None] + np.arange(h + 1)[None, :]
    inside = (after >= 0) & (after < len(dist))
    aa = np.clip(after, 0, len(dist) - 1)
    hd = np.where(inside, head_r[aa], np.nan)
    sp = np.where(inside, sp_r[aa], np.nan)
    turn = np.degrees(np.nanmax(np.abs(hd - hd[:, :1]), axis=1))
    dsp = np.nanmax(sp - sp[:, :1], axis=1)
    ok &= inside.all(axis=1) & np.isfinite(hd).all(axis=1) & np.isfinite(sp).all(axis=1)
    out = {"lead": lead, "who": who, "dmin": dmin, "tmin": tmin, "turn": turn, "dsp": dsp}
    return {k_: np.where(ok, x, np.nan).astype(np.float32) for k_, x in out.items()}


def experiment_rows(e: str) -> tuple[list[dict], float, dict]:
    """Variables and labels per copy (focal male = M1 / M2), as v8 Step 0 / 0c (G8 columns only)."""
    tr = M.load_trial(e, final=True)
    fps = float(tr["fps"])
    frames = np.asarray(tr["frames"], np.int64)
    blocked = np.asarray(tr["blocked"], dtype=bool)
    nodes = clean_nodes(tr, V3B["SMOOTH_WINDOW"])
    speed = np.column_stack([P4.fish_speed(nodes[:, i, P4.PEC], fps, V3B["SPEED_HALF_WINDOW"]) for i in range(3)])
    seq_nodes = clean_nodes(tr, SEQ_SMOOTH_WINDOW)
    bouts = M.bouts_of(e)
    w_rot = max(2, int(round(ROT_WINDOW_S * fps / 2)) * 2)
    w_seq = max(2, int(round(SEQ_WINDOW_S * fps / 2)) * 2)
    out = []
    for ci, (f, r) in enumerate(COPIES):
        v = TS.trio_variables(nodes, speed, f, r, V3B["MIN_XY_MM"])
        vm, flip = TS.mirror(v)
        row = {k: np.asarray(x, np.float32) for k, x in vm.items()}
        row["rot"] = TS.line_rotation(nodes, f, w_rot, V3B["MIN_XY_MM"]).astype(np.float32)
        pa, pb = nodes[:, FISH_IX[f], P4.PEC], nodes[:, FISH_IX[r], P4.PEC]
        row["mDxy"] = np.linalg.norm(pb[:, :2] - pa[:, :2], axis=1).astype(np.float32)
        row["mdz"] = (pa[:, 2] - pb[:, 2]).astype(np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            row.update(seq_variables(seq_nodes, fps, f, r, w_seq))
        need = ["fD", "fdz", "fsp", "rD", "rdz", "rsp", "mD", "Fsp"]
        valid = ~blocked & np.all([np.isfinite(v[k]) for k in need], axis=0)
        lab_qc = P4.base_class(P4.pair_frame_labels(bouts, "F", f, frames, LABEL_CLASSES, directed=True))
        lab_att = P4.base_class(P4.pair_frame_labels(bouts, f, r, frames, LABEL_CLASSES, directed=True))
        y_qc, y_att = P4.detection_target(lab_qc, "qc"), P4.detection_target(lab_att, "att")
        row["yb_qc"], row["yb_att"] = y_qc.copy(), y_att.copy()
        y_qc[~valid] = -1
        y_att[~valid] = -1
        row.update({"valid": valid, "blocked": blocked, "y_qc": y_qc, "y_att": y_att, "flip": flip,
                    "frame": frames, "copy": np.full(len(frames), ci, np.int8)})
        out.append(row)
    info = {"experiment": e, "fps": fps, "frames": len(frames), "usable_frac": float((~blocked).mean()),
            "package": str(tr["package"]), "analysis_start": int(tr["analysis_start"])}
    return out, fps, info


def build_set(exps: list[str]) -> tuple[dict, dict, list[dict]]:
    parts, fps_of, info = [], {}, []
    for ei, e in enumerate(exps):
        t0 = time.time()
        rows, fps, inf = experiment_rows(e)
        fps_of[e] = fps
        for row in rows:
            row["exp"] = np.full(len(row["frame"]), ei, np.int16)
            parts.append(row)
        info.append(inf)
        print(f"  {e}: {inf['frames']} frames, usable {100 * inf['usable_frac']:.1f}% ({time.time() - t0:.0f} s)",
              flush=True)
    D = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    D["block"] = D["exp"].astype(np.int64) * 10 + D["copy"].astype(np.int64)
    D["exp_names"] = list(exps)
    return D, fps_of, info


def g_matrix(D: dict, target: str) -> np.ndarray:
    cols = []
    for k in G_FEATURES[target]:
        x = D[k].astype(np.float32)
        cols.append(x)
        if k in ANGLES:
            cols.append(np.cos(x))
    return np.column_stack(cols)


def g_model(target: str) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(class_weight=CLASS_WEIGHT[target], **G_PARAMS)


def cross_fitted(D: dict, X: np.ndarray, y: np.ndarray, target: str) -> np.ndarray:
    """Each training recording scored by a model fitted on the other ones (v8 ``cv_scores``)."""
    s = np.full(len(y), np.nan)
    for ei in range(len(D["exp_names"])):
        ho = D["exp"] == ei
        rows = ~ho & (y >= 0) & D["valid"]
        mdl = g_model(target).fit(X[rows], y[rows])
        base = float(y[rows].mean())
        out = np.full(int(ho.sum()), base)
        ok = D["valid"][ho]
        out[ok] = mdl.predict_proba(X[ho][ok])[:, 1]
        s[ho] = out
    return s


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", default="20261124_g8_fpfn")
    args = ap.parse_args()
    config, review_root, bf_root = resolve_roots(None)
    out = Path(bf_root) / "outputs" / args.run_name
    if out.exists() and any(out.glob("scores__*.npz")):
        raise SystemExit(f"{out} already holds scores; use a new --run-name")
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    print("loading train", flush=True)
    Dtr, _fps_tr, info_tr = build_set(TRAIN)
    print("loading test", flush=True)
    Dte, _fps_te, info_te = build_set(TEST)
    scores = {"train": {}, "test": {}}
    thresholds, checks = {}, {}
    for target in TARGETS:
        t0 = time.time()
        ytr = Dtr[f"y_{target}"]
        Xtr, Xte = g_matrix(Dtr, target), g_matrix(Dte, target)
        cv = cross_fitted(Dtr, Xtr, ytr, target)
        rows = (ytr >= 0) & Dtr["valid"]
        mdl = g_model(target).fit(Xtr[rows], ytr[rows])
        base = float(ytr[rows].mean())
        s_te = np.where(Dte["valid"], mdl.predict_proba(Xte)[:, 1], base)
        sm_tr = P4.rolling_mean_blocks(cv, Dtr["block"], SMOOTH[target])
        sm_te = P4.rolling_mean_blocks(s_te, Dte["block"], SMOOTH[target])
        m_tr = np.isin(Dtr["copy"], EVAL_COPIES[target])
        thr, f1 = P4.best_f1_threshold(sm_tr[m_tr], ytr[m_tr])
        ref_f1, ref_thr = V8_REFERENCE[target]
        checks[target] = {"cross_fitted_train_f1": f1, "threshold": thr, "v8_f1": ref_f1, "v8_threshold": ref_thr,
                          "reproduced": bool(abs(f1 - ref_f1) < 0.0015 and abs(thr - ref_thr) < 0.0006)}
        aps = {}
        for _name, D, sm in (("test", Dte, sm_te), ("train", Dtr, sm_tr)):
            m = np.isin(D["copy"], EVAL_COPIES[target])
            for ei, e in enumerate(D["exp_names"]):
                mm = m & (D["exp"] == ei) & (D[f"y_{target}"] >= 0)
                yy = D[f"y_{target}"][mm]
                aps[e] = float(average_precision_score(yy, sm[mm])) if (yy == 1).any() else float("nan")
        thresholds[target] = {"threshold": thr, "cross_fitted_train_f1": f1, "smooth_frames": SMOOTH[target],
                              "class_weight": str(CLASS_WEIGHT[target]), "eval_copies": EVAL_COPIES[target],
                              "ap_per_recording": aps}
        scores["train"][target] = (cv, sm_tr)
        scores["test"][target] = (s_te, sm_te)
        print(f"[{target}] cross-fitted train F1 {f1:.3f} threshold {thr:.4f} (v8: {ref_f1:.3f} / {ref_thr:.4f}) "
              f"AP {json.dumps({k[9:-5]: round(v, 3) for k, v in aps.items()})} ({time.time() - t0:.0f} s)", flush=True)
    written = {}
    for name, D in (("train", Dtr), ("test", Dte)):
        for ei, e in enumerate(D["exp_names"]):
            m = D["exp"] == ei
            arrays = {"frame": D["frame"][m], "copy": D["copy"][m], "valid": D["valid"][m], "blocked": D["blocked"][m],
                      "flip": D["flip"][m]}
            for target in TARGETS:
                raw, sm = scores[name][target]
                arrays[f"y_{target}"] = D[f"y_{target}"][m]
                arrays[f"yb_{target}"] = D[f"yb_{target}"][m]
                arrays[f"score_{target}"] = raw[m].astype(np.float32)
                arrays[f"smooth_{target}"] = sm[m].astype(np.float32)
            for k in CONTEXT:
                arrays[k] = D[k][m].astype(np.float32)
            p = out / f"scores__{e}.npz"
            np.savez_compressed(p, **arrays, split=name, experiment=e)
            written[p.name] = sha256(p)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], check=False, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "scripts"], check=False, capture_output=True,
                                text=True).stdout.strip())
    inputs = {}
    for inf in info_tr + info_te:
        pkg = Path(inf["package"])
        inputs[inf["experiment"]] = {
            "package": str(pkg),
            "human_events.csv": sha256(pkg / "id_pass" / "human_events.csv"),
            "coverage.csv": sha256(pkg / "id_pass" / "coverage.csv"),
            "review_data.npz": sha256(pkg / "review_data.npz"),
        }
        from scripts.analysis.behavior_dataset import locate_boris
        from scripts.review.behaviors import default_search
        bpath, how = locate_boris(inf["experiment"], default_search())
        inputs[inf["experiment"]]["boris"] = {"path": str(bpath), "match": how, "sha256": sha256(bpath)}
    (out / "thresholds.json").write_text(json.dumps({"thresholds": thresholds, "reproduction_check": checks},
                                                    indent=2, default=float), encoding="utf-8")
    prov = {"tool": "scripts/analysis/behavior_g8.py", "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "command": " ".join(sys.argv), "git_head": sha, "scripts_dirty": dirty, "python": platform.python_version(),
            "paths_config": str(config), "review_root": str(review_root), "seconds": round(time.time() - t_start, 1),
            "parameters": {"TRAIN": TRAIN, "TEST": TEST, "LABEL_CLASSES": LABEL_CLASSES, "COPIES": COPIES,
                           "EVAL_COPIES": EVAL_COPIES, "ROT_WINDOW_S": ROT_WINDOW_S, "SEQ_SMOOTH_WINDOW": SEQ_SMOOTH_WINDOW,
                           "SEQ_WINDOW_S": SEQ_WINDOW_S, "G_FEATURES": G_FEATURES, "G_PARAMS": G_PARAMS,
                           "CLASS_WEIGHT": {k: str(v) for k, v in CLASS_WEIGHT.items()}, "SMOOTH": SMOOTH, "V3B": V3B},
            "inputs": inputs, "outputs": written, "recordings": info_tr + info_te}
    (out / "provenance.json").write_text(json.dumps(prov, indent=2, default=str), encoding="utf-8")
    print(f"wrote {out} ({time.time() - t_start:.0f} s)")


if __name__ == "__main__":
    main()
