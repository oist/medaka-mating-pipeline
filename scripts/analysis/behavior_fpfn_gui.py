"""Review of the G8 detectors' disagreements with BORIS (quick circle, attack): blind, or browsing.

Each item is a short clip around one candidate from ``behavior_fpfn candidates``: a machine false
alarm (FP), a missed BORIS bout (FN), a machine run on another BORIS behaviour (FP_other), or, as a
control, a bout both agree on (TP).

**Blind mode (default)** shows the clip **without saying which**. First answer whether the
behaviour is there between the two ringed fish (keys 1-5); only then the machine's and BORIS's
verdicts, the machine score and the BORIS bouts are revealed, and Enter saves.

**Browse mode** (check box, or ``--browse``) shows the verdicts, the score and the bouts at once and
filters the items by target, kind (FP / FN / FP_other / TP) and recording - for looking at what the
machine's and BORIS's false positives and negatives look like. Answers saved in browse mode are
marked ``blind = 0`` and are left out of the blind counts.

The panel at the bottom right counts, among reviewed items, the machine's and BORIS's TP / FP / FN
against the blind reviewer (``behavior_fpfn.error_table``).

Display: three full-rate proxy views and a 3D view of the three fish (nodes from the package's
``nodes3d_filled``, 0.5 s trails; drag rotates, wheel zooms, double-click resets). Names F (red),
M1 (blue), M2 (green) come from the ID-pass ledger replayed frame by frame (``id_names``): solid where
the reviewer certified them (a usable segment), thin and with ``?`` after the name where the frame
lies outside every usable segment (the reviewer's names, not checked there), grey ``?`` only before
the fish were named. The two fish of the question are ringed; a yellow border marks the candidate
interval; the clip runs 1 s before to 1 s after it.

Timeline rows: the interval (yellow), names certified (green) / not (orange) / X-unusable (red), and
once revealed: the machine's smoothed score of the pair with its threshold, machine-positive frames,
and the BORIS frames of the class (blue) and of another behaviour of the pair (grey).

Keys: Space play/pause, R replay, Left/Right one frame (Shift: 10), 1-5 answer, Enter save and
next, PageDown / PageUp next / previous item in the list, U next unreviewed, B browse mode on/off,
Z zoom the camera views onto the ringed fish (on by default) or show the whole tank.
Double-click a camera view to show it alone (again: all three). The note field takes text only after
a click on it (Esc or Enter leaves it), so digits always answer.

Labels go to ``<run>/fpfn/review_labels.csv`` at every save (and to an append-only
``review_labels.log.jsonl``). They are human-made data: copy them to the shared asset storage.

::

    .venv-review\\Scripts\\python.exe -m scripts.analysis.behavior_fpfn_gui --run <g8 run folder> [--browse]
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PyQt5 import QtCore, QtGui, QtWidgets

from scripts.analysis.behavior_fpfn import error_table
from scripts.review import scene3d
from scripts.review.id_names import LABELS, load_ledger_names
from scripts.review.review_gui import ProxyVideo, proxy_fps

FPS = 166.0
SPEED = 1.0  # playback speed, fixed at real time
VIEWS = ("top_cam", "side1_cam", "side2_cam")
ROLE_COLOUR = {"F": (60, 60, 235), "M1": (235, 140, 40), "M2": (60, 190, 60), "": (160, 160, 160)}  # BGR
TRAIL_S = 0.5
QUESTION = {
    "qc": "Is there a QUICK CIRCLE (complete or incomplete) between the two RINGED fish in the yellow "
          "interval? Judge the ringed fish as you see them; the names may be wrong.",
    "att": "Is there an ATTACK / attempted attack (dash) between the two RINGED fish in the yellow "
           "interval? Judge the ringed fish as you see them; the names may be wrong.",
}
Q1 = [("yes", "1  Yes - clear"), ("partial", "2  Yes - incomplete / borderline"),
      ("other", "3  No - a different interaction:"), ("none", "4  No - nothing between them"),
      ("cant", "5  Cannot judge (the ringed fish cannot be seen)")]
OTHER_BEHAVIOURS = ["follow", "approach", "chase", "parallel circle", "display", "quick circle / courtship",
                    "attack / dash", "wrap", "sneak", "other"]
LABEL_COLUMNS = ["candidate_id", "q1", "q1_other", "tags", "note", "reviewer", "saved_at", "seconds_on_item", "blind"]
KIND_TEXT = {"FP": "machine false alarm (BORIS: nothing for this pair)",
             "FP_other": "machine detection on ANOTHER BORIS behaviour (not scored in v8)",
             "FN": "BORIS bout the machine missed", "TP": "control: both agree"}
COPY_OF_PAIR = {"M1->F": 0, "M2->F": 1, "M1<->M2": 0}


def blind_flag(browse: bool, prev: dict, q1: str, q1_other: str) -> str:
    """``"1"`` if the answer was given without seeing the verdicts, else ``"0"``.

    An answer saved in browse mode is not blind, unless it re-saves an unchanged blind answer; an
    answer once saved in browse mode never becomes blind again. Rows written before this column
    existed (empty) were all blind.
    """
    was_blind = prev.get("blind", "1") != "0"
    if not prev:
        return "0" if browse else "1"
    if not was_blind:
        return "0"
    if browse and (prev.get("q1") != q1 or prev.get("q1_other", "") != q1_other):
        return "0"
    return "1"


# ---------------------------------------------------------------- data
class Recording:
    """Proxies, 2D/3D positions and ledger names of one recording (loaded on demand)."""

    def __init__(self, package: Path, ledger: str = "id_pass"):
        self.package = package
        proxy_dir = package.parent / "proxy"
        self.manifest = json.loads((proxy_dir / "proxy_manifest.json").read_text(encoding="utf-8"))
        self.videos = [ProxyVideo(proxy_dir / self.manifest["views"][v]["full_file"], cache=48,
                                  fps=proxy_fps(self.manifest, v, False)) for v in VIEWS]
        self.scale = [self.manifest["views"][v]["proxy_width"] / self.manifest["views"][v]["source_width"] for v in VIEWS]
        with np.load(package / "review_data.npz") as z:
            frames = z["frames"]
            self.first = int(frames[0])
            self.fish_ids = [str(x) for x in z["fish_ids"]]
            self.proj = np.asarray(z["proj2d"])          # (T, fish, view, 2) source pixels
            self.kp = np.asarray(z["kp2d"])              # (T, fish, view, node, 2)
            self.xyz = np.asarray(z["xyz"], np.float32)
            self.nodes = np.asarray(z["nodes3d_filled"] if "nodes3d_filled" in z.files else z["nodes3d"], np.float32)
            self.edges = [tuple(int(x) for x in e) for e in z["edges"]]
            self.head = int(z["head_node"])
        self.names = load_ledger_names(package / ledger, self.fish_ids, frames)
        self.lo, self.hi = scene3d.bounds(self.xyz)

    def t(self, k: int) -> int | None:
        t = int(k) - self.first
        return t if 0 <= t < len(self.proj) else None

    def role(self, t: int, fish: int) -> tuple[str, bool]:
        """Name of the track at ``t`` and whether the reviewer certified it there."""
        return self.names.name(t, fish), bool(self.names.verified[t])

    def frame(self, k: int, view: int) -> np.ndarray | None:
        return self.videos[view].get(int(k))

    def close(self):
        for v in self.videos:
            v.close()


class Scores:
    """Smoothed machine score and BORIS labels of every pair of one recording (``scores__<exp>.npz``)."""

    def __init__(self, path: Path):
        with np.load(path, allow_pickle=False) as z:
            self.d = {k: z[k] for k in ("frame", "copy", "smooth_qc", "smooth_att", "y_qc", "yb_qc", "y_att",
                                        "yb_att")}

    def clip(self, target: str, copy: int, a: int, b: int) -> dict:
        m = self.d["copy"] == copy
        fr = self.d["frame"][m]
        lo, hi = np.searchsorted(fr, a), np.searchsorted(fr, b, side="right")
        return {"frame": fr[lo:hi], "score": self.d[f"smooth_{target}"][m][lo:hi],
                "y": self.d[f"y_{target}"][m][lo:hi], "yb": self.d[f"yb_{target}"][m][lo:hi]}


CROP_PAD_PX, CROP_MIN_PX = 50, 140      # proxy pixels around the ringed fish over the clip, smallest side


def clip_crop(rec: Recording, view: int, span: tuple[int, int], focus: set[str], shape: tuple[int, int],
              aspect: float) -> tuple[int, int, int, int]:
    """``(x0, y0, w, h)`` proxy-pixel box holding the ringed fish (else all fish) over the whole clip."""
    a, b = rec.t(span[0]), rec.t(span[1])
    H, W = shape
    if a is None or b is None:
        return 0, 0, W, H
    names = rec.names.label[a:b + 1]
    want = [LABELS.index(n) for n in focus if n in LABELS]
    sel = np.isin(names, want) if want else np.ones(names.shape, bool)
    pts = rec.proj[a:b + 1, :, view][sel] * rec.scale[view]
    pts = pts[np.isfinite(pts).all(axis=1)]
    if not len(pts):
        pts = (rec.proj[a:b + 1, :, view] * rec.scale[view]).reshape(-1, 2)
        pts = pts[np.isfinite(pts).all(axis=1)]
    if not len(pts):
        return 0, 0, W, H
    (x0, y0), (x1, y1) = pts.min(axis=0) - CROP_PAD_PX, pts.max(axis=0) + CROP_PAD_PX
    cw, ch = max(x1 - x0, CROP_MIN_PX), max(y1 - y0, CROP_MIN_PX)
    if cw / ch < aspect:
        cw = ch * aspect
    else:
        ch = cw / aspect
    cw, ch = min(cw, W), min(ch, H)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    x0 = int(np.clip(cx - cw / 2, 0, W - cw))
    y0 = int(np.clip(cy - ch / 2, 0, H - ch))
    return x0, y0, int(cw), int(ch)


def draw(img: np.ndarray, rec: Recording, k: int, view: int, focus: set[str], in_interval: bool,
         crop: tuple[int, int, int, int] | None, out_w: int, out_h: int) -> np.ndarray:
    """The view cropped to ``crop`` (proxy pixels, ``None`` = whole) and fitted to ``out_w`` x ``out_h``,
    with every fish drawn in display coordinates (so marks keep their size when zoomed)."""
    x0, y0, cw, ch = crop or (0, 0, img.shape[1], img.shape[0])
    z = min(out_w / cw, out_h / ch)
    out = cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (max(1, int(cw * z)), max(1, int(ch * z))),
                     interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_LINEAR)
    t = rec.t(k)
    s = rec.scale[view]

    def disp(p):
        return ((p[..., 0] * s - x0) * z).astype(np.int32), ((p[..., 1] * s - y0) * z).astype(np.int32)

    if t is not None:
        for fish in range(len(rec.fish_ids)):
            role, verified = rec.role(t, fish)
            col = ROLE_COLOUR.get(role, ROLE_COLOUR[""])
            text = role + ("" if verified else "?") if role else "?"
            width = 2 if verified else 1
            kp = rec.kp[t, fish, view]
            ok = np.isfinite(kp).all(axis=1)
            xs, ys = disp(np.nan_to_num(kp))
            for a, b in rec.edges:
                if ok[a] and ok[b]:
                    cv2.line(out, (xs[a], ys[a]), (xs[b], ys[b]), col, width, cv2.LINE_AA)
            if ok[rec.head]:
                cv2.circle(out, (xs[rec.head], ys[rec.head]), 5, col, -1 if verified else 1, cv2.LINE_AA)
            p = rec.proj[t, fish, view]
            if np.isfinite(p).all():
                cx, cy = disp(p)
                c = (int(cx), int(cy))
                if not ok.any():
                    cv2.drawMarker(out, c, col, cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA)
                if role in focus:
                    cv2.circle(out, c, 24, (0, 230, 255), 2, cv2.LINE_AA)
                cv2.putText(out, text, (c[0] + 12, c[1] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(out, text, (c[0] + 12, c[1] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2, cv2.LINE_AA)
    if in_interval:
        cv2.rectangle(out, (2, 2), (out.shape[1] - 3, out.shape[0] - 3), (0, 230, 255), 6)
    cv2.putText(out, VIEWS[view] + (" (zoom, Z)" if crop else ""), (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 2, cv2.LINE_AA)
    return out


def scene_fish(rec: Recording, k: int, focus: set[str]) -> list[dict]:
    t = rec.t(k)
    if t is None:
        return []
    trail = np.arange(max(0, t - int(TRAIL_S * FPS)), t + 1, 3)
    fish = []
    for f in range(len(rec.fish_ids)):
        role, verified = rec.role(t, f)
        fish.append({"nodes": rec.nodes[t, f], "edges": rec.edges, "head": rec.head,
                     "color": ROLE_COLOUR.get(role, ROLE_COLOUR[""]),
                     "name": (role + ("" if verified else "?")) if role else "?",
                     "trail": rec.xyz[trail, f], "ring": role in focus, "dashed": not verified})
    return fish


def to_pixmap(img: np.ndarray, width: int, height: int | None = None) -> QtGui.QPixmap:
    h, w = img.shape[:2]
    s = width / w if height is None else min(width / w, height / h)
    rgb = np.ascontiguousarray(cv2.cvtColor(cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))),
                                                       interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
    q = QtGui.QImage(rgb.data, rgb.shape[1], rgb.shape[0], 3 * rgb.shape[1], QtGui.QImage.Format_RGB888)
    return QtGui.QPixmap.fromImage(q.copy())


class ViewLabel(QtWidgets.QLabel):
    """One camera view that follows the window size; a double click shows it alone."""

    double_clicked = QtCore.pyqtSignal()
    resized = QtCore.pyqtSignal()

    def __init__(self, hint: int):
        super().__init__()
        self.hint = hint
        self.setMinimumSize(160, 160)
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        self.setAlignment(QtCore.Qt.AlignCenter)

    def sizeHint(self):
        return QtCore.QSize(self.hint, self.hint)

    def mouseDoubleClickEvent(self, e):
        self.double_clicked.emit()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.resized.emit()


class View3D(QtWidgets.QLabel):
    """The three fish in the tank at the current frame: drag rotates, wheel zooms, double-click resets."""

    changed = QtCore.pyqtSignal()

    def __init__(self):
        super().__init__()
        self.orbit = scene3d.Orbit()
        self.setMinimumSize(160, 160)
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        self.setAlignment(QtCore.Qt.AlignCenter)

    def show_scene(self, rec: Recording, k: int, focus: set[str]):
        fish = scene_fish(rec, k, focus)
        ringed = [i for i, f in enumerate(fish) if f["ring"]]
        img, _ = scene3d.render_scene(self.width(), self.height(), self.orbit, rec.lo, rec.hi, fish,
                                      links=[tuple(ringed)] if len(ringed) == 2 else [],
                                      footer="3D: drag rotate | wheel zoom | double-click reset")
        self.setPixmap(to_pixmap(img, self.width(), self.height()))

    def mousePressEvent(self, e):
        self.orbit.press(e.x(), e.y())

    def mouseMoveEvent(self, e):
        if self.orbit.move(e.x(), e.y()):
            self.changed.emit()

    def mouseReleaseEvent(self, _e):
        self.orbit.release()

    def mouseDoubleClickEvent(self, _e):
        self.orbit.reset()
        self.changed.emit()

    def wheelEvent(self, e):
        self.orbit.wheel(e.angleDelta().y() / 120)
        self.changed.emit()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.changed.emit()


class Timeline(QtWidgets.QWidget):
    """Interval, name status and (once revealed) the machine score and BORIS rows over the clip."""

    seek = QtCore.pyqtSignal(int)
    ROWS = ("interval", "names", "score", "machine", "BORIS")

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(170)
        self.span, self.interval, self.pos = (0, 1), (0, 0), 0
        self.names = None          # (verified, unusable) over the span
        self.trace = None          # Scores.clip(...) dict and threshold, or None (blind)

    def set(self, span, interval, pos, names=None, trace=None):
        self.span, self.interval, self.pos, self.names, self.trace = span, interval, pos, names, trace
        self.update()

    def _x(self, f):
        a, b = self.span
        return (f - a) / max(b - a, 1) * (self.width() - 1)

    def paintEvent(self, _e):
        p = QtGui.QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QtGui.QColor(40, 40, 40))
        heights = [16, 16, h - 16 * 4 - 6, 16, 16]
        tops = np.cumsum([0] + heights)
        label_w = 62
        x0, x1 = self._x(self.interval[0]), self._x(self.interval[1] + 1)
        p.fillRect(QtCore.QRectF(x0, tops[0], max(x1 - x0, 2), heights[0]), QtGui.QColor(230, 200, 0))
        if self.names is not None:
            verified, unusable = self.names
            a = self.span[0]
            for i in range(len(verified)):
                if i and verified[i] == verified[i - 1] and unusable[i] == unusable[i - 1]:
                    continue
                j = i
                while j + 1 < len(verified) and verified[j + 1] == verified[i] and unusable[j + 1] == unusable[i]:
                    j += 1
                col = (200, 60, 60) if unusable[i] else (63, 163, 77) if verified[i] else (220, 140, 40)
                xa, xb = self._x(a + i), self._x(a + j + 1)
                p.fillRect(QtCore.QRectF(xa, tops[1], max(xb - xa, 1), heights[1]), QtGui.QColor(*col))
        if self.trace is not None:
            tr, thr = self.trace
            fr, sc = tr["frame"], tr["score"]
            top, hh = tops[2] + 2, heights[2] - 4
            vmax = max(float(np.nanmax(sc)) if np.isfinite(sc).any() else 0.0, thr * 1.5, 1e-6)

            def y_of(v):
                return top + hh * (1 - v / vmax)
            p.setPen(QtGui.QPen(QtGui.QColor(160, 160, 160), 1, QtCore.Qt.DashLine))
            p.drawLine(QtCore.QPointF(0, y_of(thr)), QtCore.QPointF(w, y_of(thr)))
            p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255), 2))
            pts = [QtCore.QPointF(self._x(f), y_of(v)) for f, v in zip(fr, sc) if np.isfinite(v)]
            if len(pts) > 1:
                p.drawPolyline(QtGui.QPolygonF(pts))
            for mask, row, col in ((sc >= thr, 3, (240, 120, 40)), (tr["yb"] == 1, 4, (57, 135, 229)),
                                   ((tr["y"] == -1) & (tr["yb"] != 1), 4, (120, 120, 120))):
                for i in np.flatnonzero(mask):
                    xa = self._x(fr[i])
                    p.fillRect(QtCore.QRectF(xa, tops[row], max(self._x(fr[i] + 1) - xa, 1), heights[row]),
                               QtGui.QColor(*col))
            p.setPen(QtGui.QColor(200, 200, 200))
            p.drawText(QtCore.QRectF(label_w, top, 300, 14), QtCore.Qt.AlignLeft,
                       f"machine score (dashed: threshold {thr:.3f})")
        else:
            p.setPen(QtGui.QColor(150, 150, 150))
            p.drawText(QtCore.QRectF(label_w, tops[2], w - label_w, heights[2]), QtCore.Qt.AlignVCenter,
                       "machine score and BORIS hidden until step 1 is answered (or browse mode)")
        p.setPen(QtGui.QColor(210, 210, 210))
        for i, name in enumerate(self.ROWS):
            cell = QtCore.QRectF(0, tops[i], label_w, heights[i])
            p.fillRect(cell, QtGui.QColor(0, 0, 0, 160))
            p.drawText(cell.adjusted(3, 0, 0, 0), QtCore.Qt.AlignVCenter, name)
        a, b = self.span
        for s in range(0, int((b - a) / FPS) + 1):
            x = self._x(a + s * FPS)
            p.setPen(QtGui.QColor(140, 140, 140))
            p.drawLine(QtCore.QPointF(x, h - 5), QtCore.QPointF(x, h))
        p.setPen(QtGui.QPen(QtGui.QColor(255, 60, 60), 2))
        x = self._x(self.pos)
        p.drawLine(QtCore.QPointF(x, 0), QtCore.QPointF(x, h))
        p.end()

    def mousePressEvent(self, e):
        a, b = self.span
        self.seek.emit(int(a + e.x() / max(self.width() - 1, 1) * (b - a)))


# ---------------------------------------------------------------- window
class Main(QtWidgets.QMainWindow):
    def __init__(self, run: Path, reviewer: str, target: str, review_root: Path | None, view_width: int,
                 browse: bool = False, ledger: str = "id_pass"):
        super().__init__()
        self.run, self.reviewer, self.view_width, self.ledger = run, reviewer, view_width, ledger
        out = run / "fpfn"
        cand = pd.read_csv(out / "candidates.csv")
        cand = cand[cand.review_order.notna()].sort_values("review_order")
        if target != "all":
            cand = cand[cand.target == target]
        self.all_cand = cand.reset_index(drop=True)
        self.cand = self.all_cand
        prov = json.loads((run / "provenance.json").read_text(encoding="utf-8"))
        self.packages = {}
        for e, inf in prov["inputs"].items():
            pkg = Path(inf["package"])
            if review_root is not None:
                pkg = review_root / e / pkg.name
            self.packages[e] = pkg
        self.labels_path = out / "review_labels.csv"
        self.log_path = out / "review_labels.log.jsonl"
        self.labels = (pd.read_csv(self.labels_path, dtype=str).fillna("").set_index("candidate_id").to_dict("index")
                       if self.labels_path.is_file() else {})
        self.recs: dict[str, Recording] = {}
        self.scores: dict[str, Scores] = {}
        self.i = 0
        self.pos = 0.0
        self.playing = False
        self.speed = SPEED
        self.answered = False
        self.zoom_on = True
        self.t_item = time.time()
        self.last_tick = time.time()
        self.setWindowTitle(f"Behaviour FP/FN review - {run.name} - reviewer {reviewer}")
        self._build(browse)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(25)
        first = next((k for k, r in self.cand.iterrows() if r.candidate_id not in self.labels), 0)
        self.load(first)

    # ---- layout
    def _build(self, browse: bool):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        top = QtWidgets.QHBoxLayout()
        self.header = QtWidgets.QLabel()
        self.header.setStyleSheet("font-size: 13px;")
        top.addWidget(self.header, 1)
        self.browse_box = QtWidgets.QCheckBox("Browse mode: show answers (B)")
        self.browse_box.setChecked(browse)
        self.browse_box.toggled.connect(self.on_browse)
        top.addWidget(self.browse_box)
        self.filters = {}
        for key, values in (("target", ["all", "qc", "att"]), ("kind", ["all", "FP", "FN", "FP_other", "TP"]),
                            ("experiment", ["all"] + sorted(self.all_cand.experiment.unique())),
                            ("reviewed", ["all", "reviewed", "unreviewed"])):
            box = QtWidgets.QComboBox()
            box.addItems(values)
            box.currentIndexChanged.connect(self.apply_filter)
            top.addWidget(QtWidgets.QLabel(key))
            top.addWidget(box)
            self.filters[key] = box
        lay.addLayout(top)
        self.question = QtWidgets.QLabel()
        self.question.setStyleSheet("font-size: 16px; font-weight: bold; color: #1a4f8b;")
        self.question.setWordWrap(True)
        lay.addWidget(self.question)
        grid = QtWidgets.QGridLayout()
        grid.setSpacing(3)
        self.view_labels = []
        self.solo = None
        for v, _name in enumerate(VIEWS):
            lab = ViewLabel(self.view_width)
            lab.setStyleSheet("background: black;")
            lab.double_clicked.connect(lambda v=v: self.toggle_solo(v))
            lab.resized.connect(self.render_soon)
            grid.addWidget(lab, 0, v)
            self.view_labels.append(lab)
        self.view3d = View3D()
        self.view3d.setStyleSheet("background: black;")
        self.view3d.changed.connect(self.render_soon)
        grid.addWidget(self.view3d, 0, 3)
        lay.addLayout(grid, 1)
        self.timeline = Timeline()
        self.timeline.seek.connect(self.seek)
        lay.addWidget(self.timeline)
        ctl = QtWidgets.QHBoxLayout()
        self.play_btn = QtWidgets.QPushButton("Play (Space)")
        self.play_btn.clicked.connect(self.toggle)
        replay = QtWidgets.QPushButton("Replay (R)")
        replay.clicked.connect(self.replay)
        self.loop = QtWidgets.QCheckBox("loop")
        self.loop.setChecked(True)
        self.frame_label = QtWidgets.QLabel()
        for wdg in (self.play_btn, replay, QtWidgets.QLabel("speed 1x (fixed)"), self.loop, self.frame_label):
            ctl.addWidget(wdg)
        ctl.addStretch(1)
        lay.addLayout(ctl)

        bottom = QtWidgets.QHBoxLayout()
        q1box = QtWidgets.QGroupBox("Step 1: is the behaviour there?")
        q1lay = QtWidgets.QVBoxLayout(q1box)
        self.q1_group = QtWidgets.QButtonGroup(self)
        self.q1_buttons = {}
        for k, (key, text) in enumerate(Q1):
            b = QtWidgets.QRadioButton(text)
            self.q1_group.addButton(b, k)
            self.q1_buttons[key] = b
            if key == "other":
                row = QtWidgets.QHBoxLayout()
                row.addWidget(b)
                self.other_box = QtWidgets.QComboBox()
                self.other_box.addItems([""] + OTHER_BEHAVIOURS)
                row.addWidget(self.other_box)
                q1lay.addLayout(row)
            else:
                q1lay.addWidget(b)
        self.q1_group.buttonClicked.connect(lambda _b: self.reveal())
        self.note = QtWidgets.QLineEdit()
        self.note.setPlaceholderText("note (optional; click to type, Esc or Enter to leave)")
        self.note.setFocusPolicy(QtCore.Qt.ClickFocus)  # digits are answers unless the note is clicked
        q1lay.addWidget(self.note)
        bottom.addWidget(q1box, 2)

        self.truth = QtWidgets.QLabel()
        self.truth.setWordWrap(True)
        self.truth.setMinimumWidth(320)
        self.truth.setStyleSheet("font-size: 13px; padding: 6px; background: #f0f0f0;")
        tbox = QtWidgets.QGroupBox("Step 2: machine and BORIS")
        tl = QtWidgets.QVBoxLayout(tbox)
        tl.addWidget(self.truth)
        bottom.addWidget(tbox, 2)

        mbox = QtWidgets.QGroupBox("Machine and BORIS against the blind reviewer (reviewed items)")
        ml = QtWidgets.QVBoxLayout(mbox)
        self.matrix = QtWidgets.QLabel()
        self.matrix.setTextFormat(QtCore.Qt.RichText)
        self.matrix.setStyleSheet("font-size: 12px;")
        ml.addWidget(self.matrix)
        bottom.addWidget(mbox, 2)
        lay.addLayout(bottom)

        nav = QtWidgets.QHBoxLayout()
        prev = QtWidgets.QPushButton("< Previous (PgUp)")
        prev.clicked.connect(lambda: self.load(self.i - 1))
        skip = QtWidgets.QPushButton("Next (PgDn)")
        skip.clicked.connect(lambda: self.load(self.i + 1))
        unrev = QtWidgets.QPushButton("Next unreviewed (U)")
        unrev.clicked.connect(self.next_unreviewed)
        self.save_btn = QtWidgets.QPushButton("Save and next (Enter)")
        self.save_btn.setStyleSheet("font-weight: bold;")
        self.save_btn.clicked.connect(self.save_next)
        self.progress = QtWidgets.QLabel()
        for wdg in (prev, skip, unrev, self.progress):
            nav.addWidget(wdg)
        nav.addStretch(1)
        nav.addWidget(self.save_btn)
        lay.addLayout(nav)
        self.setCentralWidget(w)
        self.status = self.statusBar()
        # keys go to the window (Space, arrows, 1-5); only the note field takes text
        for wdg in w.findChildren(QtWidgets.QAbstractButton) + w.findChildren(QtWidgets.QComboBox):
            wdg.setFocusPolicy(QtCore.Qt.NoFocus)
        self.update_matrix()

    # ---- items
    @property
    def browse(self) -> bool:
        return self.browse_box.isChecked()

    def on_browse(self, _on: bool):
        if hasattr(self, "rec"):
            self.load(self.i)

    def apply_filter(self, *_):
        d = self.all_cand
        for key in ("target", "kind", "experiment"):
            v = self.filters[key].currentText()
            if v != "all":
                d = d[d[key] == v]
        rev = self.filters["reviewed"].currentText()
        if rev != "all":
            done = d.candidate_id.isin(list(self.labels))
            d = d[done if rev == "reviewed" else ~done]
        current = self.cand.candidate_id.iloc[self.i] if len(self.cand) else None
        self.cand = d.reset_index(drop=True)
        if not len(self.cand):
            self.status.showMessage("no item matches the filter", 5000)
            return
        hit = np.flatnonzero(self.cand.candidate_id.to_numpy() == current)
        self.load(int(hit[0]) if len(hit) else 0)

    def row(self):
        return self.cand.iloc[self.i]

    def recording(self, e: str) -> Recording:
        if e not in self.recs:
            for k in list(self.recs):
                if len(self.recs) >= 2:
                    self.recs.pop(k).close()
            self.status.showMessage(f"loading {e} ...")
            QtWidgets.QApplication.processEvents()
            self.recs[e] = Recording(self.packages[e], self.ledger)
            self.status.clearMessage()
        return self.recs[e]

    def score_trace(self, r) -> tuple[dict, float] | None:
        if r.experiment not in self.scores:
            path = self.run / f"scores__{r.experiment}.npz"
            if not path.is_file():
                return None
            self.scores[r.experiment] = Scores(path)
        copy = int(r["copy"]) if "copy" in r.index else COPY_OF_PAIR[r.pair]
        return self.scores[r.experiment].clip(r.target, copy, int(r.clip_start), int(r.clip_end)), float(r.threshold)

    def load(self, i: int):
        if not len(self.cand):
            return
        self.i = int(np.clip(i, 0, len(self.cand) - 1))
        r = self.row()
        self.rec = self.recording(r.experiment)
        self.span = (int(r.clip_start), int(r.clip_end))
        self.interval = (int(r.frame_start), int(r.frame_end))
        self.pos = float(self.span[0])
        self.playing = True
        self.speed = SPEED
        male = r.pair.split("->")[0] if "->" in r.pair else ""
        self.focus = {"F", male} if r.target == "qc" else {"M1", "M2"}
        self.question.setText(QUESTION[r.target])
        group = r.experiment.split("_")[1] + "_" + r.experiment.split("_")[2]
        a, b = self.span[0] - self.rec.first, self.span[1] - self.rec.first + 1
        self.name_rows = (self.rec.names.verified[max(a, 0):max(b, 0)], self.rec.names.unusable[max(a, 0):max(b, 0)])
        unverified = 100 * (1 - float(self.name_rows[0].mean())) if len(self.name_rows[0]) else 100.0
        self.header.setText(f"item {self.i + 1} / {len(self.cand)}   |   {r.candidate_id}   |   trial {group}, day "
                            f"{r.experiment.split('_')[3]}   |   interval {(r.frame_end - r.frame_start + 1) / FPS:.2f} s"
                            f"   |   names not certified on {unverified:.0f}% of the clip")
        self.trace = self.score_trace(r)
        prev = self.labels.get(r.candidate_id)
        self.q1_group.setExclusive(False)
        for btn in self.q1_buttons.values():
            btn.setChecked(False)
        self.q1_group.setExclusive(True)
        self.other_box.setCurrentIndex(0)
        self.note.setText("")
        self.note.clearFocus()
        self.answered = False
        self.truth.setText("answer step 1 to reveal what the machine and BORIS said")
        if prev:
            if prev.get("q1") in self.q1_buttons:
                self.q1_buttons[prev["q1"]].setChecked(True)
            self.other_box.setCurrentText(prev.get("q1_other", ""))
            self.note.setText(prev.get("note", ""))
            self.reveal()
        elif self.browse:
            self.reveal(answered=False)
        self.t_item = time.time()
        self.update_progress()
        self.render()

    def reveal(self, answered: bool = True):
        r = self.row()
        self.answered = self.answered or answered
        machine = r.kind in ("FP", "FP_other", "TP")
        boris = r.kind in ("FN", "TP")
        self.truth.setText(
            f"<b>{r.kind}: {KIND_TEXT[r.kind]}</b><br>Machine: <b>{'YES' if machine else 'no'}</b> (max smoothed score "
            f"{r.score_max:.3f}, threshold {r.threshold:.3f}, {100 * r.detected_frac:.0f}% of the bout detected)<br>"
            f"BORIS: <b>{'YES' if boris else 'no'}</b><br>BORIS around (+-1 s): "
            f"{r.boris_around if isinstance(r.boris_around, str) else 'nothing'}"
            f"<br><small>median F-focal {r.ctx_fD:.0f} mm, M-M {r.ctx_mD:.0f} mm, female speed {r.ctx_Fsp:.0f} mm/s, "
            f"blocked {100 * r.blocked_frac_clip:.0f}% of clip</small>")
        self.render()

    @property
    def revealed(self) -> bool:
        return self.browse or self.answered

    def update_progress(self):
        done = self.all_cand.candidate_id.isin(list(self.labels)).groupby(self.all_cand.target).agg(["sum", "size"])
        txt = "   ".join(f"{t}: {int(a)}/{int(b)}" for t, (a, b) in done.iterrows())
        self.progress.setText(f"reviewed {sum(self.all_cand.candidate_id.isin(list(self.labels)))} / "
                              f"{len(self.all_cand)}  ({txt})   |   list: {len(self.cand)} items")

    def update_matrix(self):
        if not self.labels:
            self.matrix.setText("no reviewed item yet")
            return
        lab = pd.DataFrame([{"candidate_id": k, **v} for k, v in self.labels.items()])
        tab = error_table(self.all_cand, lab, blind_only=True)
        rows = "".join(f"<tr><td>{r.target}</td><td>{r.source}</td><td>{r.TP}</td><td>{r.FP}</td><td>{r.FN}</td>"
                       f"<td>{r.TN}</td><td>{r.reviewed}</td><td>{r.cant_judge}</td></tr>" for r in tab.itertuples())
        self.matrix.setText("<table cellspacing=4><tr><th>target</th><th>source</th><th>TP</th><th>FP</th><th>FN</th>"
                            f"<th>TN</th><th>judged</th><th>can't</th></tr>{rows}</table>"
                            "<small>reference: reviewer yes/partial = present, other/none = absent; blind answers "
                            "only; items are disagreement-enriched, so counts, not rates</small>")

    def next_unreviewed(self):
        for k in list(range(self.i + 1, len(self.cand))) + list(range(0, self.i + 1)):
            if self.cand.candidate_id.iloc[k] not in self.labels:
                self.load(k)
                return
        self.status.showMessage("every item in the list is reviewed", 5000)

    def save_next(self):
        r = self.row()
        q1 = next((k for k, b in self.q1_buttons.items() if b.isChecked()), "")
        if not q1:
            self.status.showMessage("answer step 1 first (keys 1-5)", 4000)
            return
        if q1 == "other" and not self.other_box.currentText():
            self.status.showMessage("choose which interaction it was", 4000)
            return
        prev = self.labels.get(r.candidate_id, {})
        blind = blind_flag(self.browse, prev, q1, self.other_box.currentText() if q1 == "other" else "")
        entry = {"q1": q1, "q1_other": self.other_box.currentText() if q1 == "other" else "", "tags": "",
                 "note": self.note.text().strip(), "reviewer": self.reviewer,
                 "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "seconds_on_item": f"{time.time() - self.t_item:.0f}", "blind": blind}
        self.labels[r.candidate_id] = entry
        self.write()
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"candidate_id": r.candidate_id, **entry}) + "\n")
        self.status.showMessage(f"saved {r.candidate_id}" + ("" if blind == "1" else " (browse mode: not blind)"), 3000)
        self.update_matrix()
        if self.browse:
            self.load(self.i + 1)
        else:
            self.next_unreviewed()

    def write(self):
        rows = [{"candidate_id": k, **{c: v.get(c, "") for c in LABEL_COLUMNS[1:]}} for k, v in self.labels.items()]
        tmp = self.labels_path.with_suffix(".tmp")
        pd.DataFrame(rows, columns=LABEL_COLUMNS).to_csv(tmp, index=False)
        os.replace(tmp, self.labels_path)

    # ---- playback
    def toggle(self):
        self.playing = not self.playing
        self.last_tick = time.time()

    def replay(self):
        self.pos = float(self.span[0])
        self.playing = True
        self.last_tick = time.time()

    def seek(self, f: int):
        self.pos = float(np.clip(f, *self.span))
        self.render()

    def step(self, n: int):
        self.playing = False
        self.seek(int(self.pos) + n)

    def tick(self):
        now = time.time()
        dt, self.last_tick = now - self.last_tick, now
        if not self.playing:
            return
        self.pos += self.speed * FPS * min(dt, 0.2)
        if self.pos > self.span[1]:
            if self.loop.isChecked():
                self.pos = float(self.span[0])
            else:
                self.pos, self.playing = float(self.span[1]), False
        self.render()

    def toggle_solo(self, v: int):
        """Double click: that camera alone, filling the grid; again: all three and the 3D view."""
        self.solo = None if self.solo == v else v
        for u, lab in enumerate(self.view_labels):
            lab.setVisible(self.solo is None or u == self.solo)
        self.view3d.setVisible(self.solo is None)
        self.render_soon()

    def render_soon(self):
        if not getattr(self, "_render_queued", False) and hasattr(self, "rec"):
            self._render_queued = True
            QtCore.QTimer.singleShot(0, self._render_now)

    def _render_now(self):
        self._render_queued = False
        self.render()

    def render(self):
        if not hasattr(self, "rec"):
            return
        k = int(self.pos)
        inside = self.interval[0] <= k <= self.interval[1]
        for v, lab in enumerate(self.view_labels):
            if not lab.isVisible():
                continue
            img = self.rec.frame(k, v)
            if img is None:
                continue
            crop = (clip_crop(self.rec, v, self.span, self.focus, img.shape[:2], lab.width() / max(1, lab.height()))
                    if self.zoom_on else None)
            lab.setPixmap(to_pixmap(draw(img, self.rec, k, v, self.focus, inside, crop, lab.width(), lab.height()),
                                    lab.width(), lab.height()))
        if self.view3d.isVisible():
            self.view3d.show_scene(self.rec, k, self.focus)
        self.timeline.set(self.span, self.interval, k, self.name_rows, self.trace if self.revealed else None)
        t = self.rec.t(k)
        cert = "" if t is None else ("names certified" if self.rec.names.verified[t] else "names NOT certified here")
        self.frame_label.setText(f"frame {k}  ({(k - self.interval[0]) / FPS:+.2f} s from interval start)"
                                 f"{'   IN INTERVAL' if inside else ''}   |   {cert}")
        self.play_btn.setText("Pause (Space)" if self.playing else "Play (Space)")

    # ---- keys
    def keyPressEvent(self, e):
        key, mod = e.key(), e.modifiers()
        if self.note.hasFocus() and key not in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter, QtCore.Qt.Key_Escape):
            return super().keyPressEvent(e)
        n = 10 if mod & QtCore.Qt.ShiftModifier else 1
        if key == QtCore.Qt.Key_Space:
            self.toggle()
        elif key == QtCore.Qt.Key_R:
            self.replay()
        elif key == QtCore.Qt.Key_Z:
            self.zoom_on = not self.zoom_on
            self.render()
        elif key == QtCore.Qt.Key_B:
            self.browse_box.setChecked(not self.browse_box.isChecked())
        elif key == QtCore.Qt.Key_Left:
            self.step(-n)
        elif key == QtCore.Qt.Key_Right:
            self.step(n)
        elif QtCore.Qt.Key_1 <= key <= QtCore.Qt.Key_5:
            b = list(self.q1_buttons.values())[key - QtCore.Qt.Key_1]
            b.setChecked(True)
            self.reveal()
            if key == QtCore.Qt.Key_3:
                self.other_box.setFocus()
                self.other_box.showPopup()
        elif key in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
            self.note.clearFocus()
            self.save_next()
        elif key == QtCore.Qt.Key_Escape:
            self.note.clearFocus()
        elif key == QtCore.Qt.Key_PageDown:
            self.load(self.i + 1)
        elif key in (QtCore.Qt.Key_PageUp, QtCore.Qt.Key_Backspace):
            self.load(self.i - 1)
        elif key == QtCore.Qt.Key_U:
            self.next_unreviewed()
        else:
            super().keyPressEvent(e)

    def closeEvent(self, e):
        for r in self.recs.values():
            r.close()
        super().closeEvent(e)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--reviewer", default=getpass.getuser())
    ap.add_argument("--target", choices=["all", "qc", "att"], default="all")
    ap.add_argument("--review-root", type=Path, help="override the review-package root recorded in the run")
    ap.add_argument("--ledger", default="id_pass",
                    help="ledger folder inside each package whose names are drawn (default id_pass; e.g. id_verified)")
    ap.add_argument("--browse", action="store_true", help="start in browse mode (answers shown, not blind)")
    ap.add_argument("--view-width", type=int, default=440)
    ap.add_argument("--smoke-test", action="store_true", help="open, render the first item, close")
    ap.add_argument("--screenshot", type=Path, help="with --smoke-test: save the window as this PNG")
    args = ap.parse_args(argv)
    app = QtWidgets.QApplication([])
    win = Main(args.run, args.reviewer, args.target, args.review_root, args.view_width, browse=args.browse,
               ledger=args.ledger)
    win.resize(1600, 1000)
    win.show()
    if args.smoke_test:
        def finish():
            win.playing = False
            win.seek((win.interval[0] + win.interval[1]) // 2)
            if args.screenshot:
                win.grab().save(str(args.screenshot))
            app.quit()
        QtCore.QTimer.singleShot(2500, finish)
    code = app.exec_()
    if args.smoke_test:
        print(f"smoke test: item {win.row().candidate_id}, names certified "
              f"{100 * float(win.name_rows[0].mean()):.0f}% of the clip, 3D view {win.view3d.width()}x"
              f"{win.view3d.height()}, trace {'yes' if win.trace is not None else 'no'}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
