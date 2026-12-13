"""Event review GUI (version 2): decide the queued events of one recording, one short clip each.

``python -m scripts.review.event_gui <package or folder of packages> [--appearance <package>/appearance/<run>]``

The queue (``event_queue build``) holds only what still needs a human after the ID-pass: appearance
disagreements with kept names, ranges the ID-pass discarded, and the skeleton jumps / wrong body
lengths left after the automatic spike repair. Events whose frames overlap are one event (any fish;
``event_queue.merge_same_stretch``; appearance events stay alone); a merged event starts from its
members' earlier decisions. Each item plays as a clip (the event +- 1 s, looping,
0.5x by default) in the three cameras and a 3D view. The timeline under it: the event (yellow outline),
one lane per fish with its plan, the ID-pass status, the appearance agreement, the body step per frame
(dashed: 6 mm) and the body length against the track's median (band: 0.65-1.25); a click on a fish lane
chooses that fish.

Nothing changes unless the reviewer changes it: an item opens on the tracked 3D (the machine's
suggestion is only shown as text), paused on its problem frame. Every key previews; Enter saves what is
shown and moves on; Ctrl+Z undoes step by step (inside an edit: the last point).

The steps (decision ``edit``; ``event_queue.apply_plan``, the same code the export runs):

1. choose a fish: click its skeleton (Ctrl+click adds / removes), 7 / 8 / 9, or its timeline lane
2. drop its wrong frames: [ at the first, ] at the last (inclusive), D drops or gives back one frame,
   Backspace / Delete gives back the run under the frame. Frames not dropped stay as tracked. Orange at
   the top of a fish's lane: its 3D (after the changes) projects more than ``TOP_ERR_PX`` from the top
   detection - candidates to drop
3. E (mouse on the wrong camera) on a few dropped frames: this fish's points in that camera on this frame
   are cleared, click mouth, pectoral, tail there; the other cameras keep its 2D detections (hollow
   points: drag a wrong one, right-click removes it). Shift+E clears nothing. E / Enter ends, Esc drops,
   X removes a hand-placed frame
4. the dropped frames are filled between the kept frame on each side and the hand-placed frames: by
   default (5) rebuilt from SLEAP's 2D detections - every detection, followed frame by frame from both
   key frames (``event_queue.track_2d``), triangulated with the top anchor and the fish's usual lengths -
   and only what SLEAP did not detect interpolated; 2 interpolates everything (node by node) - the run
   under the frame, else all runs of the chosen fish. Ctrl+1 / 2 / 3
   leave the top / side1 / side2 camera out for the chosen fish. Top anchor (Shift+5, default on): a node
   lies on the top camera's ray, so it matches the top detection exactly; the side cameras give only its
   depth. Turn it off where the fish points at the top camera (stands up, dives)
5. Enter saves; Ctrl+Z undoes step by step

Too tangled to repair node by node (body parts of different fish mixed): G, the guide. Identity and the
rough 3D course are what is kept; every node is not. G guides the event's stretch for all its fish by NAME,
widens the top camera and plays from 0.3 s before the stretch, slowly (the stretch in at most 15 s): follow
the fish. It stops at each key frame (about every 0.5 s, at most 5 per name); names not yet clicked there are
not drawn. In the top camera click F's, M1's, M2's body (press on the body, release toward the head for its
heading); then it plays on. Left / Right first if another frame nearby is clearer. It stops on the first
frame after the stretch: check the names (a red CHECK line if the first / last clicks fit the names exchanged),
Enter. Each name is moved as one rigid body from the tracked pose before the stretch through the clicks to the
tracked pose after it (``event_queue.apply_guide``); no SLEAP body part is used inside. A key's depth: a side
click right after the top click, else both side cameras' SLEAP detections when they agree, else interpolated.
7 / 8 / 9 choose F / M1 / M2, right-click in the top camera removes a key, X all keys of the frame, [ / ] move
the stretch's first / last frame, G again plays on, Shift+G drops the guide. Exported as position_source 10
``guided``.

P - partner fix (default on): where a fish was corrected, another fish's detection lying within
``CLAIM_PX`` of its corrected nodes or of a point the reviewer placed for it (same camera, same frame) is
taken to belong to the corrected fish; the other fish's node is rebuilt without it from its other
cameras, else interpolated (red x on the detection, red band in that fish's lane). 3 - back to the
tracked 3D for the chosen fish. 4 - discard the chosen fish. 1 - ID-pass or appearance names for the whole
event (appearance and discarded events); right only in part: S splits the event at the frame, 1 in the
right half only.

Seeing (display only): O all lines off / on, H only the chosen fish, T the tracked skeleton (grey) under
a correction, F the cameras follow the chosen fish, + / - line width, wheel zooms a camera about the
pointer, right / middle drag pans, Z first undoes the wheel zoom, then the clip zoom off / on;
double-click a camera to show it alone. S splits the event at the frame into two decided separately
(``splits.csv``), Shift+S joins them. PageDown / PageUp (or . and ,) next / previous item, U next
undecided, Space play, R replay, Left / Right one frame (Shift: 10), Up / Down speed.

Decisions are written at every save to ``<package>/event_review/decisions.csv`` (start / end: the
event's own frames, where names apply; column ``plan``: the JSON of ``event_queue.format_plan``, per fish
its dropped runs and cameras; older ``bridge`` / ``from2d`` rows and earlier ``intervals`` plans open as the
equivalent dropped frames) and
appended to ``decisions.log.jsonl``; hand-placed points to ``manual_points.csv`` (``origin`` click or
detection). Human-made data: copy them to the shared asset storage after a session. The ID-pass ledger is
never written. ``export_events`` makes the complete 3D file when all are decided.
"""

from __future__ import annotations

import argparse
import copy
import getpass
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PyQt5 import QtCore, QtGui, QtWidgets

from scripts.review import event_queue as Q
from scripts.review import id_correct as C
from scripts.review import id_segments as S
from scripts.review import dlt, scene3d
from scripts.review.export_events import DECISION_COLUMNS, inherit_merged, read_decisions, top_anchor_of
from scripts.review.review_gui import LABEL_COLORS, VIEWS, ProxyVideo, proxy_fps

PAD_S = 1.0
SPEEDS = (0.1, 0.25, 0.5, 1.0)
DEFAULT_SPEED = 0.5
TRAIL_S = 0.5
CROP_PAD, CROP_MIN = 60, 150            # proxy pixels
FOLLOW_PAD, FOLLOW_MIN = 25, 70         # proxy pixels: F follows the chosen fish this tightly
PICK_PX = 45                            # a click selects the fish whose skeleton is this close (screen pixels)
WHEEL_STEP = 0.8                        # one wheel notch zooms the camera in by this factor
LINE_SCALES = (0.35, 0.5, 0.7, 1.0, 1.4, 2.0)
SETTINGS = ("medaka-mating-pipeline", "event_gui")
GREY = (160, 160, 160)
STATUS_RGB = {S.NOT_ANALYSED: (25, 25, 25), S.UNWATCHED: (90, 90, 100), S.WATCHED_SAFE: (63, 163, 77),
              S.WATCHED_DANGER: (150, 170, 60), S.UNUSABLE: (200, 60, 60)}
APPEAR_RGB = ((45, 45, 45), (63, 163, 77), (230, 60, 200))
APPEAR_BGR = (200, 60, 230)     # label text where appearance names a fish differently from the ID-pass
KEYS = {"appearance": "1", "bridge": "2", "keep": "3", "discard": "4", "from2d": "5"}
METHOD_TEXT = {"interp": "interpolated", "sleap": "rebuilt from SLEAP 2D", "from2d": "rebuilt from 2D (given detections)"}
REBUILT = ("sleap", "from2d")
TOP_ERR_PX = 15.0       # source px: the 3D projected into the top camera this far from the top detection
GUIDE_LEAD_S = 0.3      # the guide's playback starts this long before the stretch (names still trusted there)
GUIDE_PLAY_S = 15.0     # ... and plays the stretch in about this long at most (0.25x - 1x)
TEXT = {"appearance": "names: ID-pass / appearance",
        "bridge": "fill dropped frames: interpolate only",
        "keep": "this fish back to my 3D (clears its drops, hand frames)",
        "discard": "discard this fish (on / off)",
        "from2d": "fill dropped frames: from SLEAP 2D (default; Ctrl+1/2/3 cameras)"}
NODE_LETTERS = {"mouth": "M", "pectoral": "P", "tail": "T"}
PROPOSAL_TEXT = {"appearance": "appearance names", "bridge": "bridge the positions", "keep": "nothing",
                 "discard": "discard", "from2d": "positions from 2D"}


class Data:
    def __init__(self, package: Path, appearance: Path | None):
        self.package = package
        self.folder = package / Q.FOLDER
        if not (self.folder / "events.csv").is_file():
            raise SystemExit(f"no event list; run python -m scripts.review.event_queue build {package} --appearance ...")
        self.events = Q.load_events(self.folder)
        self.pkg = Q.load_package(package)
        self.state = Q.id_pass_state(package, self.pkg)
        self.fps = self.pkg["fps"]
        self.first = int(self.pkg["frames"][0])
        self.names = self.state["names"]
        nn = self.pkg["node_names"]
        self.pect, self.head, self.tail = nn.index("pectoral"), nn.index("mouth"), nn.index("tail")
        self.nodes, _ = Q.despike_tracks(self.pkg["nodes"], self.pect)
        p = self.nodes[:, :, self.pect]
        self.step = np.r_[np.zeros((1, 3)), np.linalg.norm(np.diff(p, axis=0), axis=2)]
        length = (np.linalg.norm(self.nodes[:, :, self.head] - p, axis=2)
                  + np.linalg.norm(self.nodes[:, :, self.tail] - p, axis=2))
        self.length_ratio = length / np.nanmedian(length, axis=0)
        with np.load(package / "review_data.npz") as z:
            self.kp, self.proj = np.asarray(z["kp2d"]), np.asarray(z["proj2d"])
            self.edges = [tuple(int(x) for x in e) for e in z["edges"]]
        proxy_dir = package.parent / "proxy"
        man = json.loads((proxy_dir / "proxy_manifest.json").read_text(encoding="utf-8"))
        self.videos = [ProxyVideo(proxy_dir / man["views"][v]["full_file"], cache=64, fps=proxy_fps(man, v, False))
                       for v in VIEWS]
        self.scale = [man["views"][v]["proxy_width"] / man["views"][v]["source_width"] for v in VIEWS]
        self.lo, self.hi = scene3d.bounds(self.pkg["xyz"])
        self.det, self.slots = Q.load_detections(package)       # every SLEAP detection, for the "sleap" fill
        self.raw_events = Q.load_events(self.folder, merge=False)
        self.cam = [dlt.fit(self.pkg["xyz"], self.proj[:, :, v]) for v in range(len(VIEWS))]
        self.app_codes = self.app_bins = self.app_logp = None
        self.pect_pos = self.nodes[:, :, self.pect]
        if appearance is not None:
            app = C.Appearance.load(appearance)
            self.app_logp = app.logp
            self.app_bins = C.appearance_bins(app, self.first, self.fps)
            self.app_codes = C.agreement_codes(self.app_bins, self.names, self.first)

    def t(self, frame: int) -> int:
        return int(np.clip(frame - self.first, 0, len(self.pkg["frames"]) - 1))

    def name(self, t: int, k: int) -> str:
        i = int(self.names[t, k])
        return C.LABELS[i] if i >= 0 else "?"


def bridged(nodes: np.ndarray, a: int, b: int, anchors=(), fixed: dict | None = None) -> np.ndarray:
    """``(b - a + 1, N, 3)`` nodes of frames ``a..b`` (indices) linearly interpolated in time between
    frames ``a - 1``, the anchors inside the range and ``b + 1``, as the export does; ``fixed``
    ``{index: (N, 3)}`` gives hand-placed frames, kept and passed through."""
    fixed = fixed or {}
    src = nodes.copy() if fixed else nodes
    for f, v in fixed.items():
        have = np.isfinite(v).all(axis=1)
        src[f, have] = v[have]
    keep = sorted({max(a - 1, 0), min(b + 1, len(nodes) - 1)} | {f for f in [*anchors, *fixed] if a <= f <= b})
    keep = [f for f in keep if np.isfinite(src[f]).all()] or [max(a - 1, 0)]
    t = np.arange(a, b + 1)
    out = np.empty((len(t),) + nodes.shape[1:])
    for j in range(nodes.shape[1]):
        for c in range(3):
            out[:, j, c] = np.interp(t, keep, src[keep, j, c])
    return out


project = dlt.project


def clamp_box(box, W: int, H: int) -> tuple[float, float, float, float]:
    """``(x0, y0, w, h)`` moved (and shrunk if needed) to lie inside a ``W`` x ``H`` image."""
    x0, y0, w, h = box
    w, h = min(w, W), min(h, H)
    return float(np.clip(x0, 0, W - w)), float(np.clip(y0, 0, H - h)), float(w), float(h)


def fit_box(pts: np.ndarray, aspect: float, W: int, H: int, pad: float, min_size: float):
    """The box of width / height ``aspect`` around the points ``(n, 2)`` plus ``pad``; the whole image if none."""
    pts = pts[np.isfinite(pts).all(axis=1)] if len(pts) else pts
    if not len(pts):
        return 0.0, 0.0, float(W), float(H)
    (x0, y0), (x1, y1) = pts.min(axis=0) - pad, pts.max(axis=0) + pad
    cw, ch = max(x1 - x0, min_size), max(y1 - y0, min_size)
    cw, ch = (ch * aspect, ch) if cw / ch < aspect else (cw, cw / aspect)
    cw, ch = min(cw, W), min(ch, H)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return clamp_box((cx - cw / 2, cy - ch / 2, cw, ch), W, H)


def zoom_box(box, cx: float, cy: float, factor: float, W: int, H: int, min_size: float = 30.0):
    """``box`` scaled by ``factor`` (< 1 zooms in) about the image point ``(cx, cy)``, which stays where it is
    on screen; the aspect is kept and the box stays inside the image."""
    x0, y0, w, h = box
    nw = float(np.clip(w * factor, min_size, W))
    nh = nw * h / w
    if nh > H:
        nh, nw = float(H), H * w / h
    return clamp_box((cx - (cx - x0) * nw / w, cy - (cy - y0) * nh / h, nw, nh), W, H)


def skeleton_samples(pts: np.ndarray, edges) -> np.ndarray:
    """Points along a skeleton's edges (``pts`` ``(N, 2)``, NaN where missing): what a click is measured to."""
    out = [pts[np.isfinite(pts).all(axis=1)]]
    for a, b in edges:
        if np.isfinite(pts[[a, b]]).all():
            out.append(pts[a] + np.linspace(0, 1, 9)[:, None] * (pts[b] - pts[a]))
    return np.concatenate(out) if out else np.empty((0, 2))


def prefill_clicks(kp_frame_fish: np.ndarray) -> dict:
    """``{view: [(u, v) or None per node]}`` from one fish's 2D detections ``(V, N, 2)`` (source pixels):
    E starts from these, so only the wrong points need moving."""
    out = {}
    for v, pts in enumerate(kp_frame_fish):
        row = [(float(p[0]), float(p[1])) if np.isfinite(p).all() else None for p in pts]
        if any(q is not None for q in row):
            out[v] = row
    return out


def nearest_point(points: list, x: float, y: float, max_dist: float) -> int | None:
    """Index of the point of ``points`` (``(x, y)`` or None) closest to ``(x, y)``, if within ``max_dist``."""
    best, best_d = None, max_dist
    for j, q in enumerate(points):
        if q is None:
            continue
        dist = float(np.hypot(q[0] - x, q[1] - y))
        if dist <= best_d:
            best, best_d = j, dist
    return best


def nearest_fish(samples: dict, x: float, y: float, max_dist: float) -> int | None:
    """The fish ``k`` of ``{k: (n, 2) screen points}`` closest to ``(x, y)``, if within ``max_dist``."""
    best, best_d = None, max_dist
    for k, pts in samples.items():
        if not len(pts):
            continue
        dist = float(np.min(np.hypot(pts[:, 0] - x, pts[:, 1] - y)))
        if dist <= best_d:
            best, best_d = k, dist
    return best


class ViewLabel(QtWidgets.QLabel):
    """A camera: click (on release, so a drag is not a click), left drag (moves a node while placing nodes),
    right / middle drag pans, wheel zooms."""
    double_clicked = QtCore.pyqtSignal()
    clicked = QtCore.pyqtSignal(float, float, bool)        # x, y in the label, right button
    wheeled = QtCore.pyqtSignal(float, float, float)       # x, y, notches (+ = away from the user)
    panned = QtCore.pyqtSignal(float, float)               # dx, dy in screen pixels
    dragged = QtCore.pyqtSignal(float, float, int)         # x, y, phase: 0 left press, 1 move, 2 release

    def __init__(self):
        super().__init__()
        self.setMinimumSize(160, 160)
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.setStyleSheet("background:black;")
        self._press, self._last, self._dragging, self._skip_release = None, None, False, False

    def mouseDoubleClickEvent(self, _e):
        self._skip_release = True                         # its release is not a second click
        self.double_clicked.emit()

    def mousePressEvent(self, e):
        self._press = self._last = (e.x(), e.y(), e.button())
        self._dragging = False
        if e.button() == QtCore.Qt.LeftButton:
            self.dragged.emit(float(e.x()), float(e.y()), 0)

    def mouseMoveEvent(self, e):
        if self._press is None:
            return
        if self._press[2] == QtCore.Qt.LeftButton:
            self.dragged.emit(float(e.x()), float(e.y()), 1)
            return
        if not self._dragging and abs(e.x() - self._press[0]) + abs(e.y() - self._press[1]) > 4:
            self._dragging = True
        if self._dragging:
            self.panned.emit(float(e.x() - self._last[0]), float(e.y() - self._last[1]))
            self._last = (e.x(), e.y(), self._press[2])

    def mouseReleaseEvent(self, e):
        press, dragging, skip = self._press, self._dragging, self._skip_release
        self._press, self._dragging, self._skip_release = None, False, False
        if press is not None and press[2] == QtCore.Qt.LeftButton:
            self.dragged.emit(float(e.x()), float(e.y()), 2)
        if press is None or dragging or skip:
            return
        self.clicked.emit(float(e.x()), float(e.y()), press[2] == QtCore.Qt.RightButton)

    def wheelEvent(self, e):
        self.wheeled.emit(float(e.x()), float(e.y()), e.angleDelta().y() / 120)


def show(label: QtWidgets.QLabel, bgr: np.ndarray):
    rgb = np.ascontiguousarray(bgr[:, :, ::-1])
    q = QtGui.QImage(rgb.data, rgb.shape[1], rgb.shape[0], 3 * rgb.shape[1], QtGui.QImage.Format_RGB888)
    label.setPixmap(QtGui.QPixmap.fromImage(q.copy()))


class View3D(QtWidgets.QLabel):
    changed = QtCore.pyqtSignal()

    def __init__(self):
        super().__init__()
        self.orbit = scene3d.Orbit()
        self.setMinimumSize(160, 160)
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        self.setStyleSheet("background:black;")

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


class Timeline(QtWidgets.QWidget):
    """The clip under the cameras: the event, one lane per fish with its plan, the ID-pass status, the
    appearance agreement, the body step per frame and the body length."""
    seek = QtCore.pyqtSignal(int)
    HS = (0.06, 0.09, 0.09, 0.09, 0.065, 0.065, 0.25, 0.25)     # event, 3 fish lanes, ID-pass, appear., step, length

    def __init__(self, win):
        super().__init__()
        self.win = win
        self.setMinimumHeight(200)

    def _x(self, f):
        a, b = self.win.span
        return (f - a) / max(b - a, 1) * (self.width() - 1)

    def _rect(self, f0, f1, top, hh, inset=0.0):
        return QtCore.QRectF(self._x(f0), top + hh * inset, max(self._x(f1 + 1) - self._x(f0), 2), hh * (1 - 2 * inset))

    def paintEvent(self, _e):
        win, d = self.win, self.win.d
        p = QtGui.QPainter(self)
        w, h = self.width(), self.height()
        f = max(10, int(h / 18))
        font = p.font()
        font.setPixelSize(f)
        p.setFont(font)
        p.fillRect(self.rect(), QtGui.QColor(34, 34, 34))
        hs = [h * x for x in self.HS]
        tops = np.cumsum([0] + hs)
        a, b = win.span
        ta, tb = d.t(a), d.t(b)
        mid = min(max((ta + tb) // 2, 0), len(d.names) - 1)
        xs = [self._x(d.first + t) for t in range(ta, tb + 2)]
        # the event's own frames: an outline, so nothing is hidden under it
        cur = win.row()
        for sib in win.siblings().itertuples():                 # the other halves of a split event, dimmed
            if sib.event_id != cur.event_id:
                p.fillRect(self._rect(sib.start, sib.end, tops[0], hs[0], 0.3), QtGui.QColor(120, 105, 30))
        p.setPen(QtGui.QPen(QtGui.QColor(230, 200, 0), 2))
        p.setBrush(QtCore.Qt.NoBrush)
        p.drawRect(self._rect(int(cur.start), int(cur.end), tops[0], hs[0], 0.15))
        g = win.plan.get("guide")
        if g:                                                   # the guide's range and its suggested key frames
            p.setPen(QtGui.QPen(QtGui.QColor(0, 200, 240), 2))
            p.drawRect(self._rect(g["a"], g["b"], tops[0], hs[0], 0.3))
            for fk in win.guide_suggested():
                done = not win.guide_missing(fk)
                p.fillRect(QtCore.QRectF(self._x(fk) - 2, tops[0], 4, hs[0]),
                           QtGui.QColor(40, 220, 120) if done else QtGui.QColor(255, 255, 255))
        # one lane per fish: intervals (interpolated: solid; from 2D: hatched), key frames (white), anchors,
        # hand-placed frames (green), frames fixed as a partner (thin band below)
        for k in range(3):
            top, hh = tops[1 + k], hs[1 + k]
            col = LABEL_COLORS.get(d.name(mid, k), GREY)
            qc = QtGui.QColor(col[2], col[1], col[0])
            p.fillRect(QtCore.QRectF(0, top + 1, w, hh - 2), QtGui.QColor(60, 60, 70) if k in win.tracks
                       else QtGui.QColor(42, 42, 46))
            fp = win.plan["fish"].get(str(k), {})
            for s_, e_, m_ in Q.normalize_drop(fp.get("drop", [])):   # dropped frames: filled, red top edge
                r = self._rect(s_, e_, top, hh, 0.2)
                p.fillRect(r, qc)
                if m_ in REBUILT:
                    p.fillRect(r, QtGui.QBrush(QtGui.QColor(20, 20, 20), QtCore.Qt.BDiagPattern))
                p.fillRect(QtCore.QRectF(r.x(), top + hh * 0.08, r.width(), hh * 0.14), QtGui.QColor(230, 50, 50))
            if win.top_err is not None:                         # 3D off the top 2D: orange, top of the lane
                off = np.flatnonzero(np.nan_to_num(win.top_err[:, k]) > TOP_ERR_PX)
                for run in (np.split(off, np.flatnonzero(np.diff(off) > 1) + 1) if len(off) else []):
                    p.fillRect(QtCore.QRectF(self._x(a + run[0]), top + 1,
                                             max(self._x(a + run[-1] + 1) - self._x(a + run[0]), 2), hh * 0.12),
                               QtGui.QColor(255, 150, 0))
            for (fm, kk) in win.manual:
                if kk == k:
                    p.fillRect(QtCore.QRectF(self._x(fm) - 2.5, top + 1, 5, hh - 2), QtGui.QColor(40, 220, 120))
            src = win.result_src[:, k] if win.result_src is not None else []
            auto = np.flatnonzero(np.asarray(src) == 4)
            if len(auto):
                for run in np.split(auto, np.flatnonzero(np.diff(auto) > 1) + 1):
                    p.fillRect(QtCore.QRectF(self._x(a + run[0]), top + hh * 0.78,
                                             max(self._x(a + run[-1] + 1) - self._x(a + run[0]), 2), hh * 0.2),
                               QtGui.QColor(255, 120, 120))
            guided = np.flatnonzero(np.asarray(src) == Q.PLAN_SOURCES.index("guide"))
            if len(guided):                                     # guided frames: cyan, hatched
                for run in np.split(guided, np.flatnonzero(np.diff(guided) > 1) + 1):
                    r_ = QtCore.QRectF(self._x(a + run[0]), top + hh * 0.25,
                                       max(self._x(a + run[-1] + 1) - self._x(a + run[0]), 2), hh * 0.5)
                    p.fillRect(r_, QtGui.QColor(0, 170, 210))
                    p.fillRect(r_, QtGui.QBrush(QtGui.QColor(230, 250, 255), QtCore.Qt.FDiagPattern))
            g = win.plan.get("guide")
            if g:                                               # its keys, on the track named so on that frame
                for lab in g["labels"]:
                    for fk in g["keys"].get(str(lab), {}):
                        if Q.guide_track(d.names, d.first, int(fk), lab) == k:
                            p.fillRect(QtCore.QRectF(self._x(int(fk)) - 2.5, top + 1, 5, hh - 2),
                                       QtGui.QColor(255, 255, 255))
            if win.pending is not None and k in win.tracks:
                p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255), 2, QtCore.Qt.DashLine))
                p.drawLine(QtCore.QPointF(self._x(win.pending), top), QtCore.QPointF(self._x(win.pending), top + hh))
            cell = QtCore.QRectF(0, top, 7.5 * f, hh)
            p.fillRect(cell, QtGui.QColor(0, 0, 0, 160))
            p.setPen(qc)
            p.drawText(cell.adjusted(3, 0, 0, 0), QtCore.Qt.AlignVCenter,
                       f"{'> ' if k in win.tracks else ''}{d.pkg['fish_ids'][k]} {d.name(mid, k)}")
        status = d.state["status"]
        for i, t in enumerate(range(ta, tb + 1)):
            p.fillRect(QtCore.QRectF(xs[i], tops[4] + 2, xs[i + 1] - xs[i] + 0.5, hs[4] - 4),
                       QtGui.QColor(*STATUS_RGB[int(status[t])]))
            if d.app_codes is not None:
                code = int(d.app_codes[min(t // d.app_bins["step"], len(d.app_codes) - 1)])
                if win.app_names is not None:                    # per frame, as the labels on the video
                    i_ = int(np.clip(d.first + t - win.span[0], 0, len(win.app_names) - 1))
                    code = 2 if (win.app_names[i_] != d.names[t]).any() else (1 if code else 0)
                p.fillRect(QtCore.QRectF(xs[i], tops[5] + 2, xs[i + 1] - xs[i] + 0.5, hs[5] - 4),
                           QtGui.QColor(*APPEAR_RGB[code]))
        # where the names change: appearance (magenta, after snapping) and the ID-pass (white, dashed)
        marks = []
        if win.app_names is not None:
            marks += [(win.span[0] + i, QtGui.QPen(QtGui.QColor(230, 60, 200), 2))
                      for i in np.flatnonzero((np.diff(win.app_names, axis=0) != 0).any(axis=1)) + 1]
        led = d.names[ta:tb + 1]
        marks += [(d.first + ta + i, QtGui.QPen(QtGui.QColor(255, 255, 255), 2, QtCore.Qt.DashLine))
                  for i in np.flatnonzero((np.diff(led, axis=0) != 0).any(axis=1)) + 1]
        for fr, pen in marks:
            p.setPen(pen)
            p.drawLine(QtCore.QPointF(self._x(fr), tops[5]), QtCore.QPointF(self._x(fr), h))
        for row, series, ref, top_v in ((6, d.step, (Q.JUMP_MM,), 15.0), (7, d.length_ratio, Q.LENGTH_RANGE, 1.6)):
            y0, hh = tops[row] + 3, hs[row] - 6

            def y_of(v, y0=y0, hh=hh, top_v=top_v):
                return y0 + hh * (1 - min(max(v, 0.0), top_v) / top_v)
            p.setPen(QtGui.QPen(QtGui.QColor(150, 150, 150), 1, QtCore.Qt.DashLine))
            for r_ in ref:
                p.drawLine(QtCore.QPointF(0, y_of(r_)), QtCore.QPointF(w, y_of(r_)))
            for k in win.tracks:
                col = LABEL_COLORS.get(d.name(mid, k), GREY)
                p.setPen(QtGui.QPen(QtGui.QColor(col[2], col[1], col[0]), 2))
                vals = series[ta:tb + 1, k]
                pts = [QtCore.QPointF(xs[i], y_of(v)) for i, v in enumerate(vals) if np.isfinite(v)]
                if len(pts) > 1:
                    p.drawPolyline(QtGui.QPolygonF(pts))
        p.setPen(QtGui.QColor(215, 215, 215))
        for i, name in ((0, "event"), (4, "ID-pass"), (5, "appear."), (6, "step mm (6)"), (7, "length/med")):
            cell = QtCore.QRectF(0, tops[i], 7.5 * f, hs[i])
            p.fillRect(cell, QtGui.QColor(0, 0, 0, 150))
            p.drawText(cell.adjusted(3, 0, 0, 0), QtCore.Qt.AlignVCenter, name)
        for sec in range(int((b - a) / d.fps) + 1):
            x = self._x(a + sec * d.fps)
            p.drawLine(QtCore.QPointF(x, h - 6), QtCore.QPointF(x, h))
        p.setPen(QtGui.QPen(QtGui.QColor(255, 60, 60), 2))
        x = self._x(win.pos)
        p.drawLine(QtCore.QPointF(x, 0), QtCore.QPointF(x, h))
        p.end()

    def mousePressEvent(self, e):
        a, b = self.win.span
        f = int(a + e.x() / max(self.width() - 1, 1) * (b - a))
        y = e.y() / max(self.height(), 1)
        if y < self.HS[0]:                                      # the event row: pick a half of a split event
            for sib in self.win.siblings().itertuples():
                if sib.start <= f <= sib.end and sib.event_id != self.win.row().event_id:
                    self.win.goto(sib.event_id, f)
                    return
        lane = int((y - self.HS[0]) // self.HS[1]) if self.HS[0] <= y < self.HS[0] + 3 * self.HS[1] else None
        if lane is not None and 0 <= lane < 3 and not self.win.edit:   # a click on a fish lane chooses that fish
            self.win.tracks = [lane]
            self.win.crops = {}
            self.win.changed()
        self.seek.emit(f)


class Main(QtWidgets.QMainWindow):
    def __init__(self, package: Path, appearance: Path | None, reviewer: str):
        super().__init__()
        self.d = Data(package, appearance)
        self.reviewer = reviewer
        self.decisions_path = self.d.folder / "decisions.csv"
        self.log_path = self.d.folder / "decisions.log.jsonl"
        dec = read_decisions(self.d.folder)
        self.decisions = {r.event_id: {c: getattr(r, c) for c in DECISION_COLUMNS[1:]} for r in dec.itertuples()}
        for e in self.d.events.itertuples():                   # merged events: their members' decisions
            if e.event_id not in self.decisions and ";" in str(getattr(e, "members", "")):
                md = Q.merged_decision(e, self.d.raw_events, self.decisions)
                if md and md["complete"]:
                    self.decisions[e.event_id] = {**{c: md.get(c, "") for c in DECISION_COLUMNS[1:]},
                                                  "inherited": md["note"]}
        self.items = self.d.events
        self.i, self.pos, self.playing, self.speed = 0, 0.0, True, DEFAULT_SPEED
        self.zoom_on, self.solo = True, None
        self.edit, self.view_tf = None, {}
        # display only (nothing saved with a decision): lines on / off, only the chosen fish, follow it,
        # line width, and the wheel zoom of each camera
        self.settings = QtCore.QSettings(*SETTINGS)
        self.overlay = True
        self.only_chosen = self.settings.value("only_chosen", False, type=bool)
        self.follow = self.settings.value("follow", False, type=bool)
        self.line_scale = float(self.settings.value("line_scale", 1.0, type=float))
        self.follow_zoom = 1.0
        self.manual_box, self.view_box, self.view_shape, self.pick_pts = {}, {}, {}, {}
        self.drag, self.press_on_point = None, False          # (view, node) being dragged while placing nodes
        self.show_tracked = False                             # T: the tracked skeleton under a correction (grey)
        self.guide_label, self.guide_press, self.guide_cur, self.guide_last = 0, None, None, None
        self.guide_play, self.speed_saved = False, None        # guided playback: stops at each key frame
        self.undo_stack, self.pending, self.result_key = [], None, None
        self.result = self.result_src = self.claimed = self.top_err = None
        self.manual_path = self.d.folder / Q.MANUAL_FILE
        self.manual_saved = Q.read_manual(self.d.folder)
        self.t_item, self.last_tick = time.time(), time.time()
        self.setWindowTitle(f"Event review - {package.parent.name}/{package.name} - reviewer {reviewer}")
        self._build()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(20)
        self.load(next((k for k, r in self.items.iterrows() if r.event_id not in self.decisions), 0))

    # ---- layout
    def _build(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        top = QtWidgets.QHBoxLayout()
        self.header = QtWidgets.QLabel()
        top.addWidget(self.header, 1)
        self.filters = {}
        for key, values in (("group", ["all", "identity", "geometry"]), ("state", ["all", "undecided", "decided"])):
            box = QtWidgets.QComboBox()
            box.addItems(values)
            box.currentIndexChanged.connect(self.apply_filter)
            top.addWidget(QtWidgets.QLabel(key))
            top.addWidget(box)
            self.filters[key] = box
        lay.addLayout(top)
        self.split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.split.setHandleWidth(8)
        views = QtWidgets.QWidget()
        grid = QtWidgets.QHBoxLayout(views)
        self.cam_grid = grid
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(3)
        self.cams = []
        for v in range(3):
            lab = ViewLabel()
            lab.double_clicked.connect(lambda v=v: None if self.edit else self.toggle_solo(v))
            lab.clicked.connect(lambda x, y, right, v=v: self.view_click(v, x, y, right))
            lab.wheeled.connect(lambda x, y, n, v=v: self.view_wheel(v, x, y, n))
            lab.panned.connect(lambda dx, dy, v=v: self.view_pan(v, dx, dy))
            lab.dragged.connect(lambda x, y, phase, v=v: self.view_drag(v, x, y, phase))
            grid.addWidget(lab, 1)
            self.cams.append(lab)
        self.view3d = View3D()
        self.view3d.changed.connect(self.render)
        grid.addWidget(self.view3d, 1)
        self.split.addWidget(views)
        self.timeline = Timeline(self)
        self.timeline.seek.connect(self.seek)
        self.split.addWidget(self.timeline)
        bottom = QtWidgets.QWidget()
        bl = QtWidgets.QHBoxLayout(bottom)
        self.info = QtWidgets.QLabel()
        self.info.setWordWrap(True)
        self.info.setTextFormat(QtCore.Qt.RichText)
        self.info.setStyleSheet("background:#f2f2f2; padding:6px;")
        bl.addWidget(self.info, 3)
        box = QtWidgets.QVBoxLayout()
        self.buttons = {}
        for dec in Q.DECISIONS:
            btn = QtWidgets.QPushButton(f"{KEYS[dec]}  {TEXT[dec]}")
            btn.clicked.connect(lambda _c, dec=dec: self.press(dec))
            box.addWidget(btn)
            self.buttons[dec] = btn
        self.accept_btn = QtWidgets.QPushButton("Enter  SAVE what is shown and go on")
        self.accept_btn.clicked.connect(self.decide)
        box.addWidget(self.accept_btn)
        nav_row = QtWidgets.QHBoxLayout()
        for text, step in (("<  previous  (PgUp or ,)", -1), ("next  (PgDn or .)  >", 1)):
            btn = QtWidgets.QPushButton(text)
            btn.clicked.connect(lambda _c, step=step: self.load(self.i + step))
            nav_row.addWidget(btn)
        box.addLayout(nav_row)
        bl.addLayout(box, 2)
        self.split.addWidget(bottom)
        self.split.setStretchFactor(0, 6)
        self.split.setStretchFactor(1, 2)
        self.split.setStretchFactor(2, 1)
        self.info.setMinimumHeight(60)
        saved = self.settings.value("splitter")
        if saved is None or not self.split.restoreState(saved):
            self.split.setSizes([620, 200, 180])               # cameras get most of the height
        self.split.splitterMoved.connect(lambda *_: self.settings.setValue("splitter", self.split.saveState()))
        lay.addWidget(self.split, 1)
        nav = QtWidgets.QHBoxLayout()
        self.frame_label = QtWidgets.QLabel()
        self.progress = QtWidgets.QLabel()
        nav.addWidget(self.frame_label, 1)
        nav.addWidget(self.progress)
        lay.addLayout(nav)
        self.setCentralWidget(w)
        for wdg in w.findChildren(QtWidgets.QAbstractButton) + w.findChildren(QtWidgets.QComboBox):
            wdg.setFocusPolicy(QtCore.Qt.NoFocus)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        f = float(np.clip(self.height() / 950.0, 0.8, 2.2))
        self.setStyleSheet(f"QLabel, QPushButton, QComboBox {{ font-size: {round(13 * f)}px; }}")
        self.info.setStyleSheet(f"background:#f2f2f2; padding:6px; font-size:{round(15 * f)}px;")
        self.render()

    # ---- items
    def apply_filter(self, *_):
        d = self.d.events
        g, st = self.filters["group"].currentText(), self.filters["state"].currentText()
        if g != "all":
            d = d[d.group == g]
        if st != "all":
            done = d.event_id.isin(list(self.decisions))
            d = d[done if st == "decided" else ~done]
        if not len(d):
            self.statusBar().showMessage("no item matches the filter", 4000)
            return
        current = self.row().event_id
        self.items = d.reset_index(drop=True)
        hit = np.flatnonzero(self.items.event_id.to_numpy() == current)
        self.load(int(hit[0]) if len(hit) else 0)

    def row(self):
        return self.items.iloc[self.i]

    def load(self, i: int):
        self.i = int(np.clip(i, 0, len(self.items) - 1))
        r, d = self.row(), self.d
        prev = self.decisions.get(r.event_id)
        self.inherited = prev.get("inherited", "") if prev else ""
        if prev is None and ";" in str(getattr(r, "members", "")):   # partly decided before the merge: prefill
            md = Q.merged_decision(r, d.raw_events, self.decisions)
            if md:
                prev, self.inherited = {c: md.get(c, "") for c in DECISION_COLUMNS[1:]}, md["note"] + " (partly)"
        self.range = (int(r.start), int(r.end))                  # the event's own frames
        pad = int(PAD_S * d.fps)
        self.span = (max(d.first, int(r.root_start) - pad),
                     min(d.first + len(d.pkg["frames"]) - 1, int(r.root_end) + pad))
        self.tracks = Q.decision_tracks(r, prev.get("tracks", "") if prev else "")
        if prev:
            self.names_app, pos = Q.parse_decision(prev["decision"])
        else:                                                    # default: your 3D as it is, nothing changed
            self.names_app, pos = Q.parse_decision(r.proposal)[0], "keep"
        self.discard = pos == "discard"
        self.plan = Q.parse_plan(prev.get("plan", "")) if prev and pos == "edit" else Q.empty_plan()
        if prev and pos in ("bridge", "from2d"):                 # an older decision, shown as dropped frames
            a, b = int(prev["start"]), int(prev["end"])
            for k in self.tracks:
                fp = Q.fish_plan(self.plan, k)
                Q.drop_frames(fp, a, b, "interp" if pos == "bridge" else "from2d")
                for f in Q.parse_anchors(prev.get("anchors", "")):
                    Q.keep_frames(fp, f, f)
                if pos == "from2d":
                    fp["views"] = Q.parse_views(prev.get("views", ""))
            self.plan["top_anchor"] = top_anchor_of(prev.get("top_anchor", True))
        self.edit, self.pending, self.undo_stack, self.result_key = None, None, [], None
        self.guide_press = self.guide_cur = self.guide_last = None
        self.guide_stop_play()
        if self.plan.get("guide"):
            self.guide_label = self.plan["guide"]["labels"][0] if self.plan["guide"]["labels"] else 0
        mine = Q.manual_for(self.manual_saved, r)
        self.manual = {key: {"nodes": nodes, **self.clicks_of(mine, *key)}
                       for key, nodes in Q.manual_nodes(mine, list(d.pkg["node_names"])).items()}
        self.playing, self.t_item = False, time.time()
        self.crops, self.manual_box, self.follow_zoom = {}, {}, 1.0
        allowed = Q.event_options(r, d.app_bins is not None)
        self.app_names = (Q.appearance_naming(d.app_bins, d.names, d.first, *self.span, d.app_logp, d.pect_pos)
                          if d.app_bins is not None else None)
        self.pos = float(self.focus_frame(r))
        self.fit_layout()
        self.update_preview()
        for dec, btn in self.buttons.items():
            on = dec in allowed or dec != "appearance"
            btn.setEnabled(on)
            btn.setToolTip("" if on else DISABLED_TIP)
            if dec == "appearance":                              # say why 1 does nothing here
                btn.setText(f"{KEYS[dec]}  {TEXT[dec]}" if on else
                            f"{KEYS[dec]}  names: not for this event (geometry events keep the ID-pass names)")
        self.style_buttons()
        self.update_info()
        self.render()

    def focus_frame(self, r) -> int:
        """Where an item opens: the problem frame of its range."""
        d, (a, b) = self.d, self.range
        ta, tb = d.t(a), d.t(b)
        if r.kind == "appearance":
            return a
        if r.group == "identity":
            marks = []
            if self.app_names is not None:
                lo = a - self.span[0]
                seg = self.app_names[max(lo - 1, 0):b - self.span[0] + 1]
                marks += [self.span[0] + max(lo - 1, 0) + 1 + int(i)
                          for i in np.flatnonzero((np.diff(seg, axis=0) != 0).any(axis=1))]
            led = d.names[ta:tb + 1]
            marks += [a + 1 + int(i) for i in np.flatnonzero((np.diff(led, axis=0) != 0).any(axis=1))]
            marks = [f for f in marks if a <= f <= b]
            if marks:
                return min(marks)
            return a + int(np.nan_to_num(d.step[ta:tb + 1]).max(axis=1).argmax())
        tr = Q.event_tracks(r)
        steps = np.nan_to_num(d.step[ta:tb + 1][:, tr])
        if steps.max() > Q.JUMP_MM:
            return a + int(steps.max(axis=1).argmax())
        dev = np.nan_to_num(np.abs(d.length_ratio[ta:tb + 1][:, tr] - 1.0))
        return a + int(dev.max(axis=1).argmax())

    def update_preview(self):
        """Every fish over the clip after the plan (and the hand-placed frames, the one being placed too)."""
        d = self.d
        hand = {key: m["nodes"] for key, m in self.manual.items()}
        if self.edit:
            nodes, _err = self.edit_nodes()
            if np.isfinite(nodes).all(axis=1).any():
                hand[(self.edit["frame"], self.edit["track"])] = nodes
        names = list(d.pkg["node_names"])
        placed = {}                                              # the reviewer's own points: partner evidence
        entries = list(self.manual.items()) + ([((self.edit["frame"], self.edit["track"]), self.edit)]
                                               if self.edit else [])
        for key_, m_ in entries:
            for v, pts in m_["clicks"].items():
                got = {names[j]: q for j, q in enumerate(pts)
                       if q is not None and m_.get("origin", {}).get((v, j), "click") == "click"}
                if got:
                    placed.setdefault(key_, {})[v] = got
        key = (Q.format_plan(self.plan), tuple(sorted((f, k, np.nan_to_num(v).round(4).tobytes())
                                                      for (f, k), v in hand.items())),
               repr(sorted((k_, sorted(v_.items())) for k_, v_ in placed.items())))
        if key != self.result_key:
            self.result, self.result_src, self.claimed = Q.apply_plan(d.nodes, d.kp, d.cam, self.plan, hand, d.first,
                                                                      *self.span, clicks=placed, det=d.det,
                                                                      slots=d.slots, pect=d.pect, names=d.names,
                                                                      head=d.head)
            self.result_key = key
            lo, hi = d.t(self.span[0]), d.t(self.span[1])
            m_, K_, N_ = self.result.shape[:3]
            uv = project(d.cam[0], self.result.reshape(-1, 3)).reshape(m_, K_, N_, 2)
            err = np.linalg.norm(uv - d.kp[lo:hi + 1, :, 0], axis=3)
            with np.errstate(all="ignore"):
                self.top_err = np.where(np.isfinite(err).any(axis=2), np.nanmax(np.where(np.isfinite(err), err, -1), axis=2),
                                        np.nan)

    def at(self, frame: int, k: int) -> tuple[np.ndarray, int]:
        """(nodes after the plan, PLAN_SOURCES index) of track ``k`` on ``frame``."""
        i = frame - self.span[0]
        if 0 <= i < len(self.result):
            return self.result[i, k], int(self.result_src[i, k])
        return self.d.nodes[self.d.t(frame), k], 0

    # ---- the plan (per fish; nothing is saved until Enter)
    def snapshot(self):
        """Remember the state before a change, for Ctrl+Z."""
        self.undo_stack.append(copy.deepcopy({"plan": self.plan, "manual": self.manual, "names_app": self.names_app,
                                              "discard": self.discard, "tracks": list(self.tracks),
                                              "pending": self.pending}))
        del self.undo_stack[:-200]

    def undo(self):
        if self.edit:                                            # the last point placed in the cleared camera
            e = self.edit
            v = e["view"] if e["view"] is not None else max(e["clicks"], default=None)
            pts = e["clicks"].get(v, []) if v is not None else []
            placed = [j for j, q in enumerate(pts) if q is not None]
            if placed:
                pts[placed[-1]] = None
                e["origin"].pop((v, placed[-1]), None)
                self.changed()
            else:
                self.statusBar().showMessage("no point to take back in this camera (Esc drops the edit)", 3000)
            return
        if not self.undo_stack:
            self.statusBar().showMessage("nothing to undo for this event", 3000)
            return
        st = self.undo_stack.pop()
        self.plan, self.manual, self.names_app = st["plan"], st["manual"], st["names_app"]
        self.discard, self.tracks, self.pending = st["discard"], st["tracks"], st["pending"]
        self.crops = {}
        self.statusBar().showMessage(f"undone ({len(self.undo_stack)} more steps can be undone)", 3000)
        self.changed()

    def fish_label(self, k: int) -> str:
        return f"{self.d.pkg['fish_ids'][k]} ({self.d.name(self.d.t(int(self.pos)), k)})"

    def run_at(self, k: int, f: int) -> list | None:
        """The dropped run ``[first, last, method]`` of fish ``k`` holding frame ``f``."""
        return Q.drop_run_at(self.plan["fish"].get(str(k)), f)

    def has_plan(self) -> bool:
        return (bool(self.manual) or any(fp.get("drop") for fp in self.plan["fish"].values())
                or bool(self.plan.get("guide")))

    def mark_start(self):
        """[ : the first wrong frame of the chosen fish."""
        self.snapshot()
        self.pending = int(self.pos)
        self.statusBar().showMessage(f"[ at {self.pending} (first wrong frame) for "
                                     f"{', '.join(map(self.fish_label, self.tracks))}: go to the last wrong frame and "
                                     "press ]", 8000)
        self.changed()

    def mark_end(self):
        """] : the last wrong frame; frames [ .. ] of the chosen fish are dropped (filled later)."""
        if self.pending is None:
            self.statusBar().showMessage("press [ first, at the first wrong frame", 5000)
            return
        a, b = sorted((self.pending, int(self.pos)))
        self.snapshot()
        for k in self.tracks:
            Q.drop_frames(Q.fish_plan(self.plan, k), a, b)
        self.pending = None
        self.statusBar().showMessage(f"frames {a}-{b} of {', '.join(map(self.fish_label, self.tracks))} dropped and "
                                     "rebuilt from SLEAP 2D guided by the kept and hand-placed frames (2: interpolate "
                                     "only). E places some of them by hand; D gives one back", 9000)
        self.changed()

    def toggle_drop_frame(self):
        """D: drop this one frame of the chosen fish, or give it back if dropped."""
        f = int(self.pos)
        self.snapshot()
        for k in self.tracks:
            fp = Q.fish_plan(self.plan, k)
            if Q.drop_run_at(fp, f):
                Q.keep_frames(fp, f, f)
            else:
                Q.drop_frames(fp, f, f)
        self.changed()

    def delete_interval(self):
        """Backspace / Delete: give back the whole dropped run of the chosen fish under the frame."""
        f = int(self.pos)
        hit = [(k, self.run_at(k, f)) for k in self.tracks]
        hit = [(k, r) for k, r in hit if r]
        if not hit:
            self.statusBar().showMessage("no dropped frames of the chosen fish here", 3000)
            return
        self.snapshot()
        for k, (a, b, _m) in hit:
            Q.keep_frames(Q.fish_plan(self.plan, k), a, b)
        self.statusBar().showMessage(f"frames given back to {', '.join(self.fish_label(k) for k, _ in hit)}", 4000)
        self.changed()

    def set_method(self, method: str):
        """2 / 5: how the chosen fish's dropped frames are filled - the run under the frame, else all its runs."""
        f = int(self.pos)
        done = []
        for k in self.tracks:
            fp = self.plan["fish"].get(str(k))
            if not fp or not fp.get("drop"):
                continue
            run = Q.drop_run_at(fp, f)
            for a, b, _m in ([run] if run else list(fp["drop"])):
                done.append((k, a, b))
        if not done:
            self.statusBar().showMessage("drop the wrong frames first: [ at the first, ] at the last (or D for one)", 5000)
            return
        self.snapshot()
        for k, a, b in done:
            Q.drop_frames(Q.fish_plan(self.plan, k), a, b, method)
        self.statusBar().showMessage(f"dropped frames {METHOD_TEXT[method]}: "
                                     + ", ".join(f"{self.d.pkg['fish_ids'][k]} {a}-{b}" for k, a, b in done), 5000)
        self.changed()

    def reset_fish(self):
        """3: back to the tracked 3D for the chosen fish: its dropped frames, cameras and hand frames go."""
        self.snapshot()
        for k in self.tracks:
            self.plan["fish"].pop(str(k), None)
            for key in [key for key in self.manual if key[1] == k]:
                self.manual.pop(key)
        self.discard, self.pending = False, None
        self.statusBar().showMessage(f"{', '.join(map(self.fish_label, self.tracks))}: your 3D as tracked "
                                     "(Ctrl+Z brings the changes back)", 5000)
        self.changed()

    def toggle_discard(self):
        self.snapshot()
        self.discard = not self.discard
        self.changed()

    def toggle_names(self):
        if self.plan.get("guide"):
            self.statusBar().showMessage("the guide names the fish by your clicks: no appearance names with it "
                                         "(Shift+G removes the guide)", 5000)
            return
        if "appearance" not in Q.event_options(self.row(), self.d.app_bins is not None):
            self.statusBar().showMessage(DISABLED_TIP, 4000)
            return
        self.snapshot()
        self.names_app = not self.names_app
        self.changed()

    # ---- guide (G): a chaotic stretch fixed per name from a few clicks in the top camera
    def guide_on(self) -> bool:
        return bool(self.plan.get("guide")) and self.edit is None

    def guide_tol(self) -> int:
        g = self.plan["guide"]
        return Q.guide_tolerance(g["a"], g["b"], self.d.fps)

    def guide_missing(self, f: int) -> list[int]:
        """Guided names without a key within the tolerance of frame ``f``."""
        g, tol = self.plan["guide"], self.guide_tol()
        return [lab for lab in g["labels"] if Q.guide_key_near(g, lab, f, tol) is None]

    def guide_suggested(self) -> list[int]:
        g = self.plan["guide"]
        return Q.guide_key_frames(g["a"], g["b"], self.d.fps)

    def guide_stop_play(self):
        self.guide_play = False
        if self.speed_saved is not None:
            self.speed, self.speed_saved = self.speed_saved, None

    def guide_play_from(self, f: int):
        """Play the stretch slowly from ``f``; it stops at every key frame still missing a click and at the
        first frame after the stretch."""
        g, d = self.plan["guide"], self.d
        if self.speed_saved is None:
            self.speed_saved = self.speed
        self.speed = float(np.clip((g["b"] - g["a"] + 1) / d.fps / GUIDE_PLAY_S, 0.25, 1.0))
        self.guide_play, self.playing, self.last_tick = True, True, time.time()
        self.pos = float(np.clip(f, *self.span))
        self.statusBar().showMessage(f"watch the fish (x{self.speed:g}); it stops at each key frame: then click "
                                     "each fish's body in the TOP camera", 6000)
        self.changed()

    def guide_stop_after(self, f: int) -> int | None:
        """Where guided playback stops next after frame ``f``: a key frame still missing a click, else the first
        frame after the stretch."""
        g = self.plan["guide"]
        todo = [x for x in self.guide_suggested() if x > f and self.guide_missing(x)]
        if todo:
            return todo[0]
        return g["b"] + 1 if g["b"] + 1 > f else None

    def guide_arrive(self, f: int):
        g = self.plan["guide"]
        self.playing = False
        if f > g["b"]:
            self.guide_stop_play()
            hints = self.guide_hints()
            self.statusBar().showMessage(
                "end of the stretch: are the NAMES on this frame right? Space plays the clip to check, Enter saves"
                + (" - " + "; ".join(hints) if hints else ""), 15000)
        else:
            self.guide_label = self.guide_missing(f)[0]
            self.statusBar().showMessage(f"key frame {f}: click {C.LABELS[self.guide_label]}'s body in the top camera "
                                         "(drag toward the head); Left / Right step to a clearer frame", 8000)
        self.changed()

    def start_guide(self):
        """G: guide the event's stretch (all its fish, by name) and play it; again: continue the guided playback."""
        if self.plan.get("guide"):
            self.guide_next()
            return
        r, d = self.row(), self.d
        a, b = max(int(r.start), self.span[0] + 1), min(int(r.end), self.span[1] - 1)
        t = d.t(a - 1)
        labels = sorted({int(d.names[t, k]) for k in Q.event_tracks(r) if d.names[t, k] >= 0})
        if not labels or a > b:
            self.statusBar().showMessage("no named fish at the start of this event: cannot guide it", 5000)
            return
        self.snapshot()
        # earlier drops of the guided fish inside the range would be overridden anyway: cleared, so what is
        # shown is the guide alone (Ctrl+Z brings them back)
        for k in sorted({Q.guide_track(d.names, d.first, f, lab) for f in range(a - 1, b + 2) for lab in labels}
                        - {None}):
            fp = self.plan["fish"].get(str(k))
            if fp is None:
                continue
            Q.keep_frames(fp, a, b)
            if not fp.get("drop"):
                self.plan["fish"].pop(str(k))
        self.plan["guide"] = {"a": a, "b": b, "labels": labels, "keys": {}}
        self.names_app, self.discard = False, False
        self.guide_label, self.guide_last = labels[0], None
        self.guide_play_from(a - 1 - int(GUIDE_LEAD_S * d.fps))

    def guide_next(self):
        """G with a guide: on a key frame missing clicks, say which; else continue the guided playback (from the
        start when outside the stretch)."""
        g, f = self.plan["guide"], int(self.pos)
        if g["a"] <= f <= g["b"] and self.guide_missing(f) and any(
                abs(x - f) <= self.guide_tol() for x in self.guide_suggested()):
            self.guide_arrive(f)
            return
        start = f if g["a"] - 1 - int(GUIDE_LEAD_S * self.d.fps) <= f <= g["b"] else g["a"] - 1 - int(
            GUIDE_LEAD_S * self.d.fps)
        self.guide_play_from(start)

    def clear_guide(self):
        if not self.plan.get("guide"):
            self.statusBar().showMessage("no guide on this event (G starts one)", 3000)
            return
        self.snapshot()
        self.plan.pop("guide")
        self.guide_stop_play()
        self.statusBar().showMessage("guide dropped (Ctrl+Z brings it back)", 4000)
        self.changed()

    def guide_bound(self, end: bool):
        """[ / ] with a guide: its first / last frame here (keys outside go)."""
        g, f = self.plan["guide"], int(self.pos)
        lo, hi = self.span[0] + 1, self.span[1] - 1
        if not lo <= f <= hi:
            self.statusBar().showMessage("the guide must keep one tracked frame on each side inside the clip", 4000)
            return
        if (end and f < g["a"]) or (not end and f > g["b"]):
            self.statusBar().showMessage("the guide's start must stay before its end", 4000)
            return
        self.snapshot()
        g["b" if end else "a"] = f
        for lab in list(g["keys"]):
            g["keys"][lab] = {x: k for x, k in g["keys"][lab].items() if g["a"] <= int(x) <= g["b"]}
        self.statusBar().showMessage(f"guide {g['a']}-{g['b']} (the tracked frames {g['a'] - 1} and {g['b'] + 1} "
                                     "are its ends: check the names there); G plays it", 6000)
        self.changed()

    def guide_place(self, x0: float, y0: float, x1: float, y1: float):
        """A key of the chosen name on this frame: body at (x0, y0) of the top camera, head toward (x1, y1). A
        key of that name close to this frame (within the tolerance) is replaced. When every name has its key
        here, guided playback goes on by itself."""
        g, f = self.plan["guide"], int(self.pos)
        if not g["a"] <= f <= g["b"]:
            self.statusBar().showMessage(f"keys go inside the guide ({g['a']}-{g['b']}); [ / ] move it", 4000)
            return
        lab = self.guide_label if self.guide_label in g["labels"] else g["labels"][0]
        top = self.to_source(0, x0, y0)
        head = self.to_source(0, x1, y1) if np.hypot(x1 - x0, y1 - y0) > 8 else None
        self.snapshot()
        mine = g["keys"].setdefault(str(lab), {})
        old = None
        while (near := Q.guide_key_near(g, lab, f, self.guide_tol())) is not None:
            old = mine.pop(str(near))
        mine[str(f)] = {"top": [float(top[0]), float(top[1])],
                        "head": None if head is None else [float(head[0]), float(head[1])],
                        "side": old.get("side") if old else None}       # a depth set in a side camera stays
        self.guide_last = (f, lab)
        missing = self.guide_missing(f)
        if missing:
            order = g["labels"][g["labels"].index(lab) + 1:] + g["labels"][:g["labels"].index(lab) + 1]
            self.guide_label = next(x for x in order if x in missing)
            self.statusBar().showMessage(f"{C.LABELS[lab]} placed; now {C.LABELS[self.guide_label]}", 4000)
            self.changed()
        elif self.guide_play:
            self.playing, self.last_tick = True, time.time()
            self.changed()
        else:
            self.statusBar().showMessage(f"{C.LABELS[lab]} placed on {f}; G plays on", 4000)
            self.changed()

    def guide_side(self, v: int, x: float, y: float):
        """A click in a side camera: the depth of a key on this frame (the one just placed, else the nearest)."""
        g, f, d = self.plan["guide"], int(self.pos), self.d
        keyed = [lab for lab in g["labels"] if str(f) in g["keys"].get(str(lab), {})]
        if not keyed:
            self.statusBar().showMessage("click the fish in the TOP camera first; a side click then sets its depth", 5000)
            return
        uv = self.to_source(v, x, y)
        if self.guide_last and self.guide_last[0] == f and self.guide_last[1] in keyed:
            lab = self.guide_last[1]
        else:
            def dist(lab):
                k = Q.guide_track(d.names, d.first, f, lab)
                if k is None:
                    return np.inf
                pt = project(d.cam[v], self.at(f, k)[0][d.pect])[0]
                return float(np.hypot(pt[0] - uv[0], pt[1] - uv[1])) if np.isfinite(pt).all() else np.inf
            lab = min(keyed, key=dist)
        self.snapshot()
        g["keys"][str(lab)][str(f)]["side"] = [int(v), float(uv[0]), float(uv[1])]
        self.statusBar().showMessage(f"depth of {C.LABELS[lab]} on {f} from {VIEWS[v]}", 4000)
        self.changed()

    def guide_remove(self, x: float, y: float):
        """Right-click in the top camera: remove the key nearest the click on this frame."""
        g, f = self.plan["guide"], int(self.pos)
        x0, y0, z, ox, oy, s = self.view_tf[0]
        best, best_d = None, PICK_PX
        for lab in g["labels"]:
            key = g["keys"].get(str(lab), {}).get(str(f))
            if key:
                sx, sy = (key["top"][0] * s - x0) * z + ox, (key["top"][1] * s - y0) * z + oy
                dist = float(np.hypot(sx - x, sy - y))
                if dist < best_d:
                    best, best_d = lab, dist
        if best is None:
            self.statusBar().showMessage("right-click on a key (a circle) to remove it", 3000)
            return
        self.snapshot()
        g["keys"][str(best)].pop(str(f))
        self.guide_label = best
        self.statusBar().showMessage(f"key of {C.LABELS[best]} on {f} removed; click it again", 4000)
        self.changed()

    def guide_drop_frame(self):
        """X with a guide: remove every key on this frame."""
        g, f = self.plan["guide"], int(self.pos)
        if not any(str(f) in g["keys"].get(str(lab), {}) for lab in g["labels"]):
            self.statusBar().showMessage("no key on this frame", 3000)
            return
        self.snapshot()
        for lab in g["labels"]:
            g["keys"].get(str(lab), {}).pop(str(f), None)
        self.guide_label = g["labels"][0]
        self.changed()

    def guide_pect(self, f: int, lab: int):
        """The pectoral of the name on frame ``f`` as shown (after the plan), else None."""
        k = Q.guide_track(self.d.names, self.d.first, f, lab)
        if k is None:
            return None
        x = self.at(f, k)[0][self.d.pect]
        return x if np.isfinite(x).all() else None

    def guide_hints(self) -> list[str]:
        """Warnings: the first / last keys fit the names at the start / end better exchanged."""
        g = self.plan["guide"]
        out = []
        for where, end_f, pick in (("start", g["a"] - 1, min), ("end", g["b"] + 1, max)):
            ends, near = {}, {}
            for lab in g["labels"]:
                keys = [int(x) for x in g["keys"].get(str(lab), {})]
                e, n = self.guide_pect(end_f, lab), self.guide_pect(pick(keys), lab) if keys else None
                if e is not None and n is not None:
                    ends[lab], near[lab] = e, n
            hint = Q.guide_swap_hint(near, ends)
            if hint:
                pairs = ", ".join(f"{C.LABELS[x]} near {C.LABELS[y]}" for x, y in hint)
                out.append(f"your {'first' if where == 'start' else 'last'} clicks fit the names at the {where} "
                           f"better exchanged ({pairs}): a wrong click (re-click it), or wrong names at the {where}")
        return out

    def guide_depth_text(self) -> str:
        g, d = self.plan["guide"], self.d
        count: dict = {}
        for lab in g["labels"]:
            ends = [(f, self.at(f, k)[0]) for f in (g["a"] - 1, g["b"] + 1)
                    if (k := Q.guide_track(d.names, d.first, f, lab)) is not None]
            for f, (_s, how) in Q.guide_key_depths(g, lab, ends, d.cam, d.det, d.first, d.pect).items():
                if g["a"] <= f <= g["b"]:
                    count[how] = count.get(how, 0) + 1
        return ", ".join(f"{n} {how}" for how, n in sorted(count.items())) or "no keys yet"

    def guide_hidden(self, f: int, k: int) -> bool:
        """While the guided playback runs, a name is not drawn after its last key (its course there is only a
        guess): you follow the fish yourself."""
        g = self.plan.get("guide")
        if not g or not self.guide_play or not g["a"] <= f <= g["b"]:
            return False
        lab = int(self.d.names[self.d.t(f), k])
        keys = [int(x) for x in g["keys"].get(str(lab), {})]
        return lab in g["labels"] and (not keys or f > max(keys))

    def guide_text(self) -> str:
        g = self.plan.get("guide")
        if not g:
            return ""
        counts = ", ".join(f"{C.LABELS[lab]} {len(g['keys'].get(str(lab), {}))}" for lab in g["labels"])
        sug = self.guide_suggested()
        done = sum(1 for x in sug if not self.guide_missing(x))
        hints = self.guide_hints() if done == len(sug) else []
        return (f"<span style='color:#0a6b8a'><b>GUIDE {g['a']}-{g['b']}</b> (names {', '.join(C.LABELS[x] for x in g['labels'])}"
                f" as on frames {g['a'] - 1} / {g['b'] + 1}): keys {counts}; key frames done {done}/{len(sug)}; "
                f"next click: <b>{C.LABELS[self.guide_label]}</b>; depth of keys: {self.guide_depth_text()}.</span>"
                + "".join(f"<br><span style='color:#c00'><b>CHECK</b>: {h}</span>" for h in hints) + "<br>")

    # ---- nodes placed by hand
    def clicks_of(self, rows: pd.DataFrame, frame: int, k: int) -> dict:
        """``{"clicks": {view: [point or None per node]}, "origin": {(view, node): "click" | "detection"}}``."""
        g = rows[(rows.frame == frame) & (rows.track == k)]
        names = list(self.d.pkg["node_names"])
        clicks, origin = {}, {}
        for v, h in g.groupby("view"):
            pts = [None] * len(names)
            for row in h.itertuples():
                j = names.index(row.node)
                pts[j] = (float(row.u), float(row.v))
                origin[(VIEWS.index(v), j)] = str(getattr(row, "origin", "click") or "click")
            clicks[VIEWS.index(v)] = pts
        return {"clicks": clicks, "origin": origin}

    def camera_under_mouse(self) -> int | None:
        pos = QtGui.QCursor.pos()
        for v, lab in enumerate(self.cams):
            if lab.isVisible() and lab.rect().contains(lab.mapFromGlobal(pos)):
                return v
        return None

    def start_edit(self, from_2d: bool = False):
        """E (mouse on a camera): this fish's points in that camera on this frame are cleared and placed again;
        the other cameras keep its 2D detections (drag a wrong one, right-click removes it). Shift+E clears
        nothing: every camera starts from the detections."""
        if len(self.tracks) != 1:
            self.statusBar().showMessage("choose one fish first (click it, or 7 / 8 / 9), then E", 5000)
            return
        v = None if from_2d else self.camera_under_mouse()
        if v is None and not from_2d:
            self.statusBar().showMessage("put the mouse on the camera whose points are wrong, then press E "
                                         "(Shift+E: start from the detections in every camera)", 6000)
            return
        d, f, k = self.d, int(self.pos), self.tracks[0]
        self.playing = False
        old = self.manual.get((f, k))
        if old:
            clicks = {u: list(pts) for u, pts in old["clicks"].items()}
            origin = dict(old.get("origin", {}))
        else:
            used = Q.fish_plan(copy.deepcopy(self.plan), k)["views"]
            clicks = {u: row for u, row in prefill_clicks(d.kp[d.t(f), k]).items() if u in used}
            origin = {(u, j): "detection" for u, row in clicks.items() for j, q in enumerate(row) if q is not None}
        if v is not None:
            clicks[v] = [None] * len(d.pkg["node_names"])
            origin = {key: o for key, o in origin.items() if key[0] != v}
        self.snapshot()
        self.edit = {"frame": f, "track": k, "view": v, "clicks": clicks, "origin": origin}
        self.statusBar().showMessage(
            (f"{VIEWS[v]} cleared for {self.fish_label(k)} on frame {f}: click MOUTH, PECTORAL, TAIL there; "
             if v is not None else "every camera starts from the detections: ")
            + "drag a wrong point in any camera, right-click removes it, Ctrl+Z takes the last one back; "
              "E or Enter ends, Esc drops", 10000)
        self.changed()

    def edit_nodes(self) -> tuple[np.ndarray, np.ndarray]:
        """Nodes ``(N, 3)`` of the points being placed (top anchor as in the plan; a node seen by the top camera
        alone takes the tracked depth) and the worst reprojection error per node."""
        d, e = self.d, self.edit
        n_nodes, n_views = len(d.pkg["node_names"]), len(VIEWS)
        arr = np.full((1, n_views, n_nodes, 2), np.nan)
        for u, pts in e["clicks"].items():
            for j, q in enumerate(pts[:n_nodes]):
                if q is not None:
                    arr[0, u, j] = q
        views = [u for u in range(n_views) if np.isfinite(arr[0, u]).all(axis=1).any()]
        tracked = d.nodes[d.t(e["frame"]), e["track"]][None]
        nodes = Q.from_2d_nodes(arr, d.cam, views, bool(self.plan.get("top_anchor", True)), fallback=tracked)[0]
        err = np.full(n_nodes, np.nan)
        for j in range(n_nodes):
            if np.isfinite(nodes[j]).all():
                errs = [float(np.linalg.norm(project(d.cam[u], nodes[j])[0] - arr[0, u, j]))
                        for u in views if np.isfinite(arr[0, u, j]).all()]
                err[j] = max(errs) if errs else np.nan
        return nodes, err

    def finish_edit(self):
        e = self.edit
        nodes, err = self.edit_nodes()
        if not np.isfinite(nodes).all(axis=1).any():
            self.statusBar().showMessage("nothing placed: each node needs a point in two cameras, or in the top "
                                         "camera (Esc drops)", 5000)
            return
        self.manual[(e["frame"], e["track"])] = {"nodes": nodes, "clicks": e["clicks"], "origin": e["origin"],
                                                 "err": err}
        self.edit = None
        inside = self.run_at(e["track"], e["frame"]) is not None
        self.statusBar().showMessage(
            f"frame {e['frame']}: {int(np.isfinite(nodes).all(axis=1).sum())} nodes (worst reprojection "
            f"{np.nanmax(err):.1f} px); " + ("the filling of the dropped frames passes through it"
                                             if inside else "this frame is replaced") + "; Enter saves", 9000)
        self.changed()

    def drop_manual(self):
        """X: remove the hand-placed nodes on this frame (a chosen fish's first, else any fish's). Not on one:
        go to the nearest hand-placed frame of this event, so a second X removes it."""
        f = int(self.pos)
        here = [k for (ff, k) in self.manual if ff == f]
        if not here:
            if not self.manual:
                self.statusBar().showMessage("no hand-placed nodes in this event", 4000)
                return
            target = min(self.manual, key=lambda key: abs(key[0] - f))
            self.playing = False
            self.seek(target[0])
            self.statusBar().showMessage(f"hand-placed nodes of {self.d.pkg['fish_ids'][target[1]]} on frame "
                                         f"{target[0]}: press X again to remove them", 6000)
            return
        k = next((k for k in here if k in self.tracks), here[0])
        self.snapshot()
        self.manual.pop((f, k))
        self.statusBar().showMessage(f"hand-placed nodes of {self.d.pkg['fish_ids'][k]} on frame {f} removed "
                                     "(Ctrl+Z brings them back); Enter saves", 6000)
        self.changed()

    def view_click(self, v: int, x: float, y: float, right: bool):
        if v not in self.view_tf:
            return
        if self.guide_on():                                     # top: keys (left: on release, view_drag)
            if v == 0 and right:
                self.guide_remove(x, y)
            elif v != 0 and not right:
                self.guide_side(v, x, y)
            return
        if not self.edit:
            if not right:
                self.pick_fish(v, x, y)
            return
        if self.press_on_point:                                 # the press was on a point: a drag, not a new one
            self.press_on_point = False
            return
        n_nodes = len(self.d.pkg["node_names"])
        pts = self.edit["clicks"].setdefault(v, [])
        pts += [None] * (n_nodes - len(pts))
        j = nearest_point(self.screen_points(v), x, y, PICK_PX / 2)
        if right:                                               # right-click on a point: it no longer counts
            if j is None:
                self.statusBar().showMessage("right-click on a point to remove it", 3000)
                return
            pts[j] = None
            self.edit["origin"].pop((v, j), None)
        else:
            free = [i for i, q in enumerate(pts) if q is None]
            if not free:
                self.statusBar().showMessage("every node is placed in this camera: drag a point to move it, "
                                             "right-click removes it", 4000)
                return
            pts[free[0]] = self.to_source(v, x, y)
            self.edit["origin"][(v, free[0])] = "click"
        self.changed()

    def to_source(self, v: int, x: float, y: float) -> tuple[float, float]:
        """Screen position in camera ``v`` -> source-video pixels."""
        x0, y0, z, ox, oy, s = self.view_tf[v]
        return (x0 + (x - ox) / z) / s, (y0 + (y - oy) / z) / s

    def screen_points(self, v: int) -> list:
        """The points being placed in camera ``v``, in screen pixels (None where missing)."""
        x0, y0, z, ox, oy, s = self.view_tf[v]
        return [None if q is None else ((q[0] * s - x0) * z + ox, (q[1] * s - y0) * z + oy)
                for q in self.edit["clicks"].get(v, [])]

    def view_drag(self, v: int, x: float, y: float, phase: int):
        """Left drag on a point while placing nodes: move it; the 3D follows at once. Guide: a left press and
        release in the top camera places a key (body at the press, head toward the release)."""
        if self.guide_on() and v == 0 and v in self.view_tf:
            if phase == 0:
                self.guide_press = self.guide_cur = (x, y)
            elif phase == 1 and self.guide_press is not None:
                self.guide_cur = (x, y)
                self.render()
            elif phase == 2 and self.guide_press is not None:
                (x0, y0), self.guide_press, self.guide_cur = self.guide_press, None, None
                self.guide_place(x0, y0, x, y)
            return
        if not self.edit or v not in self.view_tf:
            return
        if phase == 0:
            j = nearest_point(self.screen_points(v), x, y, PICK_PX / 2)
            self.drag = (v, j) if j is not None else None
            self.press_on_point = j is not None
            return
        if self.drag is None or self.drag[0] != v:
            return
        self.edit["clicks"][v][self.drag[1]] = self.to_source(v, x, y)
        self.edit["origin"][(v, self.drag[1])] = "click"
        if phase == 2:
            self.drag = None
            self.changed()
        else:
            self.render()

    def pick_fish(self, v: int, x: float, y: float):
        """A click on a fish chooses it alone (Ctrl+click adds or removes it), as 7 / 8 / 9 do."""
        k = nearest_fish(self.pick_pts.get(v, {}), x, y, PICK_PX)
        if k is None:
            self.statusBar().showMessage("no fish under the click (click on a skeleton)", 3000)
            return
        if QtWidgets.QApplication.keyboardModifiers() & QtCore.Qt.ControlModifier:
            self.toggle_track(k)
        else:
            self.tracks = [k]
            self.crops = {}
            self.changed()
        t = self.d.t(int(self.pos))
        chosen = ", ".join(f"{self.d.pkg['fish_ids'][j]} ({self.d.name(t, j)})" for j in self.tracks)
        self.statusBar().showMessage(f"chosen: {chosen}", 4000)

    def view_wheel(self, v: int, x: float, y: float, notches: float):
        """Wheel on a camera: zoom about the pointer (with F on: tighter / looser around the chosen fish)."""
        if v not in self.view_tf or v not in self.view_box:
            return
        factor = WHEEL_STEP ** notches
        if self.follow_active():
            self.follow_zoom = float(np.clip(self.follow_zoom * factor, 0.3, 6.0))
        else:
            x0, y0, z, ox, oy, _s = self.view_tf[v]
            W, H = self.view_shape[v]
            self.manual_box[v] = zoom_box(self.view_box[v], x0 + (x - ox) / z, y0 + (y - oy) / z, factor, W, H)
        self.render()

    def view_pan(self, v: int, dx: float, dy: float):
        """Right / middle drag on a camera: move the zoomed picture."""
        if v not in self.view_tf or v not in self.view_box:
            return
        if self.follow_active():
            self.statusBar().showMessage("F follows the chosen fish; press F to pan freely", 3000)
            return
        z = self.view_tf[v][2]
        x0, y0, w, h = self.view_box[v]
        self.manual_box[v] = clamp_box((x0 - dx / z, y0 - dy / z, w, h), *self.view_shape[v])
        self.render()

    def follow_active(self) -> bool:
        return self.follow and bool(self.shown_tracks())

    def shown_tracks(self) -> list[int]:
        """The fish drawn: the chosen ones with H on, else all three. While placing nodes the placed fish is
        drawn only as its clicks (its skeleton on that frame is cleared); the others stay as they are."""
        shown = list(self.tracks) if self.only_chosen else [0, 1, 2]
        if self.edit and self.edit["track"] not in shown:
            shown = sorted({*shown, self.edit["track"]})
        return shown

    def toggle_view(self, what: str):
        """O lines, H only the chosen fish, F follow, + / - line width: display only, nothing is saved."""
        if what == "overlay":
            self.overlay = not self.overlay
            msg = "lines on" if self.overlay else "lines off: video only (O brings them back)"
        elif what == "only":
            self.only_chosen = not self.only_chosen
            msg = "only the chosen fish drawn (7 8 9 or click to choose)" if self.only_chosen else "all fish drawn"
        elif what == "follow":
            self.follow, self.manual_box, self.follow_zoom = not self.follow, {}, 1.0
            msg = "cameras follow the chosen fish (wheel: tighter / looser)" if self.follow else "follow off"
        else:
            i = int(np.argmin([abs(s - self.line_scale) for s in LINE_SCALES]))
            i = int(np.clip(i + (1 if what == "thicker" else -1), 0, len(LINE_SCALES) - 1))
            self.line_scale = LINE_SCALES[i]
            msg = f"line width x{self.line_scale:g}"
        for key, value in (("only_chosen", self.only_chosen), ("follow", self.follow),
                           ("line_scale", self.line_scale)):
            self.settings.setValue(key, value)
        self.statusBar().showMessage(msg, 3000)
        self.render()

    def fit_layout(self):
        """The top camera twice as wide while a guide is on (its clicks need room)."""
        big = 2 if self.plan.get("guide") else 1
        if self.cam_grid.stretch(0) != big:
            self.cam_grid.setStretch(0, big)
            self.crops = {}

    def changed(self):
        self.fit_layout()
        self.update_preview()
        self.style_buttons()
        self.update_info()
        self.render()

    def press(self, what: str):
        """Buttons / keys 1-5."""
        {"appearance": self.toggle_names, "bridge": lambda: self.set_method("interp"), "keep": self.reset_fish,
         "discard": self.toggle_discard, "from2d": lambda: self.set_method("sleap")}[what]()

    def toggle_from2d_view(self, v: int):
        """Ctrl+1/2/3: the chosen fish uses the top / side1 / side2 camera (rebuilding from 2D, E's starting
        points, the partner fix), or leaves it out."""
        self.snapshot()
        for k in self.tracks:
            fp = Q.fish_plan(self.plan, k)
            views = sorted(set(fp["views"]) ^ {v})
            if views:
                fp["views"] = views
        self.statusBar().showMessage("; ".join(f"{self.fish_label(k)} uses "
                                               + ", ".join(VIEWS[u] for u in Q.fish_plan(self.plan, k)["views"])
                                               for k in self.tracks), 5000)
        self.changed()

    def toggle_top_anchor(self):
        self.snapshot()
        self.plan["top_anchor"] = not self.plan.get("top_anchor", True)
        self.statusBar().showMessage("top anchor on: nodes on the top camera's ray (top bend kept, sides give depth)"
                                     if self.plan["top_anchor"] else "top anchor off: every camera counts the same",
                                     5000)
        self.changed()

    def toggle_partner(self):
        """P: fix other fish whose detections sat on a corrected fish's nodes."""
        self.snapshot()
        self.plan["partner"] = not self.plan.get("partner", True)
        self.statusBar().showMessage("partner fix on: a detection on a corrected fish's node is taken from the other "
                                     "fish" if self.plan["partner"] else "partner fix off", 5000)
        self.changed()

    def toggle_anchor(self):
        """A: as D (an older key)."""
        self.toggle_drop_frame()

    def style_buttons(self):
        f = int(self.pos)
        runs = [self.run_at(k, f) for k in self.tracks]
        methods = {r[2] for r in runs if r}
        on = {"appearance": self.names_app, "bridge": "interp" in methods, "from2d": bool(methods & set(REBUILT)),
              "discard": self.discard,
              "keep": not self.discard and not self.plan.get("guide") and not any(self.plan["fish"].get(str(k), {}).get("drop")
                                                   or any(kk == k for _f, kk in self.manual) for k in self.tracks)}
        for dec, btn in self.buttons.items():
            btn.setStyleSheet(("font-weight:bold; background:#f3c6ef;" if dec == "appearance" else
                               "font-weight:bold; background:#cfe8ff;") if on[dec] else "")

    def shown_name(self, r, frame: int, k: int, inside: bool) -> tuple[str, str]:
        """(name drawn for track ``k`` at ``frame``, its ID-pass name): the appearance name where the
        reviewer switched to appearance names inside the event range, else the ID-pass name."""
        d = self.d
        ledger = d.name(d.t(frame), k)
        app = ledger
        if r.kind == "appearance" and inside:
            app = self.appearance_name(r, k)
        elif self.app_names is not None:
            app = C.LABELS[int(self.app_names[int(np.clip(frame - self.span[0], 0, len(self.app_names) - 1)), k])]
        return (app if self.names_app and inside else ledger), app

    def update_info(self):
        r, d = self.row(), self.d
        prev = self.decisions.get(r.event_id)
        mid = d.t((int(r.start) + int(r.end)) // 2)
        fish = " &nbsp; ".join(f"<b>{7 + k}</b> {'&#9745;' if k in self.tracks else '&#9744;'} {self.fish_label(k)}"
                               for k in range(3))
        lines = []
        for k in range(3):
            fp = self.plan["fish"].get(str(k), {})
            parts = []
            for a, b, m_ in Q.normalize_drop(fp.get("drop", [])):
                cams = "" if m_ not in REBUILT else " [" + ", ".join(VIEWS[u].split("_")[0] for u in fp.get("views", [0, 1, 2])) + "]"
                parts.append(f"{a}-{b} {METHOD_TEXT[m_]}{cams}" if b > a else f"{a} {METHOD_TEXT[m_]}{cams}")
            hand = sorted(f for f, kk in self.manual if kk == k)
            if hand:
                parts.append("hand " + ", ".join(map(str, hand)))
            auto = int((self.result_src[:, k] == 4).sum())
            if auto:
                parts.append(f"{auto} frames fixed as partner")
            if parts:
                col = LABEL_COLORS.get(d.name(mid, k), GREY)
                lines.append(f"<span style='color:rgb({col[2]},{col[1]},{col[0]})'><b>{self.fish_label(k)}</b></span>"
                             f" dropped " + "; ".join(parts))
        if self.pending is not None:
            lines.append(f"<b>[ at {self.pending}</b> - press ] at the last wrong frame")
        if self.plan.get("guide"):
            g = self.plan["guide"]
            lines.append(f"guided {g['a']}-{g['b']}: " + ", ".join(C.LABELS[x] for x in g["labels"]))
        state = "<br>".join(lines) if lines else "nothing changed: your 3D as tracked"
        self.info.setText(
            f"<b>{r.event_id}</b> {r.kind} - frames {r.start}-{r.end} ({r.start / d.fps:.2f}-{r.end / d.fps:.2f} s) - "
            f"{str(r.detail)[:220]}<br>"
            f"fish (click one): {fish}<br>"
            f"<b>STEPS</b>: choose a fish &rarr; <b>[</b> first wrong frame, <b>]</b> last wrong frame (or <b>D</b> one "
            f"frame) &rarr; <b>E</b> on a few of them (mouse on the wrong camera) &rarr; they are rebuilt from SLEAP 2D "
            f"(<b>5</b>, default) or <b>2</b> interpolated &rarr; <b>Enter</b>. &nbsp; Ctrl+Z undo, 3 restore the fish, "
            f"orange in its lane: 3D off the top 2D<br><b>TOO TANGLED</b>: <b>G</b> - it plays slowly and stops at a "
            f"few frames: click F, M1, M2's bodies in the top camera (drag toward the head) - IDs right, 3D roughly<br>"
            f"<b>now</b> (saved with Enter): {state}<br>"
            + self.guide_text()
            + f"names <b>{'APPEARANCE' if self.names_app else 'ID-pass'}</b>"
            f"{' &nbsp; <b>DISCARD</b> ' + ', '.join(map(self.fish_label, self.tracks)) if self.discard else ''}"
            f" &nbsp; top anchor {'on' if self.plan.get('top_anchor', True) else 'off'} (Shift+5) &nbsp; partner fix "
            f"{'on' if self.plan.get('partner', True) else 'off'} (P)<br>"
            + self.edit_text()
            + f"<span style='color:#555'>{self.hint(r)}</span>"
            + (f"<br><span style='color:#1a7f37'>saved: <b>{prev['decision']}</b> by {prev['reviewer']}"
               + (f" - {prev['inherited']}" if prev.get("inherited") else "") + "</span>"
               if prev else "<br><span style='color:#b35900'>not saved yet"
               + (f" - prefilled {self.inherited}" if self.inherited else "") + "</span>"))
        n_done = int(self.d.events.event_id.isin(list(self.decisions)).sum())
        self.header.setText(f"<b>{self.d.package.parent.name}</b> &nbsp; item {self.i + 1} / {len(self.items)} in the list")
        self.progress.setText(f"decided {n_done} / {len(self.d.events)}"
                              + ("  - all done: run export_events" if n_done == len(self.d.events) else ""))

    @staticmethod
    def hint(r) -> str:
        for kind in ("appearance", "discarded"):
            if Q.has_kind(r, kind):
                return HINTS[kind]
        return GEOMETRY_HINT

    def edit_text(self) -> str:
        d = self.d
        if not self.edit:
            return ""
        e, names = self.edit, list(d.pkg["node_names"])
        per_view = []
        for v in range(len(VIEWS)):
            pts = e["clicks"].get(v, [])
            have = [j for j in range(len(names)) if j < len(pts) and pts[j] is not None]
            missing = [names[j] for j in range(len(names)) if j not in have]
            per_view.append(f"{VIEWS[v]}{' (cleared)' if v == e['view'] else ''}: {len(have)}/{len(names)}"
                            + (f" (missing {', '.join(missing)})" if missing else ""))
        _nodes, err = self.edit_nodes()
        done = [f"{names[j]} {err[j]:.1f}px" for j in range(len(names)) if np.isfinite(err[j])]
        return (f"<span style='color:#c00'><b>PLACING POINTS</b> of {self.fish_label(e['track'])} on frame "
                f"{e['frame']}" + (f", {VIEWS[e['view']]} cleared: click mouth, pectoral, tail there"
                                   if e["view"] is not None else "")
                + "; drag a wrong point in any camera, right-click removes it, Ctrl+Z takes the last one back."
                f"</span><br>{' | '.join(per_view)}<br>3D (worst reprojection): {', '.join(done) or 'none yet'} "
                f"(E or Enter: done, Esc: drop)<br>")

    def next_undecided(self):
        for k in list(range(self.i + 1, len(self.items))) + list(range(0, self.i + 1)):
            if self.items.event_id.iloc[k] not in self.decisions:
                self.load(k)
                return
        self.statusBar().showMessage("every item in the list is decided", 5000)

    def decide(self, *_):
        """Save what is shown (names, discard or the per-fish plan with its hand-placed frames) and go on."""
        if self.edit:
            self.finish_edit()
            return
        r = self.row()
        pos = "discard" if self.discard else ("edit" if self.has_plan() else "keep")
        decision = Q.compose_decision(self.names_app, pos)
        options = Q.event_options(r, self.d.app_bins is not None)
        if (self.names_app and "appearance" not in options) or (not self.names_app and pos not in options):
            self.statusBar().showMessage(f"'{decision}' is not an option for a {r.kind} event", 4000)
            return
        start, end = int(r.start), int(r.end)             # names apply here; a plan carries its own frames
        entry = {"decision": decision, "start": start, "end": end, "reviewer": self.reviewer,
                 "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds_on_item": round(time.time() - self.t_item),
                 "note": "",
                 "tracks": ("" if sorted(self.tracks) == Q.event_tracks(r) else ";".join(map(str, sorted(self.tracks))))
                 if pos == "discard" else "",
                 "anchors": "", "views": "", "top_anchor": "",
                 "plan": Q.format_plan(self.plan) if pos == "edit" else ""}
        self.decisions[r.event_id] = entry
        self.write_decisions()
        self.write_manual(r.event_id)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"event_id": r.event_id, **entry}) + "\n")
        self.statusBar().showMessage(f"{r.event_id}: {decision}", 3000)
        other = [s for s in self.siblings().event_id if s not in self.decisions]
        if other:                                              # the other half of a split comes next
            self.goto(other[0])
        else:
            self.next_undecided()

    def siblings(self) -> pd.DataFrame:
        """The events that come from the same original event (the halves of a split), in order."""
        root = self.row().event_id.split(".")[0]
        ev = self.d.events
        return ev[(ev.event_id == root) | ev.event_id.str.startswith(root + ".")]

    def goto(self, event_id: str, frame: int | None = None):
        hit = np.flatnonzero(self.items.event_id.to_numpy() == event_id)
        if not len(hit):
            self.reload_events(event_id)
        else:
            self.load(int(hit[0]))
        if frame is not None:
            self.seek(frame)

    def write_manual(self, event_id: str):
        names, now = list(self.d.pkg["node_names"]), time.strftime("%Y-%m-%d %H:%M:%S")
        rows = []
        for (f, k), m in self.manual.items():
            for v, pts in m["clicks"].items():
                for j, q in enumerate(pts):
                    if q is None or not np.isfinite(m["nodes"][j]).all():
                        continue
                    err = float(np.linalg.norm(project(self.d.cam[v], m["nodes"][j])[0] - np.asarray(q)))
                    rows.append({"event_id": event_id, "frame": f, "track": k, "node": names[j], "view": VIEWS[v],
                                 "u": q[0], "v": q[1], "x": m["nodes"][j][0], "y": m["nodes"][j][1],
                                 "z": m["nodes"][j][2], "reproj_px": round(err, 2), "reviewer": self.reviewer,
                                 "saved_at": now, "origin": m.get("origin", {}).get((v, j), "click")})
        row = self.items[self.items.event_id == event_id]
        ids = {event_id, *(str(row.iloc[0].members).split(";") if len(row) and "members" in row else [])}
        rest = self.manual_saved[~self.manual_saved.event_id.isin(ids)]   # a merged event takes its members' points
        self.manual_saved = pd.concat([rest, pd.DataFrame(rows, columns=Q.MANUAL_COLUMNS)], ignore_index=True)
        if len(self.manual_saved) or self.manual_path.is_file():
            tmp = self.manual_path.with_suffix(".tmp")
            self.manual_saved[Q.MANUAL_COLUMNS].to_csv(tmp, index=False)
            os.replace(tmp, self.manual_path)

    def write_decisions(self):
        rows = [{"event_id": k, **{c: v.get(c, "") for c in DECISION_COLUMNS[1:]}}
                for k, v in self.decisions.items() if not v.get("inherited")]
        tmp = self.decisions_path.with_suffix(".tmp")
        pd.DataFrame(rows, columns=DECISION_COLUMNS).to_csv(tmp, index=False)
        os.replace(tmp, self.decisions_path)

    def reload_events(self, select: str):
        self.d.events = Q.load_events(self.d.folder)
        self.items = self.d.events
        for box in self.filters.values():
            box.blockSignals(True)
            box.setCurrentIndex(0)
            box.blockSignals(False)
        hit = np.flatnonzero(self.items.event_id.to_numpy() == select)
        self.load(int(hit[0]) if len(hit) else 0)

    def split_here(self):
        r, f = self.row(), int(self.pos)
        if not int(r.start) < f <= int(r.end):
            self.statusBar().showMessage("move inside the event (after its first frame) to split it there", 4000)
            return
        path = self.d.folder / Q.SPLITS_FILE
        splits = Q.read_splits(self.d.folder)
        row = {"event_id": r.event_id, "frame": f, "reviewer": self.reviewer,
               "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        pd.concat([splits, pd.DataFrame([row])], ignore_index=True)[Q.SPLIT_COLUMNS].to_csv(path, index=False)
        dropped = self.decisions.pop(r.event_id, None)
        self.write_decisions()
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"split": r.event_id, **row, "dropped_decision": dropped}, default=str) + "\n")
        self.statusBar().showMessage(f"{r.event_id} split at {f}: {r.event_id}.1 (before) and {r.event_id}.2 "
                                     "(from here); click a half in the event row or PgUp / PgDn to switch", 6000)
        self.reload_events(f"{r.event_id}.1")
        self.seek(f - 1)

    def join_split(self):
        r = self.row()
        if "." not in r.event_id:
            self.statusBar().showMessage("this event is not a split half", 4000)
            return
        parent = r.event_id.rsplit(".", 1)[0]
        splits = Q.read_splits(self.d.folder)
        gone = splits.event_id.map(lambda x: x == parent or x.startswith(parent + "."))
        splits[~gone].to_csv(self.d.folder / Q.SPLITS_FILE, index=False)
        dropped = {k: self.decisions.pop(k) for k in list(self.decisions) if k.startswith(parent + ".")}
        self.write_decisions()
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"join": parent, "reviewer": self.reviewer,
                                 "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                                 "dropped_decisions": dropped}, default=str) + "\n")
        self.statusBar().showMessage(f"{parent} joined again; decide it as a whole", 4000)
        self.reload_events(parent)

    def toggle_track(self, k: int):
        sel = set(self.tracks) ^ {k}
        if not sel:
            return
        self.tracks = sorted(sel)
        self.crops = {}
        self.changed()

    # ---- playback
    def tick(self):
        now = time.time()
        dt, self.last_tick = now - self.last_tick, now
        if not self.playing or self.edit:
            return
        new = self.pos + self.speed * self.d.fps * min(dt, 0.2)
        if self.guide_play and self.plan.get("guide"):
            stop = self.guide_stop_after(int(self.pos))
            if stop is not None and new >= stop:
                self.pos = float(stop)
                self.guide_arrive(stop)
                return
        self.pos = new
        if self.pos > self.span[1]:
            self.pos = float(self.span[0])
        self.render()

    def seek(self, f: int):
        if self.edit:
            self.statusBar().showMessage("placing nodes on this frame: E ends, Esc drops", 3000)
            return
        self.pos = float(np.clip(f, *self.span))
        self.render()

    def step(self, n: int):
        self.playing = False
        self.seek(int(self.pos) + n)

    def toggle_solo(self, v: int):
        self.solo = None if self.solo == v else v
        for u, lab in enumerate(self.cams):
            lab.setVisible(self.solo is None or u == self.solo)
        self.render()

    # ---- drawing
    def crop(self, v: int, shape, aspect: float):
        key = (v, round(aspect, 2))
        if key in self.crops:
            return self.crops[key]
        d = self.d
        a, b = d.t(self.span[0]), d.t(self.span[1])
        shown = sorted(set(self.tracks) | set(Q.event_tracks(self.row())))
        g = self.plan.get("guide")
        if g:                                                   # the guide: where its fish are, around it
            a, b = d.t(g["a"] - 1 - int(GUIDE_LEAD_S * d.fps)), d.t(g["b"] + 1)
            shown = [0, 1, 2]
        pts = (d.proj[a:b + 1][:, shown, v] * d.scale[v]).reshape(-1, 2)
        H, W = shape
        box = fit_box(pts, aspect, W, H, CROP_PAD, CROP_MIN)
        self.crops[key] = box
        return box

    def follow_box(self, v: int, t: int, shape, aspect: float):
        """F: a box around the shown fish at frame index ``t`` only (detections, 3D cross, plan result)."""
        d, s = self.d, self.d.scale[v]
        pts = []
        for k in self.shown_tracks():
            pts += [d.kp[t, k, v] * s, d.proj[t, k, v][None] * s]
            nodes, src = self.at(d.first + t, k)
            if src:
                pts.append(project(d.cam[v], nodes) * s)
        H, W = shape
        x0, y0, w, h = fit_box(np.concatenate(pts), aspect, W, H, FOLLOW_PAD, FOLLOW_MIN)
        return zoom_box((x0, y0, w, h), x0 + w / 2, y0 + h / 2, self.follow_zoom, W, H)

    def camera_box(self, v: int, t: int, shape, aspect: float):
        """What camera ``v`` shows: the wheel zoom, else F's box, else Z's box of the clip, else everything."""
        H, W = shape
        if v in self.manual_box:
            x0, y0, w, h = self.manual_box[v]
            if abs(w / h - aspect) > 0.02:                        # the panel was resized: keep width and centre
                self.manual_box[v] = clamp_box((x0, y0 + h / 2 - w / aspect / 2, w, w / aspect), W, H)
            return self.manual_box[v]
        if self.follow_active():
            return self.follow_box(v, t, shape, aspect)
        if self.zoom_on:
            return self.crop(v, shape, aspect)
        return 0.0, 0.0, float(W), float(H)

    def render(self):
        if not hasattr(self, "range"):
            return
        d, k_frame = self.d, int(self.pos)
        t = d.t(k_frame)
        inside = self.range[0] <= k_frame <= self.range[1]
        r = self.row()
        for v, lab in enumerate(self.cams):
            if not lab.isVisible():
                continue
            img = d.videos[v].get(k_frame)
            if img is None:
                continue
            lw_, lh_ = max(50, lab.width()), max(50, lab.height())
            box = self.camera_box(v, t, img.shape[:2], lw_ / lh_)
            self.view_box[v], self.view_shape[v] = box, (img.shape[1], img.shape[0])
            x0, y0 = int(box[0]), int(box[1])
            cw, ch = max(1, int(round(box[2]))), max(1, int(round(box[3])))
            z = min(lw_ / cw, lh_ / ch)
            out = cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (max(1, int(cw * z)), max(1, int(ch * z))),
                             interpolation=cv2.INTER_CUBIC if z > 1.5 else cv2.INTER_LINEAR)
            ox, oy = (lab.width() - out.shape[1]) / 2, (lab.height() - out.shape[0]) / 2
            self.view_tf[v] = (x0, y0, z, ox, oy, d.scale[v])
            m = float(np.clip(min(out.shape[:2]) / 450.0, 0.7, 2.5))
            th = max(1, int(round(2 * m * self.line_scale)))
            s = d.scale[v]
            self.pick_pts[v] = {}
            for k in range(3):                                   # click targets: every fish, drawn or not
                nodes_k, src_k = self.at(k_frame, k)
                pk = [skeleton_samples(d.kp[t, k, v], d.edges), d.proj[t, k, v][None]]
                if src_k:
                    pk.append(skeleton_samples(project(d.cam[v], nodes_k), d.edges))
                pts = np.concatenate(pk)
                self.pick_pts[v][k] = ((pts[np.isfinite(pts).all(axis=1)] * s - [x0, y0]) * z + [ox, oy])
            i_clip = k_frame - self.span[0]
            for k in (self.shown_tracks() if self.overlay else []):
                if self.guide_hidden(k_frame, k):
                    continue
                name, alt_name = self.shown_name(r, k_frame, k, inside)
                col = LABEL_COLORS.get(name, GREY)
                if self.edit and self.edit["frame"] == k_frame and self.edit["track"] == k:
                    # placing this fish's points: only the points (drawn below) and, thin, the 3D they give
                    hand = self.hand_nodes(k_frame, k)
                    if hand is not None:
                        uv = project(d.cam[v], np.nan_to_num(hand))
                        qq = ((uv * s - [x0, y0]) * z).astype(int)
                        okh = np.isfinite(hand).all(axis=1)
                        for a_, b_ in d.edges:
                            if okh[a_] and okh[b_]:
                                cv2.line(out, tuple(qq[a_]), tuple(qq[b_]), col, max(1, th - 1), cv2.LINE_AA)
                    continue
                kp = d.kp[t, k, v]
                ok = np.isfinite(kp).all(axis=1)
                q = np.nan_to_num((kp * s - [x0, y0]) * z).astype(int)
                nodes_k, src_k = self.at(k_frame, k)
                # the 2D detection: drawn as the fish where nothing changed it; under a correction only with T
                if not src_k or self.show_tracked:
                    for a_, b_ in d.edges:
                        if ok[a_] and ok[b_]:
                            cv2.line(out, tuple(q[a_]), tuple(q[b_]), col if not src_k else GREY,
                                     th if not src_k else 1, cv2.LINE_AA)
                anchor = None                                    # where the label and ring go
                if src_k:                                        # the corrected skeleton, as it will be exported
                    uv = project(d.cam[v], nodes_k)
                    okn = np.isfinite(uv).all(axis=1)
                    qq = np.nan_to_num((uv * s - [x0, y0]) * z).astype(int)
                    hand_frame = src_k == 3
                    for a_, b_ in d.edges:
                        if okn[a_] and okn[b_]:
                            if hand_frame:
                                cv2.line(out, tuple(qq[a_]), tuple(qq[b_]), (255, 255, 255), th + 3, cv2.LINE_AA)
                            cv2.line(out, tuple(qq[a_]), tuple(qq[b_]), col, th + 1, cv2.LINE_AA)
                    if okn[d.head]:
                        cv2.circle(out, tuple(qq[d.head]), max(2, th + 1), col, -1, cv2.LINE_AA)
                    anchor = tuple(qq[d.pect]) if okn[d.pect] else None
                if 0 <= i_clip < len(self.claimed):              # detections given to another fish: red x
                    for jn in np.flatnonzero(self.claimed[i_clip, k, v] & ok):
                        cv2.drawMarker(out, tuple(q[jn]), (60, 60, 255), cv2.MARKER_TILTED_CROSS, int(12 * m), th)
                pr = d.proj[t, k, v]
                if anchor is None and np.isfinite(pr).all():
                    anchor = tuple(((pr * s - [x0, y0]) * z).astype(int))
                    if not ok.any():
                        cv2.drawMarker(out, anchor, col, cv2.MARKER_CROSS, int(14 * m), th)
                if anchor is None:
                    continue
                if self.discard and k in self.tracks and inside:
                    cv2.drawMarker(out, anchor, (60, 60, 230), cv2.MARKER_TILTED_CROSS, int(30 * m), th + 1)
                if k in self.tracks and (r.group == "geometry" or len(self.tracks) < 3):
                    cv2.circle(out, anchor, int(26 * m), (0, 230, 255), max(1, th - 1), cv2.LINE_AA)
                ledger_name = d.name(t, k)
                alt = alt_name
                name = ledger_name if alt == ledger_name else name
                text = ledger_name if alt == ledger_name else f"{ledger_name}>{alt}"   # ID-pass > appearance
                org = (int(anchor[0] + 10 * m), int(anchor[1] - 10 * m))
                cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8 * m, (0, 0, 0), th + 2, cv2.LINE_AA)
                cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8 * m,
                            col if alt == name else APPEAR_BGR, th, cv2.LINE_AA)
            if self.edit and k_frame == self.edit["frame"]:        # the points of this camera
                names = list(d.pkg["node_names"])
                pts = self.edit["clicks"].get(v, [])
                cs = [None if q is None else (int((q[0] * s - x0) * z), int((q[1] * s - y0) * z)) for q in pts]
                for a_, b_ in d.edges:                           # the placed skeleton of this camera, thin
                    if a_ < len(cs) and b_ < len(cs) and cs[a_] is not None and cs[b_] is not None:
                        cv2.line(out, cs[a_], cs[b_], (255, 255, 255), 1, cv2.LINE_AA)
                dragging = self.drag[1] if self.drag and self.drag[0] == v else None
                for j, c in enumerate(cs):
                    if c is None:
                        continue
                    placed = self.edit["origin"].get((v, j)) == "click"
                    color = (0, 230, 255) if j == dragging else (255, 255, 255) if placed else (190, 190, 190)
                    cv2.circle(out, c, max(5, th + 4), color, -1 if placed else 2, cv2.LINE_AA)
                    cv2.putText(out, NODE_LETTERS.get(names[j], names[j][:1]).upper(), (c[0] + 7, c[1] - 7),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6 * m, color, max(1, th), cv2.LINE_AA)
                free = [names[j] for j in range(len(names)) if j >= len(pts) or pts[j] is None]
                if v == self.edit["view"]:
                    msg = f"click {free[0].upper()}" if free else "drag a point to move it"
                else:
                    msg = "detections: drag a wrong one, right-click removes it" if pts else "not used"
                cv2.putText(out, msg, (8, out.shape[0] - int(12 * m)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * m,
                            (60, 60, 255), th, cv2.LINE_AA)
            guide_lines = self.draw_guide(out, v, k_frame, (x0, y0, z, s), m, th) if self.plan.get("guide") else []
            # what happens to the chosen fish on this frame (border in the fish's colour)
            lines = list(guide_lines)
            for k in self.tracks:
                col_k = LABEL_COLORS.get(d.name(t, k), GREY)
                run = self.run_at(k, k_frame)
                if (k_frame, k) in self.manual:
                    lines.append((f"{d.pkg['fish_ids'][k]}: hand-placed", col_k))
                elif run:
                    lines.append((f"{d.pkg['fish_ids'][k]}: DROPPED ({run[0]}-{run[1]}), {METHOD_TEXT[run[2]]}", col_k))
            if lines:
                cv2.rectangle(out, (1, 1), (out.shape[1] - 2, out.shape[0] - 2), lines[0][1], max(2, th))
            if self.pending is not None:
                lines.append((f"[ at {self.pending}: ] at the last wrong frame", (255, 255, 255)))
            if self.names_app and inside:
                lines.append(("NAMES: APPEARANCE", APPEAR_BGR))
            for li, (text, col_t) in enumerate(lines):
                cv2.putText(out, text, (8, int((48 + 22 * li) * m)), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * m, (0, 0, 0),
                            th + 2, cv2.LINE_AA)
                cv2.putText(out, text, (8, int((48 + 22 * li) * m)), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * m, col_t, th,
                            cv2.LINE_AA)
            title, warn = VIEWS[v], False
            left_out = [d.pkg["fish_ids"][k] for k in self.tracks
                        if v not in self.plan["fish"].get(str(k), {}).get("views", [0, 1, 2])]
            if left_out:
                title += f"  [left out for {', '.join(left_out)}]"
                warn = True
            elif v == 0 and self.plan.get("top_anchor", True):
                title += "  [top anchor]"
            cv2.putText(out, title, (8, int(24 * m)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * m,
                        (80, 80, 255) if warn else (255, 255, 255), th, cv2.LINE_AA)
            show(lab, out)
        if self.view3d.isVisible():
            self.draw3d(t, inside)
        self.timeline.update()
        self.frame_label.setText(f"frame {k_frame} ({k_frame / d.fps:.2f} s)   speed x{self.speed:g}   "
                                 f"{'IN EVENT' if inside else ''}   {'PLAYING' if self.playing else 'paused (Space)'}   Ctrl+Z undo |"
                                 f"   click fish: choose | O lines {'on' if self.overlay else 'OFF'} | "
                                 f"H only chosen {'ON' if self.only_chosen else 'off'} | "
                                 f"F follow {'ON' if self.follow else 'off'} | wheel zoom, right-drag pan, Z reset | "
                                 f"+/- line x{self.line_scale:g}")

    def draw_guide(self, out: np.ndarray, v: int, f: int, tf, m: float, th: int) -> list:
        """The guide's keys on this frame (top: body circle, head arrow; sides: depth clicks), the drag being
        made, and what to click next. Returns text lines for the camera."""
        g = self.plan["guide"]
        x0, y0, z, s = tf

        def sc(q):
            return int((q[0] * s - x0) * z), int((q[1] * s - y0) * z)
        for lab in g["labels"]:
            key = g["keys"].get(str(lab), {}).get(str(f))
            if not key:
                continue
            col = LABEL_COLORS.get(C.LABELS[lab], GREY)
            if v == 0:
                c = sc(key["top"])
                cv2.circle(out, c, int(11 * m), (255, 255, 255), th + 2, cv2.LINE_AA)
                cv2.circle(out, c, int(11 * m), col, th, cv2.LINE_AA)
                if key.get("head"):
                    cv2.arrowedLine(out, c, sc(key["head"]), col, th, cv2.LINE_AA, tipLength=0.3)
            elif key.get("side") and int(key["side"][0]) == v:
                c = sc(key["side"][1:])
                cv2.drawMarker(out, c, col, cv2.MARKER_DIAMOND, int(16 * m), th, cv2.LINE_AA)
        if v == 0 and self.guide_press is not None and self.guide_cur is not None:
            _x0, _y0, _z, ox, oy, _s = self.view_tf[0]
            p0 = (int(self.guide_press[0] - ox), int(self.guide_press[1] - oy))
            p1 = (int(self.guide_cur[0] - ox), int(self.guide_cur[1] - oy))
            col = LABEL_COLORS.get(C.LABELS[self.guide_label], GREY)
            cv2.circle(out, p0, int(11 * m), col, th, cv2.LINE_AA)
            if np.hypot(p1[0] - p0[0], p1[1] - p0[1]) > 8:
                cv2.arrowedLine(out, p0, p1, col, th, cv2.LINE_AA, tipLength=0.3)
        if v != 0:
            return []
        d = self.d
        trail = int(TRAIL_S * d.fps)                            # each name's course over the last 0.5 s
        for lab in g["labels"]:
            pts = []
            for ff in range(max(self.span[0], g["a"] - 1, f - trail), f + 1):
                k = Q.guide_track(d.names, d.first, ff, lab)
                if k is None or self.guide_hidden(ff, k):
                    continue
                x = self.at(ff, k)[0][d.pect]
                if np.isfinite(x).all():
                    pts.append(sc(project(d.cam[0], x)[0]))
            if len(pts) > 1:
                cv2.polylines(out, [np.asarray(pts, np.int32)], False, LABEL_COLORS.get(C.LABELS[lab], GREY),
                              max(1, th - 1), cv2.LINE_AA)
        col = LABEL_COLORS.get(C.LABELS[self.guide_label], GREY)
        if g["a"] <= f <= g["b"]:
            missing = self.guide_missing(f)
            if self.playing:
                text = "GUIDE: follow the fish with your eyes"
            elif missing:
                text = f"GUIDE: click {C.LABELS[self.guide_label]}'s body (drag to head)"
            else:
                text = "GUIDE: all keyed here (G plays on)"
        elif f == g["a"] - 1 or f == g["b"] + 1:
            text, col = "GUIDE END: tracked frame - are the NAMES right?", (0, 230, 255)
        else:
            text, col = f"GUIDE {g['a']}-{g['b']} (outside)", (200, 200, 200)
        return [(text, col)]

    def hand_nodes(self, frame: int, k: int) -> np.ndarray | None:
        """Nodes placed by hand for track ``k`` on ``frame``: the edit in progress, else a finished one."""
        if self.edit and self.edit["frame"] == frame and self.edit["track"] == k:
            nodes = self.edit_nodes()[0]
            return nodes if np.isfinite(nodes).all(axis=1).any() else None
        m = self.manual.get((frame, k))
        return m["nodes"] if m else None

    def appearance_name(self, r, k: int) -> str:
        perm = {p.split("=")[0]: p.split("=")[1] for p in str(r.detail).split("says ")[1].split(";")[0].split("/")}
        return perm.get(self.d.pkg["fish_ids"][k], self.d.name(self.d.t(int(self.pos)), k))

    def draw3d(self, t: int, inside: bool):
        d, r = self.d, self.row()
        trail = np.arange(max(0, t - int(TRAIL_S * d.fps)), t + 1, 3)
        fish = []
        for k in self.shown_tracks():
            if self.guide_hidden(d.first + t, k):
                continue
            name = self.shown_name(r, d.first + t, k, inside)[0]
            ring = k in self.tracks and (r.group == "geometry" or len(self.tracks) < 3)
            editing = self.edit is not None and self.edit["frame"] == d.first + t and self.edit["track"] == k
            hand = self.hand_nodes(d.first + t, k) if editing else None
            if editing and hand is None:                         # cleared, nothing triangulated yet
                continue
            nodes, src = (hand, 3) if editing else self.at(d.first + t, k)
            if src and self.show_tracked:                        # the tracked skeleton under a correction (T)
                fish.append({"nodes": d.nodes[t, k], "edges": d.edges, "head": d.head, "color": GREY,
                             "name": "", "dashed": True})
            fish.append({"nodes": nodes, "edges": d.edges, "head": d.head,
                         "color": LABEL_COLORS.get(name, GREY), "name": name, "trail": d.pkg["xyz"][trail, k],
                         "ring": ring})
        img, _ = scene3d.render_scene(self.view3d.width(), self.view3d.height(), self.view3d.orbit, d.lo, d.hi, fish,
                                      footer="T: tracked (grey dashed) under a correction | drag rotate, wheel zoom")
        show(self.view3d, img)

    # ---- keys
    def keyPressEvent(self, e):
        key, mod = e.key(), e.modifiers()
        ctrl, shift = bool(mod & QtCore.Qt.ControlModifier), bool(mod & QtCore.Qt.ShiftModifier)
        n = 10 if shift else 1
        view_keys = {QtCore.Qt.Key_O: "overlay", QtCore.Qt.Key_H: "only", QtCore.Qt.Key_F: "follow",
                     QtCore.Qt.Key_Plus: "thicker", QtCore.Qt.Key_Equal: "thicker", QtCore.Qt.Key_Minus: "thinner"}
        if ctrl and key == QtCore.Qt.Key_Z:
            self.undo()
            return
        if self.edit and key not in (QtCore.Qt.Key_E, QtCore.Qt.Key_Escape, QtCore.Qt.Key_Return,
                                     QtCore.Qt.Key_Enter, QtCore.Qt.Key_Z, *view_keys):
            self.statusBar().showMessage("placing points: click / drag in the cameras; E or Enter ends, Esc drops", 3000)
            return
        if key in view_keys:
            self.toggle_view(view_keys[key])
        elif key == QtCore.Qt.Key_Space:
            self.playing = not self.playing
            self.last_tick = time.time()
            if self.playing and self.plan.get("guide") and self.guide_stop_after(int(self.pos)) is not None \
                    and self.guide_stop_after(int(self.pos)) <= self.plan["guide"]["b"]:
                self.guide_play_from(int(self.pos))            # keys still missing: keep stopping at them
        elif key == QtCore.Qt.Key_R:
            self.pos, self.playing = float(self.span[0]), True
        elif key == QtCore.Qt.Key_Left:
            self.step(-n)
        elif key == QtCore.Qt.Key_Right:
            self.step(n)
        elif key in (QtCore.Qt.Key_Up, QtCore.Qt.Key_Down):
            i = SPEEDS.index(min(SPEEDS, key=lambda s: abs(s - self.speed)))
            self.speed = SPEEDS[int(np.clip(i + (1 if key == QtCore.Qt.Key_Up else -1), 0, len(SPEEDS) - 1))]
            self.render()
        elif key in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
            self.decide()
        elif ctrl and QtCore.Qt.Key_1 <= key <= QtCore.Qt.Key_3:
            self.toggle_from2d_view(key - QtCore.Qt.Key_1)
        elif key == QtCore.Qt.Key_Percent or (key == QtCore.Qt.Key_5 and shift):
            self.toggle_top_anchor()
        elif QtCore.Qt.Key_1 <= key <= QtCore.Qt.Key_5:
            self.press(Q.DECISIONS[key - QtCore.Qt.Key_1])
        elif key in (QtCore.Qt.Key_D, QtCore.Qt.Key_A):
            self.toggle_drop_frame()
        elif key == QtCore.Qt.Key_G:
            if shift:
                self.clear_guide()
            else:
                self.start_guide()
        elif key == QtCore.Qt.Key_E:
            if self.edit:
                self.finish_edit()
            elif self.plan.get("guide"):
                self.statusBar().showMessage("E is off while the event is guided (Shift+G drops the guide)", 4000)
            else:
                self.start_edit(from_2d=shift)
        elif key == QtCore.Qt.Key_Escape and self.edit:
            self.edit = None
            if self.undo_stack:
                self.undo_stack.pop()                            # the snapshot taken when the edit began
            self.changed()
        elif key == QtCore.Qt.Key_X:
            if self.plan.get("guide"):
                self.guide_drop_frame()
            else:
                self.drop_manual()
        elif key in (QtCore.Qt.Key_BracketLeft, QtCore.Qt.Key_BracketRight) and self.plan.get("guide"):
            self.guide_bound(end=key == QtCore.Qt.Key_BracketRight)
        elif key == QtCore.Qt.Key_BracketLeft:
            self.mark_start()
        elif key == QtCore.Qt.Key_BracketRight:
            self.mark_end()
        elif key in (QtCore.Qt.Key_Backspace, QtCore.Qt.Key_Delete):
            self.delete_interval()
        elif key == QtCore.Qt.Key_P:
            self.toggle_partner()
        elif key == QtCore.Qt.Key_T:
            self.show_tracked = not self.show_tracked
            self.statusBar().showMessage("tracked skeleton under a correction " +
                                         ("shown (grey)" if self.show_tracked else "hidden"), 3000)
            self.render()
        elif key in (QtCore.Qt.Key_PageDown, QtCore.Qt.Key_Period):
            self.load(self.i + 1)
        elif key in (QtCore.Qt.Key_PageUp, QtCore.Qt.Key_Comma):
            self.load(self.i - 1)
        elif key == QtCore.Qt.Key_U:
            self.next_undecided()
        elif key == QtCore.Qt.Key_Z:
            if self.manual_box or self.follow_zoom != 1.0:        # first Z undoes the wheel zoom
                self.manual_box, self.follow_zoom = {}, 1.0
            else:
                self.zoom_on = not self.zoom_on
            self.render()
        elif key == QtCore.Qt.Key_S:
            if shift:
                self.join_split()
            else:
                self.split_here()
        elif QtCore.Qt.Key_7 <= key <= QtCore.Qt.Key_9 and self.plan.get("guide"):
            lab = key - QtCore.Qt.Key_7
            if lab in self.plan["guide"]["labels"]:
                self.guide_label = lab
                self.statusBar().showMessage(f"next click in the top camera: {C.LABELS[lab]}", 3000)
                self.changed()
            else:
                self.statusBar().showMessage(f"{C.LABELS[lab]} is not guided in this event", 3000)
        elif QtCore.Qt.Key_7 <= key <= QtCore.Qt.Key_9:
            self.toggle_track(key - QtCore.Qt.Key_7)
        else:
            super().keyPressEvent(e)

    def closeEvent(self, e):
        for v in self.d.videos:
            v.close()
        super().closeEvent(e)


GEOMETRY_HINT = ("Frames you do not drop stay as tracked. Dropped frames are rebuilt from SLEAP's 2D detections "
                 "(every detection, the one nearest where the kept and hand-placed frames put the fish); only what "
                 "SLEAP did not detect is interpolated (2 interpolates everything). Ctrl+1/2/3 leave a wrong camera out. "
                 "P: another fish whose points sat on the corrected fish is fixed too (red x). 4: wrong and unfixable.")
HINTS = {
    "discarded": ("You discarded this stretch in the ID-pass. 1: appearance names for the whole event; right only in "
                  "part: S splits the event at this frame, then press 1 in the right half only. 3 everything right, "
                  "4 keep discarded. Magenta labels read yours&gt;appearance."),
    "appearance": ("Your names and appearance disagree here. 1: appearance names for the whole event; right only in "
                   "part: S splits the event at this frame, then press 1 in the right half only. 4 cannot tell."),
}
DISABLED_TIP = "Only for appearance and discarded events with appearance evidence: geometry events never rename fish."


def find_appearance(package: Path) -> Path | None:
    """The single ``<package>/appearance/<run>`` holding ``evidence.npz``, else None."""
    runs = sorted(q.parent for q in (package / "appearance").glob("*/evidence.npz"))
    return runs[0] if len(runs) == 1 else None


def list_packages(root: Path) -> list[dict]:
    """Every package under ``root`` that has an event list, with its progress."""
    out = []
    for ev in sorted(root.glob(f"*/*/{Q.FOLDER}/events.csv")):
        package = ev.parent.parent
        events = Q.load_events(ev.parent)
        dec = inherit_merged(events, Q.load_events(ev.parent, merge=False), read_decisions(ev.parent))
        n, done = len(events), int(events.event_id.isin(dec.event_id).sum())
        out.append({"package": package, "recording": package.parent.name, "events": n, "decided": done})
    return out


def pick_package(root: Path) -> Path | None:
    rows = list_packages(root)
    if not rows:
        QtWidgets.QMessageBox.warning(None, "event review", f"No event list under {root}.\n"
                                      "Build one with: python -m scripts.review.event_queue build <package>")
        return None
    items = [f"{r['recording']}   {r['decided']}/{r['events']} decided"
             + ("   DONE" if r["decided"] >= r["events"] else "") for r in rows]
    first = next((i for i, r in enumerate(rows) if r["decided"] < r["events"]), 0)
    item, ok = QtWidgets.QInputDialog.getItem(None, "event review - choose a recording",
                                              "Recordings with an event list (finished ID-pass):", items, first, False)
    return rows[items.index(item)]["package"] if ok else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("package", type=Path, help="a package, or a folder of recordings (opens a chooser)")
    ap.add_argument("--appearance", type=Path, default=None,
                    help="default: the single <package>/appearance/<run> holding evidence.npz")
    ap.add_argument("--reviewer", default=getpass.getuser())
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--screenshot", type=Path, default=None)
    args = ap.parse_args(argv)
    app = QtWidgets.QApplication([])
    chooser = not (args.package / Q.FOLDER / "events.csv").is_file()
    while True:
        package = pick_package(args.package) if chooser else args.package
        if package is None:
            return 0
        appearance = args.appearance if args.appearance and not chooser else find_appearance(package)
        win = Main(package, appearance, args.reviewer)
        win.resize(1700, 1000)
        win.show()
        if args.smoke_test:
            def finish():
                win.playing = False
                win.seek((win.range[0] + win.range[1]) // 2)
                if args.screenshot:
                    win.grab().save(str(args.screenshot))
                app.quit()
            QtCore.QTimer.singleShot(3000, finish)
            return app.exec_()
        app.exec_()
        if not chooser:
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
