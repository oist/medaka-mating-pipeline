"""Event review GUI (version 2): decide the queued events of one recording, one short clip each.

``python -m scripts.review.event_gui <package> [--appearance <package>/appearance/<run>] [--reviewer NAME]``

The queue (``event_queue build``) holds only what still needs a human after the ID-pass: appearance
disagreements with kept names, ranges the ID-pass discarded, and the skeleton jumps / wrong body
lengths left after the automatic spike repair. Each item plays as a clip (the event +- 1 s, looping,
0.5x by default) in the three cameras (zoomed onto the fish involved) and a 3D view; the timeline under
it shows the event, the ID-pass status, the appearance agreement, the body position's step per frame
(dashed: 6 mm) and the body length against the track's median (band: 0.65-1.25).

Every key shows its effect at once and saves nothing; Enter saves what is shown and moves on. Each item
opens paused on its problem frame (the largest jump or body-length error, or the first change of
names); Space plays, R plays from the start of the clip. The proposal is preselected:

* 1 - names: ID-pass or appearance names (appearance and discarded events); skeletons recoloured
* 2 - bridge on / off: the chosen fish's positions over the range interpolated, drawn in the cameras
  (projected) and in 3D in the fish's colour, the tracked skeleton thin and grey under it
* 3 - keep the tracked positions (bridge and discard off)
* 4 - discard on / off: keep it out (rows stay, flagged not usable, positions filled)
* A - anchor on / off at the current frame: a frame whose tracked skeleton is right; the bridge passes
  through it, so a long range can be bridged piece by piece between right frames
* E - place the chosen fish's nodes by hand on the current frame: click mouth, pectoral, tail in a
  camera (right-click takes the last click back), then the same in a second camera; each node seen in
  two cameras is triangulated and drawn at once. E again (or Enter) ends it, Esc drops it. A hand-placed
  frame is kept and the bridge passes through it, like an anchor (``manual_points.csv``)
* Enter - save and go on

[ and ] move the event's start / end to the current frame before deciding (e.g. to bridge exactly
the bad frames), Backspace restores them. S splits the event at the current frame into two that are
decided separately (``splits.csv``); Shift+S joins the two halves again (their decisions are dropped).
7 / 8 / 9 choose which fish (ID_1 / ID_2 / ID_3) a bridge or discard applies to: the others stay as
tracked. Labels in magenta read ``ID-pass name>appearance name``. In the 3D view the bridged positions of the affected fish
are previewed in white. PageDown / PageUp (or . and ,, or the buttons) next / previous item, U next undecided, Space play/pause,
R replay, Left/Right one frame (Shift: 10), Up/Down speed, Z camera zoom on/off, double-click a camera
to show it alone. The filters above select identity / geometry items and undecided ones.

Decisions are written at every save to ``<package>/event_review/decisions.csv`` (and appended to
``decisions.log.jsonl``): human-made data, copy them to the shared asset storage after a session.
The ID-pass ledger is never written. ``export_events`` makes the complete 3D file when all are decided.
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

from scripts.review import event_queue as Q
from scripts.review import id_correct as C
from scripts.review import id_segments as S
from scripts.review import dlt, scene3d
from scripts.review.export_events import DECISION_COLUMNS, read_decisions
from scripts.review.review_gui import LABEL_COLORS, VIEWS, ProxyVideo, proxy_fps

PAD_S = 1.0
SPEEDS = (0.1, 0.25, 0.5, 1.0)
DEFAULT_SPEED = 0.5
TRAIL_S = 0.5
CROP_PAD, CROP_MIN = 60, 150            # proxy pixels
GREY = (160, 160, 160)
STATUS_RGB = {S.NOT_ANALYSED: (25, 25, 25), S.UNWATCHED: (90, 90, 100), S.WATCHED_SAFE: (63, 163, 77),
              S.WATCHED_DANGER: (150, 170, 60), S.UNUSABLE: (200, 60, 60)}
APPEAR_RGB = ((45, 45, 45), (63, 163, 77), (230, 60, 200))
APPEAR_BGR = (200, 60, 230)     # label text where appearance names a fish differently from the ID-pass
KEYS = {"appearance": "1", "bridge": "2", "keep": "3", "discard": "4"}
TEXT = {"appearance": "names: ID-pass / appearance", "bridge": "bridge the chosen fish (on / off)",
        "keep": "keep the tracked positions", "discard": "discard (on / off)"}
NODE_LETTERS = {"mouth": "M", "pectoral": "P", "tail": "T"}
PROPOSAL_TEXT = {"appearance": "appearance names, tracked positions", "bridge": "ID-pass names, bridge positions",
                 "keep": "ID-pass names, tracked positions", "discard": "discard"}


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


class ViewLabel(QtWidgets.QLabel):
    double_clicked = QtCore.pyqtSignal()
    clicked = QtCore.pyqtSignal(float, float, bool)        # x, y in the label, right button

    def __init__(self):
        super().__init__()
        self.setMinimumSize(160, 160)
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.setStyleSheet("background:black;")

    def mouseDoubleClickEvent(self, _e):
        self.double_clicked.emit()

    def mousePressEvent(self, e):
        self.clicked.emit(float(e.x()), float(e.y()), e.button() == QtCore.Qt.RightButton)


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
    seek = QtCore.pyqtSignal(int)
    ROWS = ("event", "ID-pass", "appear.", "step", "length")

    def __init__(self, win):
        super().__init__()
        self.win = win
        self.setMinimumHeight(170)

    def _x(self, f):
        a, b = self.win.span
        return (f - a) / max(b - a, 1) * (self.width() - 1)

    def paintEvent(self, _e):
        win, d = self.win, self.win.d
        p = QtGui.QPainter(self)
        w, h = self.width(), self.height()
        f = max(10, int(h / 15))
        font = p.font()
        font.setPixelSize(f)
        p.setFont(font)
        p.fillRect(self.rect(), QtGui.QColor(34, 34, 34))
        hs = [h * 0.12, h * 0.1, h * 0.1, h * 0.34, h * 0.34]
        tops = np.cumsum([0] + hs)
        a, b = win.span
        ta, tb = d.t(a), d.t(b)
        xs = [self._x(d.first + t) for t in range(ta, tb + 2)]
        # event range (as decided or adjusted)
        cur = win.row()
        for sib in win.siblings().itertuples():                 # the other halves of a split event, dimmed
            if sib.event_id != cur.event_id:
                p.fillRect(QtCore.QRectF(self._x(sib.start), tops[0] + hs[0] * 0.25,
                                         max(self._x(sib.end + 1) - self._x(sib.start), 2), hs[0] * 0.5),
                           QtGui.QColor(120, 105, 30))
        s, e = win.range
        p.fillRect(QtCore.QRectF(self._x(s), tops[0], max(self._x(e + 1) - self._x(s), 2), hs[0]),
                   QtGui.QColor(230, 200, 0))
        for (fm, _k) in win.manual:                             # hand-placed frames: green ticks
            p.fillRect(QtCore.QRectF(self._x(fm) - 2, tops[0], 4, hs[0]), QtGui.QColor(40, 220, 120))
        for fa in sorted(win.anchors):                          # anchor frames: white ticks
            p.fillRect(QtCore.QRectF(self._x(fa) - 1.5, tops[0], 3, hs[0]), QtGui.QColor(255, 255, 255))
        p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255), 2))
        for sib in win.siblings().itertuples():
            if sib.start > cur.root_start:
                p.drawLine(QtCore.QPointF(self._x(sib.start), tops[0]), QtCore.QPointF(self._x(sib.start), tops[1]))
        status = d.state["status"]
        for i, t in enumerate(range(ta, tb + 1)):
            p.fillRect(QtCore.QRectF(xs[i], tops[1] + 2, xs[i + 1] - xs[i] + 0.5, hs[1] - 4),
                       QtGui.QColor(*STATUS_RGB[int(status[t])]))
            if d.app_codes is not None:
                code = int(d.app_codes[min(t // d.app_bins["step"], len(d.app_codes) - 1)])
                if win.app_names is not None:                    # per frame, as the labels on the video
                    i_ = int(np.clip(d.first + t - win.span[0], 0, len(win.app_names) - 1))
                    code = 2 if (win.app_names[i_] != d.names[t]).any() else (1 if code else 0)
                p.fillRect(QtCore.QRectF(xs[i], tops[2] + 2, xs[i + 1] - xs[i] + 0.5, hs[2] - 4),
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
            p.drawLine(QtCore.QPointF(self._x(fr), tops[2]), QtCore.QPointF(self._x(fr), h))
        tracks = win.tracks
        for row, series, ref, top in ((3, d.step, (Q.JUMP_MM,), 15.0), (4, d.length_ratio, Q.LENGTH_RANGE, 1.6)):
            y0, hh = tops[row] + 3, hs[row] - 6

            def y_of(v, y0=y0, hh=hh, top=top):
                return y0 + hh * (1 - min(max(v, 0.0), top) / top)
            p.setPen(QtGui.QPen(QtGui.QColor(150, 150, 150), 1, QtCore.Qt.DashLine))
            for r in ref:
                p.drawLine(QtCore.QPointF(0, y_of(r)), QtCore.QPointF(w, y_of(r)))
            for k in tracks:
                col = LABEL_COLORS.get(d.name(min(max((ta + tb) // 2, 0), len(d.names) - 1), k), GREY)
                p.setPen(QtGui.QPen(QtGui.QColor(col[2], col[1], col[0]), 2))
                vals = series[ta:tb + 1, k]
                pts = [QtCore.QPointF(xs[i], y_of(v)) for i, v in enumerate(vals) if np.isfinite(v)]
                if len(pts) > 1:
                    p.drawPolyline(QtGui.QPolygonF(pts))
        p.setPen(QtGui.QColor(215, 215, 215))
        labels = list(self.ROWS)
        labels[3], labels[4] = "step mm (6)", "length/med"
        for i, name in enumerate(labels):
            cell = QtCore.QRectF(0, tops[i], 6 * f, hs[i])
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
        if e.y() < self.height() * 0.12:                        # the event row: pick a half of a split event
            for sib in self.win.siblings().itertuples():
                if sib.start <= f <= sib.end and sib.event_id != self.win.row().event_id:
                    self.win.goto(sib.event_id, f)
                    return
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
        self.items = self.d.events
        self.i, self.pos, self.playing, self.speed = 0, 0.0, True, DEFAULT_SPEED
        self.zoom_on, self.solo = True, None
        self.edit, self.view_tf = None, {}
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
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(3)
        self.cams = []
        for v in range(3):
            lab = ViewLabel()
            lab.double_clicked.connect(lambda v=v: None if self.edit else self.toggle_solo(v))
            lab.clicked.connect(lambda x, y, right, v=v: self.view_click(v, x, y, right))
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
        self.range = (int(prev["start"]), int(prev["end"])) if prev else (int(r.start), int(r.end))
        pad = int(PAD_S * d.fps)
        self.span = (max(d.first, int(r.root_start) - pad),
                     min(d.first + len(d.pkg["frames"]) - 1, int(r.root_end) + pad))
        self.tracks = Q.decision_tracks(r, prev.get("tracks", "") if prev else "")
        self.names_app, self.pos_action = Q.parse_decision(prev["decision"] if prev else r.proposal)
        self.anchors = set(Q.parse_anchors(prev.get("anchors", "")) if prev else [])
        self.edit = None
        mine = self.manual_saved[self.manual_saved.event_id == r.event_id]
        self.manual = {key: {"nodes": nodes, "clicks": self.clicks_of(mine, *key)}
                       for key, nodes in Q.manual_nodes(mine, list(d.pkg["node_names"])).items()}
        self.playing, self.t_item = False, time.time()
        self.crops = {}
        allowed = Q.event_options(r, d.app_bins is not None)
        self.app_names = (Q.appearance_naming(d.app_bins, d.names, d.first, *self.span, d.app_logp, d.pect_pos)
                          if d.app_bins is not None else None)
        self.pos = float(self.focus_frame(r))
        self.update_preview()
        for dec, btn in self.buttons.items():
            btn.setEnabled(dec in allowed or dec != "appearance")
            btn.setToolTip("" if dec in allowed or dec != "appearance" else DISABLED_TIP)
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
        """The positions the current choices give, per chosen track over the range (bridge only)."""
        d = self.d
        a, b = d.t(self.range[0]), d.t(self.range[1])
        self.preview = {}
        if self.pos_action == "bridge":
            anchors = [d.t(f) for f in self.anchors]
            for k in self.tracks:
                fixed = {d.t(f): m["nodes"] for (f, kk), m in self.manual.items() if kk == k}
                self.preview[k] = bridged(d.nodes[:, k], a, b, anchors, fixed)

    # ---- nodes placed by hand
    def clicks_of(self, rows: pd.DataFrame, frame: int, k: int) -> dict:
        g = rows[(rows.frame == frame) & (rows.track == k)]
        names = list(self.d.pkg["node_names"])
        out = {}
        for v, h in g.groupby("view"):
            pts = [None] * len(names)
            for row in h.itertuples():
                pts[names.index(row.node)] = (float(row.u), float(row.v))
            out[VIEWS.index(v)] = pts
        return out

    def start_edit(self):
        if len(self.tracks) != 1:
            self.statusBar().showMessage("choose one fish with 7 / 8 / 9 first, then E", 5000)
            return
        f, k = int(self.pos), self.tracks[0]
        self.playing = False
        old = self.manual.get((f, k))
        self.edit = {"frame": f, "track": k, "clicks": {v: list(p) for v, p in (old["clicks"] if old else {}).items()}}
        self.changed()

    def edit_nodes(self) -> tuple[np.ndarray, np.ndarray]:
        """Triangulated nodes ``(N, 3)`` of the clicks so far and the worst reprojection error per node."""
        d, e = self.d, self.edit
        n_nodes = len(d.pkg["node_names"])
        nodes, err = np.full((n_nodes, 3), np.nan), np.full(n_nodes, np.nan)
        for j in range(n_nodes):
            views = [v for v, pts in e["clicks"].items()
                     if j < len(pts) and pts[j] is not None and np.isfinite(pts[j]).all()]
            if len(views) >= 2:
                X, ev = dlt.triangulate([d.cam[v] for v in views], [e["clicks"][v][j] for v in views])
                nodes[j], err[j] = X, ev.max()
        return nodes, err

    def finish_edit(self):
        e = self.edit
        nodes, err = self.edit_nodes()
        if not np.isfinite(nodes).all(axis=1).any():
            self.statusBar().showMessage("nothing placed: click each node in at least two cameras (Esc drops)", 5000)
            return
        self.manual[(e["frame"], e["track"])] = {"nodes": nodes, "clicks": e["clicks"], "err": err}
        self.edit = None
        if self.pos_action == "discard":
            self.pos_action = "keep"
        self.statusBar().showMessage(f"frame {e['frame']}: {int(np.isfinite(nodes).all(axis=1).sum())} nodes placed "
                                     f"(worst reprojection {np.nanmax(err):.1f} px); Enter saves", 6000)
        self.changed()

    def drop_manual(self):
        f, k = int(self.pos), self.tracks[0] if self.tracks else -1
        if self.manual.pop((f, k), None) is not None:
            self.changed()

    def view_click(self, v: int, x: float, y: float, right: bool):
        if not self.edit or v not in self.view_tf:
            return
        x0, y0, z, ox, oy, s = self.view_tf[v]
        u, w = (x0 + (x - ox) / z) / s, (y0 + (y - oy) / z) / s      # source-video pixels
        pts = self.edit["clicks"].setdefault(v, [])
        if right:
            while pts and pts[-1] is None:
                pts.pop()
            if pts:
                pts.pop()
        elif len(pts) < len(self.d.pkg["node_names"]):
            pts.append((u, w))
        self.changed()

    def changed(self):
        self.update_preview()
        self.style_buttons()
        self.update_info()
        self.render()

    def press(self, what: str):
        r = self.row()
        if what == "appearance":
            if "appearance" not in Q.event_options(r, self.d.app_bins is not None):
                self.statusBar().showMessage(DISABLED_TIP, 4000)
                return
            self.names_app = not self.names_app
        elif what == "bridge":
            self.pos_action = "keep" if self.pos_action == "bridge" else "bridge"
        elif what == "keep":
            self.pos_action = "keep"
        elif what == "discard":
            self.pos_action = "keep" if self.pos_action == "discard" else "discard"
        self.changed()

    def toggle_anchor(self):
        f = int(self.pos)
        if not self.range[0] <= f <= self.range[1]:
            self.statusBar().showMessage("anchors go inside the event range", 4000)
            return
        self.anchors ^= {f}
        if self.anchors and self.pos_action != "bridge":
            self.pos_action = "bridge"
        self.changed()

    def style_buttons(self):
        for dec, btn in self.buttons.items():
            on = self.names_app if dec == "appearance" else dec == self.pos_action
            btn.setStyleSheet(("font-weight:bold; background:#f3c6ef;" if dec == "appearance" else
                               "font-weight:bold; background:#cfe8ff;") if on else "")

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
        who = "all three fish" if r.group == "identity" else ", ".join(
            f"{d.pkg['fish_ids'][k]} ({d.name(mid, k)})" for k in Q.event_tracks(r))
        sel = " ".join(f"<b>{7 + k}</b> {'[x]' if k in self.tracks else '[ ]'} {d.pkg['fish_ids'][k]} ({d.name(mid, k)})"
                       for k in range(3))
        s, e = self.range
        self.info.setText(
            f"<b>{r.event_id}: {r.kind}</b> ({r.group}, {who})<br>"
            f"{r.start / d.fps:.2f}-{r.end / d.fps:.2f} s ({(r.end - r.start + 1) / d.fps:.2f} s); range now "
            f"{s}-{e}{' (moved with [ ])' if (s, e) != (int(r.start), int(r.end)) else ''}<br>{r.detail}<br>"
            f"bridge / discard applies to: {sel} &nbsp; (S split here, Shift+S join)<br>"
            f"shown now (not saved until Enter): names <b>{'APPEARANCE' if self.names_app else 'ID-pass'}</b>, "
            f"positions <b>{self.pos_action}</b>"
            f"{f', anchors {sorted(self.anchors)}' if self.anchors else ''}"
            f"&nbsp;&nbsp; proposal: {PROPOSAL_TEXT[r.proposal]}<br>"
            + self.edit_text()
            + f"<span style='color:#444'>{HINTS.get(r.kind, GEOMETRY_HINT)}</span>"
            + (f"<br><span style='color:#1a7f37'>decided: <b>{prev['decision']}</b> by {prev['reviewer']}</span>"
               if prev else "<br><span style='color:#b35900'>not decided yet</span>"))
        n_done = int(self.d.events.event_id.isin(list(self.decisions)).sum())
        self.header.setText(f"<b>{self.d.package.parent.name}</b> &nbsp; item {self.i + 1} / {len(self.items)} in the list")
        self.progress.setText(f"decided {n_done} / {len(self.d.events)}"
                              + ("  - all done: run export_events" if n_done == len(self.d.events) else ""))

    def edit_text(self) -> str:
        d = self.d
        placed = ", ".join(f"{f} {d.pkg['fish_ids'][k]}" for f, k in sorted(self.manual))
        if not self.edit:
            return (f"<span style='color:#0a6'>hand-placed frames: {placed}</span> (E edits, X drops)<br>"
                    if placed else "")
        e, names = self.edit, list(d.pkg["node_names"])
        per_view = []
        for v in range(len(VIEWS)):
            pts = e["clicks"].get(v, [])
            nxt = names[len(pts)] if len(pts) < len(names) else "done"
            per_view.append(f"{VIEWS[v]}: {len(pts)}/{len(names)} (next {nxt})")
        _nodes, err = self.edit_nodes()
        done = [f"{names[j]} {err[j]:.1f}px" for j in range(len(names)) if np.isfinite(err[j])]
        return (f"<span style='color:#c00'><b>PLACING NODES</b> of {d.pkg['fish_ids'][e['track']]} on frame "
                f"{e['frame']}: click {' / '.join(names)} in a camera, then in a second one; right-click undoes."
                f"</span><br>{' | '.join(per_view)}<br>triangulated: {', '.join(done) or 'none yet'} "
                f"(E or Enter: done, Esc: drop)<br>")

    def next_undecided(self):
        for k in list(range(self.i + 1, len(self.items))) + list(range(0, self.i + 1)):
            if self.items.event_id.iloc[k] not in self.decisions:
                self.load(k)
                return
        self.statusBar().showMessage("every item in the list is decided", 5000)

    def decide(self, *_):
        """Save what is shown (names, positions, fish, anchors, hand-placed nodes) and go on."""
        if self.edit:
            self.finish_edit()
            return
        r = self.row()
        decision = "discard" if self.pos_action == "discard" else Q.compose_decision(self.names_app, self.pos_action)
        names_app, _pos = Q.parse_decision(decision)
        options = Q.event_options(r, self.d.app_bins is not None)
        if (names_app and "appearance" not in options) or (not names_app and decision not in options):
            self.statusBar().showMessage(f"'{decision}' is not an option for a {r.kind} event", 4000)
            return
        entry = {"decision": decision, "start": self.range[0], "end": self.range[1], "reviewer": self.reviewer,
                 "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds_on_item": round(time.time() - self.t_item),
                 "note": "",
                 "tracks": "" if sorted(self.tracks) == Q.event_tracks(r) else ";".join(map(str, sorted(self.tracks))),
                 "anchors": ";".join(str(f) for f in sorted(self.anchors)) if self.pos_action == "bridge" else ""}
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
                                 "saved_at": now})
        rest = self.manual_saved[self.manual_saved.event_id != event_id]
        self.manual_saved = pd.concat([rest, pd.DataFrame(rows, columns=Q.MANUAL_COLUMNS)], ignore_index=True)
        if len(self.manual_saved) or self.manual_path.is_file():
            tmp = self.manual_path.with_suffix(".tmp")
            self.manual_saved[Q.MANUAL_COLUMNS].to_csv(tmp, index=False)
            os.replace(tmp, self.manual_path)

    def write_decisions(self):
        rows = [{"event_id": k, **v} for k, v in self.decisions.items()]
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
        self.pos += self.speed * self.d.fps * min(dt, 0.2)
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
        pts = (d.proj[a:b + 1][:, shown, v] * d.scale[v]).reshape(-1, 2)
        pts = pts[np.isfinite(pts).all(axis=1)]
        H, W = shape
        if not len(pts):
            box = (0, 0, W, H)
        else:
            (x0, y0), (x1, y1) = pts.min(axis=0) - CROP_PAD, pts.max(axis=0) + CROP_PAD
            cw, ch = max(x1 - x0, CROP_MIN), max(y1 - y0, CROP_MIN)
            cw, ch = (ch * aspect, ch) if cw / ch < aspect else (cw, cw / aspect)
            cw, ch = min(cw, W), min(ch, H)
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            box = (int(np.clip(cx - cw / 2, 0, W - cw)), int(np.clip(cy - ch / 2, 0, H - ch)), int(cw), int(ch))
        self.crops[key] = box
        return box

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
            x0, y0, cw, ch = self.crop(v, img.shape[:2], lw_ / lh_) if self.zoom_on else (0, 0, img.shape[1], img.shape[0])
            z = min(lw_ / cw, lh_ / ch)
            out = cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (max(1, int(cw * z)), max(1, int(ch * z))))
            self.view_tf[v] = (x0, y0, z, (lab.width() - out.shape[1]) / 2, (lab.height() - out.shape[0]) / 2,
                               d.scale[v])
            m = float(np.clip(min(out.shape[:2]) / 450.0, 0.7, 2.5))
            th = max(1, int(round(2 * m)))
            s = d.scale[v]
            for k in range(3):
                name, alt_name = self.shown_name(r, k_frame, k, inside)
                col = LABEL_COLORS.get(name, GREY)
                kp = d.kp[t, k, v]
                ok = np.isfinite(kp).all(axis=1)
                q = np.nan_to_num((kp * s - [x0, y0]) * z).astype(int)
                new = self.preview.get(k) if inside else None
                hand = self.hand_nodes(k_frame, k)
                if hand is not None:                             # hand-placed nodes replace the tracked ones here
                    new = None
                for a, b in d.edges:
                    if ok[a] and ok[b]:
                        cv2.line(out, tuple(q[a]), tuple(q[b]), GREY if new is not None else col,
                                 1 if new is not None else th, cv2.LINE_AA)
                if new is not None:                              # the bridged skeleton, as it will be exported
                    uv = project(d.cam[v], new[t - d.t(self.range[0])])
                    qq = np.nan_to_num((uv * s - [x0, y0]) * z).astype(int)
                    for a, b in d.edges:
                        cv2.line(out, tuple(qq[a]), tuple(qq[b]), col, th + 1, cv2.LINE_AA)
                    cv2.circle(out, tuple(qq[d.head]), max(2, th + 1), col, -1, cv2.LINE_AA)
                if hand is not None:
                    uv = project(d.cam[v], np.nan_to_num(hand))
                    qq = ((uv * s - [x0, y0]) * z).astype(int)
                    okh = np.isfinite(hand).all(axis=1)
                    for a, b in d.edges:
                        if okh[a] and okh[b]:
                            cv2.line(out, tuple(qq[a]), tuple(qq[b]), (255, 255, 255), th + 3, cv2.LINE_AA)
                            cv2.line(out, tuple(qq[a]), tuple(qq[b]), col, th + 1, cv2.LINE_AA)
                    for j in np.flatnonzero(okh):
                        cv2.circle(out, tuple(qq[j]), max(3, th + 2), col, -1, cv2.LINE_AA)
                if inside and self.pos_action == "discard" and k in self.tracks:
                    pr_ = d.proj[t, k, v]
                    if np.isfinite(pr_).all():
                        cc = tuple(((pr_ * s - [x0, y0]) * z).astype(int))
                        cv2.drawMarker(out, cc, (60, 60, 230), cv2.MARKER_TILTED_CROSS, int(30 * m), th + 1)
                pr = d.proj[t, k, v]
                if np.isfinite(pr).all():
                    c = tuple(((pr * s - [x0, y0]) * z).astype(int))
                    if not ok.any():
                        cv2.drawMarker(out, c, col, cv2.MARKER_CROSS, int(14 * m), th)
                    if k in self.tracks and (r.group == "geometry" or len(self.tracks) < 3):
                        cv2.circle(out, c, int(26 * m), (0, 230, 255), th, cv2.LINE_AA)
                    ledger_name = d.name(t, k)
                    alt = alt_name
                    name = ledger_name if alt == ledger_name else name
                    text = ledger_name if alt == ledger_name else f"{ledger_name}>{alt}"   # ID-pass > appearance
                    org = (int(c[0] + 10 * m), int(c[1] - 10 * m))
                    cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8 * m, (0, 0, 0), th + 2, cv2.LINE_AA)
                    cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8 * m,
                                col if alt == name else APPEAR_BGR, th, cv2.LINE_AA)
            if self.edit and k_frame == self.edit["frame"]:        # the clicks of this camera
                names = list(d.pkg["node_names"])
                for j, q in enumerate(self.edit["clicks"].get(v, [])):
                    if q is None:
                        continue
                    c = (int((q[0] * s - x0) * z), int((q[1] * s - y0) * z))
                    cv2.circle(out, c, max(4, th + 3), (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.putText(out, NODE_LETTERS.get(names[j], names[j][:1]).upper(), (c[0] + 6, c[1] - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6 * m, (255, 255, 255), th, cv2.LINE_AA)
                n_here = len(self.edit["clicks"].get(v, []))
                msg = f"click {names[n_here].upper()}" if n_here < len(names) else "done here"
                cv2.putText(out, msg, (8, out.shape[0] - int(12 * m)), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * m,
                            (60, 60, 255), th + 1, cv2.LINE_AA)
            if inside:
                cv2.rectangle(out, (2, 2), (out.shape[1] - 3, out.shape[0] - 3), (0, 230, 255), max(3, th * 2))
                if self.names_app:
                    cv2.putText(out, "NAMES: APPEARANCE", (8, int(48 * m)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * m,
                                APPEAR_BGR, th, cv2.LINE_AA)
                if k_frame in self.anchors:
                    cv2.putText(out, "ANCHOR", (8, int(72 * m)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * m,
                                (255, 255, 255), th, cv2.LINE_AA)
            cv2.putText(out, VIEWS[v], (8, int(24 * m)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * m, (255, 255, 255), th,
                        cv2.LINE_AA)
            show(lab, out)
        if self.view3d.isVisible():
            self.draw3d(t, inside)
        self.timeline.update()
        self.frame_label.setText(f"frame {k_frame} ({k_frame / d.fps:.2f} s)   speed x{self.speed:g}   "
                                 f"{'IN EVENT' if inside else ''}   {'PLAYING' if self.playing else 'paused (Space)'}"
                                 f"   [ ] move start/end, Backspace reset, A anchor, Z zoom")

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
        a = d.t(self.range[0])
        for k in range(3):
            name = self.shown_name(r, d.first + t, k, inside)[0]
            new = self.preview.get(k) if inside else None
            hand = self.hand_nodes(d.first + t, k)
            ring = k in self.tracks and (r.group == "geometry" or len(self.tracks) < 3)
            if new is not None:                                  # tracked: grey dashed; bridged: the fish's colour
                fish.append({"nodes": d.nodes[t, k], "edges": d.edges, "head": d.head, "color": GREY, "name": "",
                             "dashed": True})
            if hand is not None:
                base = d.nodes[t, k].copy()
                okh = np.isfinite(hand).all(axis=1)
                base[okh] = hand[okh]
                fish.append({"nodes": d.nodes[t, k], "edges": d.edges, "head": d.head, "color": GREY, "name": "",
                             "dashed": True})
            fish.append({"nodes": base if hand is not None else new[t - a] if new is not None else d.nodes[t, k],
                         "edges": d.edges, "head": d.head,
                         "color": LABEL_COLORS.get(name, GREY), "name": name, "trail": d.pkg["xyz"][trail, k],
                         "ring": ring})
        img, _ = scene3d.render_scene(self.view3d.width(), self.view3d.height(), self.view3d.orbit, d.lo, d.hi, fish,
                                      footer="grey dashed: tracked, replaced by the bridge | drag rotate, wheel zoom")
        show(self.view3d, img)

    # ---- keys
    def keyPressEvent(self, e):
        key, mod = e.key(), e.modifiers()
        n = 10 if mod & QtCore.Qt.ShiftModifier else 1
        r = self.row()
        if self.edit and key not in (QtCore.Qt.Key_E, QtCore.Qt.Key_Escape, QtCore.Qt.Key_Return,
                                     QtCore.Qt.Key_Enter, QtCore.Qt.Key_Z):
            self.statusBar().showMessage("placing nodes: click in the cameras; E or Enter ends, Esc drops", 3000)
            return
        if key == QtCore.Qt.Key_Space:
            self.playing = not self.playing
            self.last_tick = time.time()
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
        elif QtCore.Qt.Key_1 <= key <= QtCore.Qt.Key_4:
            self.press(Q.DECISIONS[key - QtCore.Qt.Key_1])
        elif key == QtCore.Qt.Key_A:
            self.toggle_anchor()
        elif key == QtCore.Qt.Key_E:
            if self.edit:
                self.finish_edit()
            else:
                self.start_edit()
        elif key == QtCore.Qt.Key_Escape and self.edit:
            self.edit = None
            self.changed()
        elif key == QtCore.Qt.Key_X and not self.edit:
            self.drop_manual()
        elif key == QtCore.Qt.Key_BracketLeft:
            self.range = (min(int(self.pos), self.range[1]), self.range[1])
            self.changed()
        elif key == QtCore.Qt.Key_BracketRight:
            self.range = (self.range[0], max(int(self.pos), self.range[0]))
            self.changed()
        elif key == QtCore.Qt.Key_Backspace:
            self.range = (int(r.start), int(r.end))
            self.changed()
        elif key in (QtCore.Qt.Key_PageDown, QtCore.Qt.Key_Period):
            self.load(self.i + 1)
        elif key in (QtCore.Qt.Key_PageUp, QtCore.Qt.Key_Comma):
            self.load(self.i - 1)
        elif key == QtCore.Qt.Key_U:
            self.next_undecided()
        elif key == QtCore.Qt.Key_Z:
            self.zoom_on = not self.zoom_on
            self.render()
        elif key == QtCore.Qt.Key_S:
            if mod & QtCore.Qt.ShiftModifier:
                self.join_split()
            else:
                self.split_here()
        elif QtCore.Qt.Key_7 <= key <= QtCore.Qt.Key_9:
            self.toggle_track(key - QtCore.Qt.Key_7)
        else:
            super().keyPressEvent(e)

    def closeEvent(self, e):
        for v in self.d.videos:
            v.close()
        super().closeEvent(e)


GEOMETRY_HINT = ("Opens on the worst frame. Is the ringed fish's skeleton on the fish?<br>"
                 "<b>2</b> no: bridge it (the bridged skeleton is drawn at once, the tracked one thin and grey); "
                 "fit [ ] to the bad frames, <b>A</b> marks a right frame for the bridge to pass, <b>E</b> places "
                 "the nodes of a frame by hand (click in two cameras) | "
                 "<b>3</b> yes, a false alarm | <b>4</b> wrong for long or not visible | then <b>Enter</b> saves")
HINTS = {
    "discarded": ("You discarded this stretch in the ID-pass. Names are yours; magenta labels read "
                  "yours&gt;appearance (appearance votes per 0.25 s; plain label: appearance agrees or has no votes).<br>"
                  "Grey in the appear. row: no crop votes (crops are taken every 8 frames and only where the fish do "
                  "not overlap, so contacts have none).<br>"
                  "<b>1</b> switch to the appearance names, then judge the skeletons | "
                  "<b>2</b> short and simple motion: bridge the chosen fish | "
                  "<b>3</b> skeletons and names are right throughout: use as is (nothing changes) | "
                  "<b>4</b> keep discarded (long or tangled).<br>Lines: magenta = where appearance switches names "
                  "(moved to the jump or closest approach), white dashed = your ID-pass swap.<br>"
                  "Right in one part and wrong in another: "
                  "<b>S</b> splits at the current frame, then decide each half. One fish wrong only: "
                  "<b>7 8 9</b> choose the fish, then 2 or 4. Nothing is saved until <b>Enter</b>."),
    "appearance": ("Your ID-pass names and appearance disagree in frames you kept; magenta labels read "
                   "yours&gt;appearance.<br>"
                   "<b>1</b> switch to the appearance names | then <b>3</b> skeletons right / "
                   "<b>2</b> bridge the chosen fish | <b>4</b> cannot tell: discard | <b>Enter</b> saves"),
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
        n = len(Q.load_events(ev.parent))
        done = int(Q.load_events(ev.parent).event_id.isin(read_decisions(ev.parent).event_id).sum())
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
