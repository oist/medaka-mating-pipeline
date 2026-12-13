"""Zoom, Space-peek and quick-save fixes for the medaka 3-node multi-view annotator.

The original ``pyqt_multiview_annotator.py`` is left byte-for-byte unchanged.
This module imports it, replaces the zoom / pan behaviour, adds Space-to-peek,
and then calls the original ``main()``. Everything else - F, adding and
deleting instances, IDs, markers, toolbar, full save, resume - is the original's.

The three views zoom and pan independently.
   The original drives all three panes from one 3D focus through the
   calibration, so wheeling or dragging one view moves the other two (on
   contact1 the same fish slid by a median 4 px and up to 149 px per wheel
   step in the other views). Here each pane keeps its own 2D focus and zoom:
   wheel and drag change only that pane, the point under the cursor stays
   exactly under it, and a plain click no longer re-centres the views.
   ``=``/``-`` zoom every pane about its own centre, ``0`` fits each image,
   ``Ctrl+0`` fits each view to its own fish.

   The frame label's text length changes every moment; as a normal label it
   changes the toolbar's minimum width, the window resizes, the panes resize
   and every image shifts. Its width is fixed so moving between moments never
   resizes anything.

Built against the annotator release of 2026-12-08
(pyqt_multiview_annotator.py sha256 5942a692...), whose zoom, focus and save
code is identical to the 2026-12-07 release; its new F, per-view Swap ID and
Ctrl+Z are left as they are.

Display-only hiding: holding Space hides every marker; 1-9 hide / show the
markers of fish ID_1..ID_9 in all views (a hidden fish cannot be clicked).
Moving to another moment shows every fish again. No annotation changes.

Dragging a point: a left-drag starting on or within a few pixels of a point
moves the nearest point and never the view (the original could pan the
view instead when a text label lay over the point).

The module still holds code for ``G`` (unify IDs), per-view Swap ID and
lowest-free-ID, but ``apply`` does not install it, so those behave as the
original.

Quick save (Ctrl+S, autosave) keeps every frame on its own experiment.
   With sleap-io 0.7 the original quick save renumbers videos once every
   moment of one experiment has been visited, and every frame is then saved
   under another experiment's video. The patch saves direct references to
   the source videos instead. The full save (Ctrl+Shift+S) is unchanged.

Usage (with the annotator's own environment):

    <annotator>\\.venv\\Scripts\\python.exe contact_annotator_patch.py \\
        --annotator <annotator dir> -- <the original annotator arguments>
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np

PATCH_VERSION = "2026-12-09o"

ZOOM_MIN, ZOOM_MAX = 0.05, 8.0


def apply(A) -> None:
    """Install the zoom fix on module ``A`` (the imported annotator)."""
    W = A.MultiviewWindow
    if getattr(W, "_contact_patch_applied", False):
        return
    W._contact_patch_applied = True
    # Active: zoom/pan, the quick-save fix, display-only hiding (Space, 1-9)
    # and grabbing the point nearest the cursor. The other installers below
    # (G, per-view swap, lowest free ID) are switched off at the user's
    # request; everything else is the original's behaviour.
    _install_independent_views(A, W)
    _install_space_peek(A, W)
    _install_point_grab(A, W)
    _install_help(A, W)
    _install_quicksave_fix()


# ---------------------------------------------------------------------------
# a new fish takes the lowest free ID
# ---------------------------------------------------------------------------

def _install_reuse_empty_ids(A, W):
    """A newly added fish takes the lowest ID that has no points left.

    Deleting a fish clears its points but leaves its ID slot, and the original
    numbers every new fish after the last slot - so after deleting all three
    fish the next one is ID 4. Here the new fish is moved into the first empty
    slot instead (ID 1 after deleting everything). Only the slot changes; the
    points are the ones just clicked.
    """
    original_place_tail = W._place_tail

    def _place_tail(self, view, x, y):
        fish = self.cur_group.fish if self.cur_group is not None else []
        n0 = len(fish)
        empty = [i for i, fk in enumerate(fish)
                 if not any(fk.any_point_in_view(v) for v in A.VIEWS)]
        original_place_tail(self, view, x, y)
        fish = self.cur_group.fish if self.cur_group is not None else []
        if empty and len(fish) == n0 + 1:
            new = fish.pop()
            slot = empty[0]
            new.fish_id = slot
            fish[slot] = new
            self._draw_keypoints()
            self._update_status()
            self.status.showMessage(
                self.status.currentMessage().replace(f"ID_{n0 + 1}", f"ID_{slot + 1}"), 6000)

    W._place_tail = _place_tail


# ---------------------------------------------------------------------------
# G: unify IDs across views without touching any point (three-view matching)
# ---------------------------------------------------------------------------

MISS_PX = 60.0       # cost of a fish missing from one view in a matching
CHECK_PX = 30.0      # a matched fish whose three views disagree by more is flagged
MAX_ENUM = 5         # up to this many fish per view: exhaustive search


def _view_data(A, fk, view):
    return ({n: fk.node(n).get(view) for n in A.NODE_NAMES},
            {n: fk.node_visible(n).get(view, True) for n in A.NODE_NAMES})


def _put_view_data(A, fk, view, data):
    pos, vis = data
    for n in A.NODE_NAMES:
        fk.node(n)[view] = pos.get(n)
        fk.node_visible(n)[view] = vis.get(n, True)


def _ok(p):
    return p is not None and np.all(np.isfinite(np.asarray(p, float)))


def _triplet_cost(win, A, members):
    """How well instances (one per view, or None) are the same fish.

    All three present: each node seen in all three views is predicted in each
    view from the other two (the calibration's pairwise models, which also
    work at the surface and in the corners) and compared with where it was
    marked; the mean distance in pixels. Hidden nodes count, at their marked
    position. A view without the fish adds ``MISS_PX``.
    """
    present = {v: fk for v, fk in members.items() if fk is not None}
    n_missing = len(A.VIEWS) - len(present)
    if len(present) < 2:
        return n_missing * MISS_PX
    if len(present) == 2:
        (va, fa), (vb, fb) = present.items()
        ca, cb = win._fish_centroid_in_view(fa, va), win._fish_centroid_in_view(fb, vb)
        err = None if ca is None or cb is None else win._pair_reprojection_error(va, ca, vb, cb)
        err = float(err) / 2.0 if err is not None and np.isfinite(err) else MISS_PX
        return err + MISS_PX
    errs = []
    for node in A.NODE_NAMES:
        obs = {v: present[v].node(node).get(v) for v in A.VIEWS}
        if not all(_ok(o) for o in obs.values()):
            continue
        for c in A.VIEWS:
            q = dict(obs)
            q[c] = None
            p = A.predict_missing_view(win.cal, q).get(c)
            if _ok(p):
                errs.append(float(np.hypot(p[0] - obs[c][0], p[1] - obs[c][1])))
    if not errs:   # no node in all three views: use the mouth-tail centres
        obs = {v: win._fish_centroid_in_view(present[v], v) for v in A.VIEWS}
        if all(_ok(o) for o in obs.values()):
            for c in A.VIEWS:
                q = dict(obs)
                q[c] = None
                p = A.predict_missing_view(win.cal, q).get(c)
                if _ok(p):
                    errs.append(float(np.hypot(p[0] - obs[c][0], p[1] - obs[c][1])))
    return float(np.mean(errs)) if errs else 2 * MISS_PX


def _best_matching(win, A, ref):
    """Groups of instances (one per view) that are the same fish, ``ref`` first."""
    import itertools

    fish = win.cur_group.fish
    in_view = {v: [i for i, fk in enumerate(fish) if fk.any_point_in_view(v)] for v in A.VIEWS}
    n = max(len(x) for x in in_view.values())
    others = [v for v in A.VIEWS if v != ref]
    pad = {v: in_view[v] + [None] * (n - len(in_view[v])) for v in A.VIEWS}
    cache = {}

    def cost(r, a, b):
        key = (r, a, b)
        if key not in cache:
            members = {ref: None if r is None else fish[r],
                       others[0]: None if a is None else fish[a],
                       others[1]: None if b is None else fish[b]}
            cache[key] = _triplet_cost(win, A, members)
        return cache[key]

    if n <= MAX_ENUM:
        best = None
        for pa in set(itertools.permutations(pad[others[0]])):
            for pb in set(itertools.permutations(pad[others[1]])):
                total = sum(cost(r, a, b) for r, a, b in zip(pad[ref], pa, pb))
                if best is None or total < best[0]:
                    best = (total, list(zip(pad[ref], pa, pb)))
        groups = best[1]
    else:   # many instances: pair each other view to the reference separately
        from scipy.optimize import linear_sum_assignment
        groups = [[r, None, None] for r in pad[ref]]
        for k, v in enumerate(others):
            m = np.array([[cost(r, a, None) if k == 0 else cost(r, None, a) for a in pad[v]]
                          for r in pad[ref]])
            for i, j in zip(*linear_sum_assignment(m)):
                groups[i][k + 1] = pad[v][j]
        groups = [tuple(g) for g in groups]
    out = []
    for r, a, b in groups:
        if r is None and a is None and b is None:
            continue
        out.append(({ref: r, others[0]: a, others[1]: b}, cost(r, a, b)))
    return out, in_view


def _install_unify_ids(A, W):
    """``G``: make ID 1 the same fish in all three views - and nothing else.

    No point is added, deleted, moved or re-predicted; hidden flags are kept.
    All three views are matched at once: the grouping of instances (one per
    view) is chosen whose nodes agree best when each view is predicted from
    the other two. The view edited last keeps its IDs (otherwise the view
    with the most instances); in the other views the instances are only
    re-numbered to match. Empty ID slots left by deleted fish are dropped.
    """
    original_init = W.__init__

    def unify_ids(self):
        if self.cur_group is None:
            self.status.showMessage("G: no moment loaded.", 3000)
            return
        backup = copy.deepcopy(self.cur_group.fish)
        try:
            _unify_ids(self)
        except Exception as exc:  # noqa: BLE001 - never lose labels to a bug here
            self.cur_group.fish = backup
            self._draw_keypoints()
            self._update_status()
            self.status.showMessage(f"G failed, nothing was changed: {exc}", 12000)

    def _unify_ids(self):
        fish = self.cur_group.fish
        before = {v: sorted(repr(_view_data(A, fk, v)) for fk in fish if fk.any_point_in_view(v))
                  for v in A.VIEWS}
        in_view = {v: [i for i, fk in enumerate(fish) if fk.any_point_in_view(v)] for v in A.VIEWS}
        if not any(in_view.values()):
            self.status.showMessage("G: no instances in this moment.", 3000)
            return
        ref = (self.last_edited_view if self.last_edited_view in A.VIEWS
               and in_view[self.last_edited_view]
               else max(A.VIEWS, key=lambda v: (len(in_view[v]), -A.VIEWS.index(v))))
        groups, in_view = _best_matching(self, A, ref)

        # New slot per group: the reference instance's ID, else a free ID.
        ref_slots = {g[ref] for g, _ in groups if g[ref] is not None}
        free = [s for s in range(len(fish)) if s not in ref_slots]
        data = {(v, i): _view_data(A, fish[i], v) for v in A.VIEWS for i in in_view[v]}
        new = [A.FishKeypoints() for _ in fish]
        flagged = []
        order = sorted(groups, key=lambda gc: (gc[0][ref] is None,
                                               gc[0][ref] if gc[0][ref] is not None else 0))
        for g, c in order:
            if g[ref] is not None:
                slot = g[ref]
            else:
                if not free:
                    new.append(A.FishKeypoints())
                    free.append(len(new) - 1)
                slot = free.pop(0)
            for v in A.VIEWS:
                if g[v] is not None:
                    _put_view_data(A, new[slot], v, data[(v, g[v])])
            if sum(g[v] is not None for v in A.VIEWS) == 3 and c > CHECK_PX:
                flagged.append((slot, c))
        kept = [fk for fk in new if any(fk.any_point_in_view(v) for v in A.VIEWS)]
        n_dropped = len(new) - len(kept)
        slot_to_id = {}
        k = 0
        for s, fk in enumerate(new):
            if any(fk.any_point_in_view(v) for v in A.VIEWS):
                slot_to_id[s] = k + 1
                fk.fish_id = k
                k += 1
        after = {v: sorted(repr(_view_data(A, fk, v)) for fk in kept if fk.any_point_in_view(v))
                 for v in A.VIEWS}
        if after != before:  # never expected; refuse to leave a changed label set
            raise RuntimeError("G changed point data; this is a bug in the patch")
        renum = sum(1 for v in A.VIEWS if v != ref for i in in_view[v]
                    if repr(_view_data(A, fish[i], v)) != repr(_view_data(A, new[i], v))
                    if i < len(new))
        self.cur_group.fish = kept
        self._draw_keypoints()
        self._update_status()
        msg = (f"G (IDs only, no point changed): IDs of {ref} kept, other views matched to it"
               + (f"; {renum} instance(s) renumbered" if renum else "; nothing to change"))
        if flagged:
            msg += "; CHECK " + ", ".join(f"ID_{slot_to_id[s]} ({c:.0f} px)" for s, c in flagged)
        lonely = [slot_to_id[s] for s, fk in enumerate(new) if s in slot_to_id
                  and sum(fk.any_point_in_view(v) for v in A.VIEWS) < 3]
        if lonely:
            msg += "; not in all 3 views: " + ", ".join(f"ID_{i}" for i in lonely)
        if n_dropped:
            msg += f"; removed {n_dropped} empty ID slot(s)"
        self.status.showMessage(msg, 15000)

    def __init__(self, *args, **kwargs):
        QtCore, QtGui, QtWidgets = A._qt()
        original_init(self, *args, **kwargs)
        win = self

        class _GKey(QtCore.QObject):
            def eventFilter(self, _obj, ev):
                if ev.type() != QtCore.QEvent.KeyPress or ev.key() != QtCore.Qt.Key_G:
                    return False
                if ev.modifiers() != QtCore.Qt.NoModifier or not win.window.isActiveWindow():
                    return False
                if not ev.isAutoRepeat():
                    win.unify_ids()
                return True

        self._g_key_filter = _GKey()
        QtWidgets.QApplication.instance().installEventFilter(self._g_key_filter)

    W.unify_ids = unify_ids
    W.__init__ = __init__


# ---------------------------------------------------------------------------
# Swap ID: this view only, or all views
# ---------------------------------------------------------------------------

def _install_view_swap(A, W):
    """Ctrl + right-click > Swap ID offers "this view only" next to "all 3 views".

    The original swap always exchanges the two fish in all three views, so it
    cannot fix a view whose IDs disagree with the others: the others swap too.
    """

    def _on_keypoint_request_swap(self, view, fish_idx):
        if self.cur_group is None:
            return
        QtCore, QtGui, QtWidgets = A._qt()
        fish = self.cur_group.fish
        others = [i for i in range(len(fish)) if i != fish_idx]
        if not others:
            self.status.showMessage("No other fish to swap with.", 3000)
            return
        dlg = QtWidgets.QDialog(self.window)
        dlg.setWindowTitle(f"Swap ID_{fish_idx + 1} with...")
        lay = QtWidgets.QVBoxLayout(dlg)
        lay.addWidget(QtWidgets.QLabel(
            f"Swap <b>ID_{fish_idx + 1}</b> with which fish?<br>"
            f"<b>{view} only</b> fixes this view; <b>all 3 views</b> is the original swap."))
        result = {}
        for o in others:
            color = self._color_for(o)
            row = QtWidgets.QHBoxLayout()
            for scope, text in (("view", f"ID_{o + 1}: {view} only"), ("all", f"ID_{o + 1}: all 3 views")):
                b = QtWidgets.QPushButton(text)
                b.setStyleSheet(f"QPushButton {{ background-color: rgb({color[0]},{color[1]},{color[2]}); "
                                f"color: white; font-weight: bold; padding: 6px 12px; }}")

                def pick(_c=False, o=o, scope=scope):
                    result["o"], result["scope"] = o, scope
                    dlg.accept()
                b.clicked.connect(pick)
                row.addWidget(b)
            lay.addLayout(row)
        cancel = QtWidgets.QPushButton("Cancel")
        cancel.clicked.connect(dlg.reject)
        lay.addWidget(cancel)
        if dlg.exec_() != QtWidgets.QDialog.Accepted or "o" not in result:
            return
        a, b = fish[fish_idx], fish[result["o"]]
        if result["scope"] == "view":
            da, db = _view_data(A, a, view), _view_data(A, b, view)
            _put_view_data(A, a, view, db)
            _put_view_data(A, b, view, da)
            msg = f"Swapped ID_{fish_idx + 1} <-> ID_{result['o'] + 1} in {view} only."
        else:
            a.pos, b.pos = b.pos, a.pos
            a.vis, b.vis = b.vis, a.vis
            msg = f"Swapped ID_{fish_idx + 1} <-> ID_{result['o'] + 1} across all views."
        self._draw_keypoints()
        self._update_status()
        self.status.showMessage(msg, 5000)

    W._on_keypoint_request_swap = _on_keypoint_request_swap


# ---------------------------------------------------------------------------
# hold Space to hide the markers
# ---------------------------------------------------------------------------

def _apply_peek(win) -> None:
    """Show or hide the drawn markers: all of them while Space is held,
    otherwise only those of the fish switched off with the number keys."""
    peek = getattr(win, "_space_peek", False)
    off = getattr(win, "_display_off", set())
    for pane in win.panes.values():
        owner = getattr(pane, "_item_fish", {})
        for item in pane.keypoint_items:
            item.setVisible(not peek and owner.get(id(item)) not in off)


def _install_space_peek(A, W) -> None:
    """Display only - nothing about the annotation changes.

    Space held: every marker is hidden; release shows them again.
    1-9: hide / show the markers of fish ID_1..ID_9 (halo, arrow, points,
    labels) in all three views. A hidden fish cannot be clicked or dragged,
    so the markers under it can be. Moving to another moment shows every
    fish again.
    """
    original_init = W.__init__
    original_draw = W._draw_keypoints
    original_render = W._render_current
    tracked = ("add_halo", "add_arrow", "add_draggable_keypoint")

    def _draw_keypoints(self):
        # Record which fish each marker item belongs to while the original
        # draws. The original picks a fish's colour before drawing that
        # fish's halos, arrow and points, so the colour call marks the start
        # of each fish; the pending white mouth marker is not tracked.
        current = {"fish": None}
        orig_color = self._color_for

        def color_for(fish_idx, *a, **k):
            current["fish"] = fish_idx
            return orig_color(fish_idx, *a, **k)

        saved = []
        for pane in self.panes.values():
            pane._item_fish = {}
            for name in tracked:
                fn = getattr(pane, name, None)
                if fn is None:
                    continue

                def wrapper(*a, _fn=fn, _pane=pane, **k):
                    n0 = len(_pane.keypoint_items)
                    out = _fn(*a, **k)
                    fish = k.get("fish_idx", current["fish"])
                    for item in _pane.keypoint_items[n0:]:
                        _pane._item_fish[id(item)] = fish
                    return out

                saved.append((pane, name))
                setattr(pane, name, wrapper)
        self._color_for = color_for
        try:
            original_draw(self)
        finally:
            del self._color_for
            for pane, name in saved:
                delattr(pane, name)
        _apply_peek(self)

    def _render_current(self):
        if getattr(self, "_display_moment", None) != self.cur_idx:
            self._display_off = set()
            self._display_moment = self.cur_idx
        return original_render(self)

    def toggle_fish_display(self, fish_idx):
        if self.cur_group is None or fish_idx >= len(self.cur_group.fish):
            self.status.showMessage(f"No ID_{fish_idx + 1} on this moment.", 2500)
            return
        off = self._display_off
        off.symmetric_difference_update({fish_idx})
        _apply_peek(self)
        hidden = ", ".join(f"ID_{i + 1}" for i in sorted(off))
        self.status.showMessage(
            (f"Hidden (display only): {hidden}. Press the number again to show."
             if off else "All fish shown."), 4000)

    def __init__(self, *args, **kwargs):
        QtCore, QtGui, QtWidgets = A._qt()
        self._space_peek = False
        self._display_off = set()
        original_init(self, *args, **kwargs)
        win = self
        digits = {getattr(QtCore.Qt, f"Key_{d}"): d - 1 for d in range(1, 10)}

        class _DisplayKeys(QtCore.QObject):
            def eventFilter(self, _obj, ev):
                et = ev.type()
                if et not in (QtCore.QEvent.KeyPress, QtCore.QEvent.KeyRelease):
                    return False
                if not win.window.isActiveWindow():
                    return False
                key, mods = ev.key(), ev.modifiers()
                if mods not in (QtCore.Qt.NoModifier, QtCore.Qt.KeypadModifier):
                    return False
                focus = QtWidgets.QApplication.focusWidget()
                if isinstance(focus, (QtWidgets.QLineEdit, QtWidgets.QAbstractSpinBox,
                                      QtWidgets.QTextEdit, QtWidgets.QComboBox)):
                    return False
                if key == QtCore.Qt.Key_Space and mods == QtCore.Qt.NoModifier:
                    if not ev.isAutoRepeat():
                        win._space_peek = et == QtCore.QEvent.KeyPress
                        _apply_peek(win)
                    return True
                if key in digits:
                    if et == QtCore.QEvent.KeyPress and not ev.isAutoRepeat():
                        win.toggle_fish_display(digits[key])
                    return True
                return False

        self._space_key_filter = _DisplayKeys()
        QtWidgets.QApplication.instance().installEventFilter(self._space_key_filter)

    W.__init__ = __init__
    W._draw_keypoints = _draw_keypoints
    W._render_current = _render_current
    W.toggle_fish_display = toggle_fish_display


# ---------------------------------------------------------------------------
# quick save keeps every frame on its own experiment
# ---------------------------------------------------------------------------

def _reference_source_videos(sio, labels):
    """Same labels, with every embedded seed video replaced by its source video.

    sleap-io 0.7 writes each labelled frame's video number from the embedded
    dataset name it was read from ("video15/video" -> 15), but writes the video
    list in the order of ``labels.videos``. The annotator's quick save orders
    that list by first use, and visited moments go last, so as soon as every
    moment of one experiment has been visited the two numberings disagree and
    every frame is saved under the wrong experiment (resume then shows the
    seed again plus a second set of moments with grey images). Referencing
    the source videos directly - what a non-embedded save stores anyway -
    leaves sleap-io nothing to renumber. The labels themselves are untouched.
    """
    swap = {}
    for v in labels.videos:
        src = getattr(v, "source_video", None)
        swap[id(v)] = src if src is not None else v

    def vid(v):
        return swap.get(id(v), v)

    lfs = [sio.LabeledFrame(video=vid(lf.video), frame_idx=lf.frame_idx,
                            instances=list(lf.instances)) for lf in labels.labeled_frames]
    sugg = [sio.SuggestionFrame(video=vid(s.video), frame_idx=s.frame_idx)
            for s in labels.suggestions]
    used = {id(lf.video) for lf in lfs} | {id(s.video) for s in sugg}
    videos = [v for v in {id(v): v for v in [vid(v) for v in labels.videos]
                          + [lf.video for lf in lfs]}.values() if id(v) in used]
    return sio.Labels(skeletons=labels.skeletons, videos=videos, labeled_frames=lfs,
                      suggestions=sugg, tracks=labels.tracks,
                      provenance=dict(labels.provenance))


PATCH_HELP = (
    "<h3>Contact patch {version} &mdash; keys</h3>"
    "<b>Zoom / pan, each view on its own</b>: the wheel zooms only the "
    "view under the cursor, about the cursor; dragging the background pans "
    "only that view; a click no longer moves the views. <kbd>=</kbd>/"
    "<kbd>-</kbd> zoom every view, <kbd>0</kbd> fits each image, "
    "<kbd>Ctrl+0</kbd> fits each view to its fish.<br>"
    "<b>Drag a point</b>: press on a point, or within a few pixels of it, "
    "and drag: the nearest point moves, the view does not (even under a "
    "text label). Not while placing a new fish. <kbd>Ctrl+Z</kbd> undoes "
    "it.<br>"
    "<b>Hold <kbd>Space</kbd></b>: hide every marker; release to show "
    "them again.<br>"
    "<b><kbd>1</kbd>&ndash;<kbd>9</kbd></b>: hide / show fish ID_1&ndash;ID_9 "
    "in all three views. A hidden fish cannot be clicked, so the fish under "
    "it can. The next moment shows every fish again.<br>"
    "Space and 1&ndash;9 change the display only, never the annotation.<br>"
    "<b><kbd>Ctrl+S</kbd> quick save</b>: fixed so every frame stays on its "
    "own experiment. <kbd>Ctrl+Shift+S</kbd> (full save, the file to send "
    "back) is unchanged.<br><br>"
    "<h3>Original annotator</h3>"
)

PATCH_FOCUS_HELP = (
    "<b>Views</b>: each view zooms and pans on its own (contact patch, "
    "see above).<br><br>"
)


def _install_help(A, W) -> None:
    """Put the patch's keys at the top of the original Help panel and replace
    its synced-focus paragraph, which no longer describes what happens."""
    import re

    original = W._add_help_dock

    def _add_help_dock(self):
        original(self)
        QtCore, QtGui, QtWidgets = A._qt()
        for dock in self.window.findChildren(QtWidgets.QDockWidget):
            label = dock.widget()
            if dock.windowTitle() != "Help" or not isinstance(label, QtWidgets.QLabel):
                continue
            text = label.text()
            text = re.sub(r"<b>Synced focus</b>.*?<br><br>", PATCH_FOCUS_HELP, text,
                          count=1, flags=re.S)
            text = text.replace("<h3>Multi-view annotator</h3>", "", 1)
            label.setText(PATCH_HELP.format(version=PATCH_VERSION) + text)
            label.setTextFormat(QtCore.Qt.RichText)
            # The help is now longer than the window: let it scroll.
            scroll = QtWidgets.QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
            scroll.setWidget(label)
            # Same width as the original panel (its label had a 280 px
            # minimum) plus the vertical scroll bar.
            scroll.setMinimumWidth(label.minimumWidth()
                                   + scroll.verticalScrollBar().sizeHint().width() + 4)
            dock.setWidget(scroll)

    W._add_help_dock = _add_help_dock


GRAB_PX = 12.0      # a press this close (screen px) to a point drags that point


def _install_point_grab(A, W) -> None:
    """A left-drag that starts on or near a point drags that point, never the view.

    The original decides "point or background" from the single topmost item
    under the cursor. The text labels (``ID_1``, ``pectoral``, ``(hidden)``)
    sit above the points, so a press on a point under a label pans the view;
    Qt meanwhile still hands the press to the point underneath, so the point
    and the view can both move. Measured on contact1 moments 1-3: pressing the
    exact centre of a point panned the view in 28 of 81 drags.

    Here a left press without modifiers first looks for the nearest visible
    point within its own radius on screen (at least ``GRAB_PX``). If there is
    one, the press, moves and release are handled here and only move that
    point, through the original's own drag callbacks (so Ctrl+Z and the halo
    refresh work as before). Otherwise the original handles the press. While
    a new fish is being placed (place_mouth / place_tail / place_node) nothing
    changes, so a point can still be placed right next to another fish.
    """
    original_init = W.__init__

    def __init__(self, *args, **kwargs):
        QtCore, QtGui, QtWidgets = A._qt()
        original_init(self, *args, **kwargs)
        win = self
        movable = QtWidgets.QGraphicsItem.ItemIsMovable

        def nearest_point(pane, pos):
            best, best_d = None, None
            for item in pane.keypoint_items:
                if not hasattr(item, "_fish_idx") or not item.isVisible():
                    continue
                if not (item.flags() & movable):
                    continue
                c = pane.view.mapFromScene(item.scenePos())
                d = float(np.hypot(c.x() - pos.x(), c.y() - pos.y()))
                r = item.mapToScene(item.boundingRect()).boundingRect().width() / 2.0
                r_screen = r * pane.view.transform().m11()
                if d <= max(GRAB_PX, r_screen + 4.0) and (best_d is None or d < best_d):
                    best, best_d = item, d
            return best

        class _Grab(QtCore.QObject):
            def __init__(self, pane):
                super().__init__()
                self.pane = pane
                self.item = None
                self.offset = None
                self.moved = False

            def eventFilter(self, _obj, ev):
                et = ev.type()
                pane = self.pane
                if et == QtCore.QEvent.MouseButtonPress:
                    if (ev.button() != QtCore.Qt.LeftButton
                            or ev.modifiers() != QtCore.Qt.NoModifier
                            or win.add_mode in ("place_mouth", "place_tail", "place_node")):
                        return False
                    item = nearest_point(pane, ev.pos())
                    if item is None:
                        return False
                    self.item = item
                    self.offset = item.scenePos() - pane.view.mapToScene(ev.pos())
                    self.moved = False
                    return True
                if self.item is None:
                    return False
                if et == QtCore.QEvent.MouseMove:
                    if ev.buttons() & QtCore.Qt.LeftButton:
                        item = self.item
                        item._dragging = True
                        self.moved = True
                        item.setPos(pane.view.mapToScene(ev.pos()) + self.offset)
                    return True
                if et == QtCore.QEvent.MouseButtonRelease and ev.button() == QtCore.Qt.LeftButton:
                    item, self.item = self.item, None
                    if self.moved:
                        item._dragging = False
                        item._on_release(item._view_name, item._fish_idx, item._node)
                    return True
                return False

        self._point_grab_filters = []
        for pane in self.panes.values():
            f = _Grab(pane)
            pane.view.viewport().installEventFilter(f)   # runs before the original's
            self._point_grab_filters.append(f)

    W.__init__ = __init__


def _install_quicksave_fix() -> None:
    """Only non-embedded saves (Ctrl+S, autosave) are changed; Ctrl+Shift+S is not."""
    import sleap_io as sio

    if getattr(sio, "_contact_patch_save", False):
        return
    original_save = sio.save_slp

    def save_slp(labels, filename, embed=False, *args, **kwargs):
        if not embed:
            labels = _reference_source_videos(sio, labels)
        return original_save(labels, filename, embed, *args, **kwargs)

    sio.save_slp = save_slp
    sio._contact_patch_save = True


def _state(win, view) -> List[float]:
    """[focus_x, focus_y, zoom] of one pane, in image pixels / screen px per image px."""
    st = win._pane_state.get(view)
    if st is None:
        wh = win.panes[view].image_wh or (1200, 1200)
        st = [wh[0] / 2.0, wh[1] / 2.0, float(win.zoom)]
        win._pane_state[view] = st
    return st


def _show(win, view) -> None:
    fx, fy, z = _state(win, view)
    wh = win.panes[view].image_wh or (1200, 1200)
    # Keep the focus within one image of the frame so the picture cannot be
    # thrown off screen.
    fx = float(np.clip(fx, -0.5 * wh[0], 1.5 * wh[0]))
    fy = float(np.clip(fy, -0.5 * wh[1], 1.5 * wh[1]))
    win._pane_state[view][:2] = [fx, fy]
    win.panes[view].set_focus((fx, fy), z)


def _fit_box(win, view, pts, margin=1.25) -> None:
    pane = win.panes[view]
    vp = pane.view.viewport()
    wh = pane.image_wh or (1200, 1200)
    if pts:
        arr = np.asarray(pts, float)
        lo, hi = arr.min(axis=0), arr.max(axis=0)
        span = np.maximum(hi - lo, 60.0) * margin
        centre = (lo + hi) / 2.0
    else:
        span = np.asarray(wh, float) * 1.03
        centre = np.asarray(wh, float) / 2.0
    z = min(vp.width() / span[0], vp.height() / span[1])
    win._pane_state[view] = [float(centre[0]), float(centre[1]),
                             float(np.clip(z, ZOOM_MIN, ZOOM_MAX))]
    _show(win, view)


def _install_independent_views(A, W) -> None:
    """Each pane zooms and pans on its own, in plain 2D image coordinates."""
    original_click = W.on_pane_click
    original_init = W.__init__

    def __init__(self, *args, **kwargs):
        QtCore, QtGui, QtWidgets = A._qt()
        original_init(self, *args, **kwargs)
        self.window.setWindowTitle(
            self.window.windowTitle() + f"  [contact patch {PATCH_VERSION}]")
        fl = self.frame_label
        fl.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Preferred)
        fl.setFixedWidth(fl.fontMetrics().horizontalAdvance(
            "[150/150] 20251231_XX_9_9_FCMC @ frame 9999999") + 8)

    def _sync_views(self):
        if not hasattr(self, "_pane_state"):
            self._pane_state = {}
        for view in self.panes:
            _show(self, view)

    def on_pane_wheel(self, view, x_cursor, y_cursor, delta_y):
        if delta_y == 0:
            return
        factor = 1.0 + 0.0015 * abs(delta_y)
        if delta_y < 0:
            factor = 1.0 / factor
        fx, fy, z = _state(self, view)
        new_z = float(np.clip(z * factor, ZOOM_MIN, ZOOM_MAX))
        if abs(new_z - z) < 1e-9:
            return
        r = z / new_z
        self._pane_state[view] = [r * fx + (1 - r) * x_cursor,
                                  r * fy + (1 - r) * y_cursor, new_z]
        self.zoom = new_z
        _show(self, view)
        self._update_status()

    def on_pane_pan(self, view, dx_px, dy_px):
        fx, fy, z = _state(self, view)
        self._pane_state[view] = [fx - dx_px / z, fy - dy_px / z, z]
        _show(self, view)

    def on_pane_click(self, view, x_img, y_img):
        # Adding / placing points is the original's. Only the original's
        # click-to-recentre (which moved all three views) is dropped.
        if self.add_mode in ("place_mouth", "place_tail", "place_node"):
            return original_click(self, view, x_img, y_img)

    def bump_zoom(self, factor):
        for view in self.panes:
            st = _state(self, view)
            st[2] = float(np.clip(st[2] * factor, ZOOM_MIN, ZOOM_MAX))
            _show(self, view)
        self._update_status()

    def fit_zoom(self):
        for view in self.panes:
            _fit_box(self, view, [])
        self._update_status()

    def fit_instances(self):
        if self.cur_group is None:
            return
        for view in self.panes:
            pts = []
            for fk in self.cur_group.fish:
                for node in A.NODE_NAMES:
                    xy = fk.node(node).get(view)
                    if xy is not None and np.all(np.isfinite(xy)):
                        pts.append((float(xy[0]), float(xy[1])))
            _fit_box(self, view, pts)
        self._update_status()

    W.__init__ = __init__
    W._sync_views = _sync_views
    W.on_pane_wheel = on_pane_wheel
    W.on_pane_pan = on_pane_pan
    W.on_pane_click = on_pane_click
    W.bump_zoom = bump_zoom
    W.fit_zoom = fit_zoom
    W.fit_instances = fit_instances


def main(argv: Optional[List[str]] = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    rest: List[str] = []
    if "--" in argv:
        cut = argv.index("--")
        argv, rest = argv[:cut], argv[cut + 1:]
    ap = argparse.ArgumentParser(description="Run the annotator with the zoom-only patch.")
    ap.add_argument("--annotator", type=Path, required=True,
                    help="Folder holding pyqt_multiview_annotator.py")
    args = ap.parse_args(argv)
    folder = args.annotator.resolve()
    if not (folder / "pyqt_multiview_annotator.py").exists():
        ap.error(f"pyqt_multiview_annotator.py not found in {folder}")
    sys.path.insert(0, str(folder))
    import pyqt_multiview_annotator as A  # noqa: E402

    apply(A)
    print(f"contact patch {PATCH_VERSION} applied (independent zoom/pan, safe quick save, Space / 1-9 hide markers, drag grabs the nearest point; everything else original)")
    A.main(rest)


if __name__ == "__main__":
    main()
