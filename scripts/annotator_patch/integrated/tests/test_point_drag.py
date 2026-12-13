"""Dragging points with real mouse events, and display-only hiding.

The bug: a left press was routed by the single topmost item under the cursor.
The text labels lie above the points, so a press on a point could pan the
view instead, or move the point and the view together (28 of 81 drags from a
point's exact centre on contact1). Now a plain left press on or near a point
drags the nearest point and never the view.

argv: annotator.py seed.pkg.slp bundle_dir
"""
import copy
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ANNOTATOR = Path(sys.argv[1])
SEED = Path(sys.argv[2])
BUNDLE = Path(sys.argv[3])
sys.path.insert(0, str(BUNDLE))
sys.path.insert(0, str(ANNOTATOR.parent))

import numpy as np  # noqa: E402
import sleap_io as sio  # noqa: E402

import pyqt_multiview_annotator as A  # noqa: E402
from annotator_helpers import Calibration  # noqa: E402

labels = sio.load_slp(str(SEED))
A.set_node_names([n.name for n in labels.skeletons[0].nodes])
cal = Calibration(str(BUNDLE / "calibration"), backend="auto")
groups = A.build_groups(labels)
keys = A.filter_groups(groups, min_views=1)

QtCore, QtGui, QtWidgets = A._qt()
app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
win = A.MultiviewWindow(labels=labels, cal=cal, group_keys=keys, groups_src=groups,
                        medaka_data_dir=BUNDLE / "data" / "videos",
                        out_path=Path("unused.pkg.slp"))
win.window.resize(2400, 1300)
win.window.show()
win.window.activateWindow()
app.processEvents()

failures = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{('  - ' + detail) if detail else ''}")
    if not ok:
        failures.append(name)


def mouse(vp, et, pos, button, buttons, mods=QtCore.Qt.NoModifier):
    ev = QtGui.QMouseEvent(et, QtCore.QPointF(pos), QtCore.QPointF(vp.mapToGlobal(pos)),
                           button, buttons, mods)
    app.sendEvent(vp, ev)


def drag(view, start, step=QtCore.QPoint(8, 8), n=5):
    vp = win.panes[view].view.viewport()
    mouse(vp, QtCore.QEvent.MouseButtonPress, start, QtCore.Qt.LeftButton, QtCore.Qt.LeftButton)
    for k in range(1, n + 1):
        mouse(vp, QtCore.QEvent.MouseMove, start + step * k, QtCore.Qt.NoButton, QtCore.Qt.LeftButton)
        app.processEvents()
    mouse(vp, QtCore.QEvent.MouseButtonRelease, start + step * n, QtCore.Qt.LeftButton, QtCore.Qt.NoButton)
    app.processEvents()


def key(k, release=True):
    tgt = win.panes[A.VIEWS[0]].view
    app.sendEvent(tgt, QtGui.QKeyEvent(QtCore.QEvent.KeyPress, k, QtCore.Qt.NoModifier))
    if release:
        app.sendEvent(tgt, QtGui.QKeyEvent(QtCore.QEvent.KeyRelease, k, QtCore.Qt.NoModifier))


def data():
    return repr([[(fk.node(n).get(v), fk.node_visible(n).get(v, True))
                  for n in A.NODE_NAMES for v in A.VIEWS] for fk in win.cur_group.fish])


def points(view):
    return [(fi, n, fk.node(n)[view]) for fi, fk in enumerate(win.cur_group.fish)
            for n in A.NODE_NAMES if fk.node(n).get(view) is not None]


def nearest_other(view, fi, node, xy):
    """Screen distance from xy to the nearest *other* point in the view."""
    p0 = win.panes[view].view.mapFromScene(QtCore.QPointF(*xy))
    ds = [np.hypot(*(np.subtract(
        [win.panes[view].view.mapFromScene(QtCore.QPointF(*q)).x(),
         win.panes[view].view.mapFromScene(QtCore.QPointF(*q)).y()], [p0.x(), p0.y()])))
        for f2, n2, q in points(view) if (f2, n2) != (fi, node)]
    return min(ds) if ds else 1e9


print("1. a drag from on or near a point moves that point only, never the view")
tally = {"point": 0, "view panned": 0, "other point": 0, "nothing": 0}
wrong_amount, undo_bad, n_total = 0, 0, 0
moments = [i for i in range(min(len(keys), 6))]
for gi in moments:
    win.cur_idx = gi
    win._render_current()
    win.fit_zoom()
    app.processEvents()
    for view, pane in win.panes.items():
        vp = pane.view.viewport()
        for fi, node, xy in points(view):
            for off in (0, 3, 6, 10):
                if nearest_other(view, fi, node, xy) <= 2 * off + 2:
                    continue          # another point is as close: not this test
                base = pane.view.mapFromScene(QtCore.QPointF(*xy))
                if not vp.rect().contains(base):
                    continue
                st0, d0 = list(win._pane_view_state(view)), data()
                drag(view, base + QtCore.QPoint(off, 0))
                n_total += 1
                panned = np.hypot(*np.subtract(win._pane_view_state(view)[:2], st0[:2])) > 0.5
                new = win.cur_group.fish[fi].node(node).get(view)
                if panned:
                    tally["view panned"] += 1
                elif new != xy:
                    tally["point"] += 1
                    z = st0[2]
                    if abs(new[0] - xy[0] - 40 / z) + abs(new[1] - xy[1] - 40 / z) > 2.5:
                        wrong_amount += 1
                elif data() != d0:
                    tally["other point"] += 1
                else:
                    tally["nothing"] += 1
                if data() != d0:
                    win.undo()
                    undo_bad += data() != d0
                win._pane_state[view] = st0
                win._show_pane(view)
check("every drag moved its own point", tally["point"] == n_total and n_total > 0,
      f"{tally} of {n_total}")
check("the point followed the cursor", wrong_amount == 0, f"{wrong_amount} off")
check("Ctrl+Z restores every drag", undo_bad == 0, f"{undo_bad} not restored")

print("2. a drag far from every point pans the view")
view = A.VIEWS[0]
pane = win.panes[view]
vp = pane.view.viewport()
grid = [QtCore.QPoint(x, y) for x in range(40, vp.width() - 80, 60) for y in range(40, vp.height() - 80, 60)]
far = next((p for p in grid if all(
    np.hypot(pane.view.mapFromScene(QtCore.QPointF(*q)).x() - p.x(),
             pane.view.mapFromScene(QtCore.QPointF(*q)).y() - p.y()) > 80
    for _, _, q in points(view))), None)
st0, d0 = list(win._pane_view_state(view)), data()
drag(view, far)
check("view panned, no point moved",
      np.hypot(*np.subtract(win._pane_view_state(view)[:2], st0[:2])) > 5 and data() == d0)

print("3. while placing a new fish, a press next to a point does not grab it")
fi, node, xy = points(view)[0]
win.add_btn.setChecked(True)
d0 = data()
base = pane.view.mapFromScene(QtCore.QPointF(*xy)) + QtCore.QPoint(9, 0)
mouse(vp, QtCore.QEvent.MouseButtonPress, base, QtCore.Qt.LeftButton, QtCore.Qt.LeftButton)
mouse(vp, QtCore.QEvent.MouseButtonRelease, base, QtCore.Qt.LeftButton, QtCore.Qt.NoButton)
app.processEvents()
check("the click starts a new fish (mouth placed), no point moved",
      win.add_mode == "place_tail" and data() == d0, f"add_mode={win.add_mode}")
win.cancel_add()
win.add_btn.setChecked(False)

print("4. right-click on a point still toggles hidden / visible")
fi, node, xy = points(view)[0]
was = win.cur_group.fish[fi].node_visible(node).get(view, True)
base = pane.view.mapFromScene(QtCore.QPointF(*xy))
mouse(vp, QtCore.QEvent.MouseButtonPress, base, QtCore.Qt.RightButton, QtCore.Qt.RightButton)
mouse(vp, QtCore.QEvent.MouseButtonRelease, base, QtCore.Qt.RightButton, QtCore.Qt.NoButton)
app.processEvents()
now = win.cur_group.fish[fi].node_visible(node).get(view, True)
check("visibility toggled", now != was, f"{was} -> {now}")
win.undo()

print("5. Space and 1-9 hide markers, display only")
gi = next(i for i in range(len(keys))
          if (win.__setattr__("cur_idx", i), win._render_current(),
              len(win.cur_group.fish) >= 2)[-1])
app.processEvents()
d0 = data()


def visible():
    return {v: sum(it.isVisible() for it in p.keypoint_items) for v, p in win.panes.items()}


def count_without(k):
    saved = win.cur_group.fish
    f = copy.deepcopy(saved)
    for n in A.NODE_NAMES:
        for v in A.VIEWS:
            f[k].node(n)[v] = None
    win.cur_group.fish = f
    win._draw_keypoints()
    out = visible()
    win.cur_group.fish = saved
    win._draw_keypoints()
    return out


full = visible()
expect = count_without(1)
key(QtCore.Qt.Key_2)
check("2 hides exactly ID_2's markers in every view", visible() == expect, f"{visible()} vs {expect}")
win._draw_keypoints()
check("still hidden after a redraw", visible() == expect)
key(QtCore.Qt.Key_Space, release=False)
check("Space held hides every marker", all(n == 0 for n in visible().values()))
app.sendEvent(win.panes[A.VIEWS[0]].view,
              QtGui.QKeyEvent(QtCore.QEvent.KeyRelease, QtCore.Qt.Key_Space, QtCore.Qt.NoModifier))
check("Space released: back to ID_2 hidden", visible() == expect)
key(QtCore.Qt.Key_2)
check("2 again shows ID_2", visible() == full)
key(QtCore.Qt.Key_9)
check("9 with no ID_9 says so", "No ID_9" in win.status.currentMessage(), win.status.currentMessage())
key(QtCore.Qt.Key_1)
win.next_frame()
win.prev_frame()
check("the next moment (and coming back) shows every fish", visible() == full)
check("no annotation changed", data() == d0)
win.bump_zoom(3.0)
z_big = win._pane_view_state(A.VIEWS[0])[2]
key(QtCore.Qt.Key_0)
check("0 still fits the views", abs(win._pane_view_state(A.VIEWS[0])[2] - z_big) > 1e-6)

print(f"\n{len(failures)} failure(s)" + (f": {failures}" if failures else ""))
sys.exit(1 if failures else 0)
