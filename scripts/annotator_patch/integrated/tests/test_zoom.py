"""Per-view zoom and pan for the multi-view annotator.

Each pane keeps its own [focus_x, focus_y, zoom] (``win._pane_state``). Until
2026-12-09 all three panes followed one calibration-projected ``focus_xyz``,
so wheeling or dragging one view moved the other two; this test pins down
that they no longer do, and keeps the original zoom-to-cursor, pan and
centring checks (the scene-rect bug they were written for still applies).

drift = how far the image point under the cursor moves when the wheel turns.
        0 is correct. 1-2 px is integer rounding in mapFromScene.

argv: annotator.py seed.pkg.slp bundle_dir
"""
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

TOLERANCE_PX = 2.5
STILL_PX = 0.5          # "did not move at all"

labels = sio.load_slp(str(SEED))
if hasattr(A, "set_node_names"):
    A.set_node_names([n.name for n in labels.skeletons[0].nodes])
cal = Calibration(str(BUNDLE / "calibration"), backend="auto")
groups = A.build_groups(labels)
keys = A.filter_groups(groups, min_views=1)

QtCore, QtGui, QtWidgets = A._qt()
app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
win = A.MultiviewWindow(labels=labels, cal=cal, group_keys=keys, groups_src=groups,
                        medaka_data_dir=BUNDLE / "data" / "videos",
                        out_path=Path("unused.pkg.slp"))
win.window.resize(1500, 620)
win.window.show()
app.processEvents()

failures = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{('  - ' + detail) if detail else ''}")
    if not ok:
        failures.append(name)


def set_state(view, fx, fy, z):
    win._pane_state[view] = [float(fx), float(fy), float(z)]
    win._show_pane(view)


def screen(view, xy):
    p = win.panes[view].view.mapFromScene(QtCore.QPointF(float(xy[0]), float(xy[1])))
    return np.array([p.x(), p.y()], dtype=float)


ZOOMS = (0.08, 0.15, 0.25, 0.40, 0.50, 0.55, 0.70, 0.90, 1.20, 2.00, 4.00)
IMAGE_POINTS = ((120, 120), (1080, 150), (300, 1020), (1050, 1050), (600, 600))
REF = (500.0, 600.0)

print("1. wheel zoom keeps the image point under the cursor, all views/zooms")
worst, worst_where = 0.0, None
for view in A.VIEWS:
    pane = win.panes[view]
    for z0 in ZOOMS:
        for direction in (120, -120):
            for img_pt in IMAGE_POINTS:
                set_state(view, 600, 600, z0)
                app.processEvents()
                before = screen(view, img_pt)
                vp = pane.view.viewport()
                if not (0 <= before[0] <= vp.width() and 0 <= before[1] <= vp.height()):
                    continue
                win.on_pane_wheel(view, float(img_pt[0]), float(img_pt[1]), direction)
                app.processEvents()
                drift = float(np.linalg.norm(screen(view, img_pt) - before))
                if drift > worst:
                    worst, worst_where = drift, f"{view} zoom={z0} d={direction} pt={img_pt}"
check(f"worst drift <= {TOLERANCE_PX} px", worst <= TOLERANCE_PX,
      f"worst {worst:.2f} px at {worst_where}")

print("2. zooming or panning one view leaves the other two where they were")
worst_other = 0.0
for gi in (0, len(keys) // 2, len(keys) - 1):
    win.cur_idx = gi
    win._render_current()
    win.fit_instances()
    app.processEvents()
    for view in A.VIEWS:
        for d in (120, 240, -120, -360):
            before = {v: screen(v, REF) for v in A.VIEWS}
            win.on_pane_wheel(view, 637.0, 579.0, d)
            app.processEvents()
            for v in A.VIEWS:
                if v != view:
                    worst_other = max(worst_other, float(np.linalg.norm(screen(v, REF) - before[v])))
        before = {v: screen(v, REF) for v in A.VIEWS}
        win.on_pane_pan(view, 30.0, -20.0)
        app.processEvents()
        for v in A.VIEWS:
            if v != view:
                worst_other = max(worst_other, float(np.linalg.norm(screen(v, REF) - before[v])))
check(f"other views move <= {STILL_PX} px", worst_other <= STILL_PX, f"worst {worst_other:.2f} px")

print("3. focus stays finite and near the image, even over the grey margin")
ok, bad = True, None
for view in A.VIEWS:
    for z0 in (0.05, 0.08, 0.20, 1.0, 8.0):
        for pt in ((-9000.0, -9000.0), (20000.0, 20000.0), (-50.0, 600.0), (5000.0, -5000.0)):
            set_state(view, 600, 600, z0)
            for _ in range(5):
                win.on_pane_wheel(view, pt[0], pt[1], 120)
            st = win._pane_state[view]
            wh = win.panes[view].image_wh or (1200, 1200)
            if not (np.isfinite(st).all() and -0.5 * wh[0] <= st[0] <= 1.5 * wh[0]
                    and -0.5 * wh[1] <= st[1] <= 1.5 * wh[1]
                    and A.ZOOM_MIN <= st[2] <= A.ZOOM_MAX):
                ok, bad = False, (view, z0, pt, list(st))
check("finite, within one image of the frame, zoom within limits", ok, str(bad or ""))

print("4. back_project_view_click always returns a finite focus (kept helper)")
start = np.array([100.0, 100.0, 100.0])
ok = True
for view in A.VIEWS:
    for target in ((np.nan, 5.0), (np.inf, 1.0), (1e12, -1e12), (600.0, 600.0)):
        out = A.back_project_view_click(cal, view, target, start)
        if not np.isfinite(out).all():
            ok = False
check("finite for nan/inf/huge targets", ok)
out = A.back_project_view_click(cal, "top_cam", (np.nan, 5.0), start)
check("nan target leaves the focus untouched", np.allclose(out, start), str(out))

print("5. drag-to-pan moves the image by exactly the drag delta")
worst_pan = 0.0
for view in A.VIEWS:
    for z0 in (0.10, 0.25, 0.50, 0.80, 1.50, 3.0):
        set_state(view, 600, 600, z0)
        app.processEvents()
        before = screen(view, (600.0, 600.0))
        win.on_pane_pan(view, 40.0, 25.0)
        app.processEvents()
        after = screen(view, (600.0, 600.0))
        worst_pan = max(worst_pan, float(np.hypot(after[0] - before[0] - 40.0,
                                                  after[1] - before[1] - 25.0)))
check(f"worst pan error <= {TOLERANCE_PX} px", worst_pan <= TOLERANCE_PX,
      f"worst {worst_pan:.2f} px")

print("6. the focus really does sit at the pane centre (centerOn not clamped)")
worst_centre = 0.0
for view in A.VIEWS:
    vp = win.panes[view].view.viewport()
    for z0 in (0.08, 0.25, 0.50, 0.90, 2.0):
        set_state(view, 150.0, 1050.0, z0)        # deliberately off-centre
        app.processEvents()
        at = screen(view, (150.0, 1050.0))
        worst_centre = max(worst_centre, float(np.hypot(at[0] - vp.width() / 2.0,
                                                        at[1] - vp.height() / 2.0)))
check("focus lands at the pane centre at every zoom", worst_centre <= TOLERANCE_PX,
      f"worst {worst_centre:.2f} px off centre")

print("7. a plain click (not adding) moves no view")
win.cancel_add()
before = {v: screen(v, REF) for v in A.VIEWS}
for view in A.VIEWS:
    win.on_pane_click(view, 100.0, 100.0)
app.processEvents()
moved = max(float(np.linalg.norm(screen(v, REF) - before[v])) for v in A.VIEWS)
check("no view moves", moved <= STILL_PX, f"{moved:.2f} px")

print("8. =/- zoom every view; 0 fits each image; Ctrl+0 fits each view's fish")
z_before = {v: win._pane_view_state(v)[2] for v in A.VIEWS}
win.bump_zoom(1.25)
check("= zooms every view by 1.25", all(
    abs(win._pane_view_state(v)[2] - min(z_before[v] * 1.25, A.ZOOM_MAX)) < 1e-6 for v in A.VIEWS))
win.fit_zoom()
app.processEvents()
ok = True
for v in A.VIEWS:
    vp = win.panes[v].view.viewport()
    wh = win.panes[v].image_wh or (1200, 1200)
    tl, br = screen(v, (0, 0)), screen(v, wh)
    if tl[0] < -1 or tl[1] < -1 or br[0] > vp.width() + 1 or br[1] > vp.height() + 1:
        ok = False
check("0: each whole image is on screen", ok)
gi = next((i for i in range(len(keys))
           if (win.__setattr__("cur_idx", i), win._render_current(),
               any(fk.any_point_in_view(v) for fk in win.cur_group.fish for v in A.VIEWS))[-1]),
          None)
win.fit_instances()
app.processEvents()
ok, bad = True, None
for v in A.VIEWS:
    vp = win.panes[v].view.viewport()
    for fk in win.cur_group.fish:
        for node in A.NODE_NAMES:
            xy = fk.node(node).get(v)
            if xy is None:
                continue
            p = screen(v, xy)
            if not (0 <= p[0] <= vp.width() and 0 <= p[1] <= vp.height()):
                ok, bad = False, (v, node, xy)
check("Ctrl+0: every point of the moment is on screen in its own view", ok, str(bad or ""))

print("9. moving between moments does not resize the panes")
sizes = set()
for gi in range(min(len(keys), 12)):
    win.cur_idx = gi
    win._render_current()
    app.processEvents()
    sizes.add(tuple((win.panes[v].view.viewport().width(), win.panes[v].view.viewport().height())
                    for v in A.VIEWS))
check("pane sizes identical on every moment", len(sizes) == 1, f"{len(sizes)} different")

print(f"\n{len(failures)} failure(s)" + (f": {failures}" if failures else ""))
sys.exit(1 if failures else 0)
