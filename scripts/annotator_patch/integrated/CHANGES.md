# Annotator fixes found during contact1 labelling (2026-12-09)

Base: `pyqt_multiview_annotator.py` of 2026-12-08
(sha256 `5942a6924062b5408e2b8d4cd41bdbfd0e80deab7187a7f02b25fafbf8613b8e`).
To update: replace `pyqt_multiview_annotator.py`, and copy the files under
`tests/` and `run_tests.bat` if the checks should be kept current.
`annotator_2026-12-09.diff` shows every changed line (annotator, README,
run_tests.bat, tests).

F, Swap ID (both kinds), Ctrl+Z, adding / deleting instances, Place node,
labels (L), the full save and resume are unchanged.

## 1. Quick save could key every frame to the wrong experiment

sleap-io 0.7 writes each labelled frame's video number from the embedded
dataset name it was read from (`"video15/video"` -> 15), but writes the video
list in `labels.videos` order, which the quick save builds by first use.
Once every moment of one experiment has been visited, the numberings
disagree and every frame is saved under another experiment's video. On
resume the seed comes back, plus a second set of moments with grey images.

- Reproduced on the 2026-12-08 release: after editing 15 contact1 moments,
  450 of 450 saved frames were keyed to the wrong experiment.
- Fix: a non-embedded save references each frame's source video
  (`_reference_source_videos`). Ctrl+Shift+S is unchanged.
- Test: `tests/test_quicksave_keys.py`.

## 2. Views zoom and pan independently

All three panes followed one calibration-projected `focus_xyz`, so wheeling
or dragging one view moved the other two (the same fish slid by a median
4 px, up to 149 px per wheel step), and near the surface or a corner the
projection could not be solved at all.

- Each pane keeps `[focus_x, focus_y, zoom]` in `_pane_state`. The wheel
  zooms the pane under the cursor about the cursor, a drag on the background
  pans that pane, a plain click no longer moves any view. `=`/`-` zoom every
  pane, `0` fits each image, `Ctrl+0` fits each pane to its own fish.
- The frame label has a fixed width: its changing text used to resize the
  toolbar, the window and the panes on every moment.
- `back_project_view_click` and `instance_fit_zoom` are kept (tests use
  them) but the window no longer calls them.
- Test: `tests/test_zoom.py`, rewritten for per-view zoom. It keeps the
  original zoom-to-cursor, finite-focus, pan and centring checks, and adds
  "the other views do not move", "a plain click moves nothing", the zoom
  keys and "pane sizes do not change between moments".

## 3. A drag on or near a point moves that point

`ViewPane._handle_press` decided "point or background" from the single
topmost item under the cursor. The text labels lie above the points, so a
press on a point could pan the view, or pan the view while Qt dragged the
point underneath. On contact1 moments 1-3, 28 of 81 drags starting at a
point's exact centre moved the view.

- A plain left press now takes the nearest visible point within its
  on-screen radius + 4 px (at least `GRAB_PX` = 12 px) and drags it through
  the item's own callbacks (so Ctrl+Z and the halo refresh work as before).
  The event filter consumes that press, so Qt does not start its own drag.
- Not while a new fish is being placed (`place_mouth` / `place_tail` /
  `place_node`), so a point can still be put right next to another fish.
  Right-click and Ctrl + right-click are unchanged.
- Test: `tests/test_point_drag.py`.

## 4. Display-only hiding

- Hold Space: every marker hidden; release shows them again.
- `1`-`9`: hide / show fish `ID_1`-`ID_9` in all views. A hidden fish is not
  drawn, so it cannot be clicked and the fish under it can. Moving to another
  moment shows every fish again; the status bar lists hidden IDs.
- Nothing about the annotation changes. Test: `tests/test_point_drag.py`.

The Help panel describes all of the above and now scrolls.
