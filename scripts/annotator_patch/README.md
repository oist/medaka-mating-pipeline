# Contact annotator patch

Fixes for the 3-node multi-view SLEAP annotator (`pyqt_multiview_annotator.py`)
used for the contact-scene labelling (contact1 / contact2). The original
annotator files are **not modified**: `contact_annotator_patch.py` imports the
original, replaces a few methods at run time, and then calls the original
`main()`. When a new annotator release is dropped in, the patch keeps working
as long as the replaced methods still exist (check the version notes below).

## Use

```bat
scripts\annotator_patch\run_contact_patched.bat contact1 1
```

Same seed, same edits file and same resume as the original
`run_contact_batch.bat`, so it continues from the last quick save. The window
title ends in `[contact patch <version>]`. Paths can be overridden with
`MEDAKA_ANNOTATOR` (annotator folder) and `MEDAKA_CONTACT_ROOT` (folder holding
`contact1/`, `contact2/`).

## What the patch changes

| Change | Why |
|---|---|
| **Ctrl+S quick save keeps every frame on its own experiment** | With sleap-io 0.7.0 the original quick save renumbers the videos once every moment of one experiment has been visited, and every frame is then saved under another experiment's video. Reproduced on the 2026-12-08 release: after editing 15 moments, all 450 saved frames were keyed to the wrong experiment. The patch saves direct references to the source videos. Ctrl+Shift+S (full save, the file sent back) is unchanged. |
| **Zoom / pan per view** | The original drives all three views from one 3D focus, so wheeling or dragging one view moves the other two. Each view now zooms about the cursor and pans on its own; a click no longer re-centres. `=`/`-` zoom all views, `0` fits each image, `Ctrl+0` fits each view to its fish. |
| **A drag grabs the nearest point** | The original decides "point or background" from the topmost item under the cursor; the text labels lie above the points, so a press on a point could pan the view instead (28 of 81 drags from a point's exact centre on contact1 moments 1-3). A left-drag starting within a few pixels of a point now moves the nearest point only, through the original's drag callbacks, so Ctrl+Z still works. Unchanged while placing a new fish. |
| **Hold Space: hide every marker; 1-9: hide / show fish ID_1-ID_9** | Display only, to see the pixels under the markers. A hidden fish cannot be clicked, so the fish under it can. The next moment shows every fish again. |
| **Help panel** | The patch keys are listed at the top of the original Help panel, and its "synced focus" paragraph is replaced. |

F, Swap ID, Ctrl+Z, adding / deleting instances and the full save are the
original's. The module still contains code for a `G` key (unify IDs), a
per-view Swap ID and "new fish takes the lowest free ID"; `apply()` does not
install them.

## Version notes

- `2026-12-09o`: built against the annotator release of 2026-12-08
  (`pyqt_multiview_annotator.py` sha256 `5942a692...`). Its zoom, focus and
  save code is identical to the 2026-12-07 release.
