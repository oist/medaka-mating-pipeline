# Medaka 3-node multi-view annotator

Self-contained bundle for the `mouth → pectoral → tail` annotation pass.
Everything the GUI needs is in this folder, except the seed itself, which is
read from the bucket share.

## Setup — once per PC

1. **Install `uv`** if the machine does not have it. In PowerShell:

   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

   Then close and reopen the terminal.

2. **Right-click `setup_local.ps1` → "Run with PowerShell".**

   It copies this folder to `%USERPROFILE%\medaka_annotator_3node`, then starts
   the annotator. The first run installs Python and the dependencies (`uv sync`)
   and takes a few minutes; every run after that opens in seconds.

   From a prompt instead of the right-click menu:

   ```powershell
   powershell -ExecutionPolicy Bypass -File "Z:\StephensU\medaka\annotations\multiview_annotator_3node\setup_local.ps1"
   ```

   Somewhere other than the default? `-Destination "D:\wherever"`.
   Copy but do not start? `-NoLaunch`.

That is the whole setup. About 465 KB of code is copied; the 755 MB seed stays
on the share and is read from there.

### If you prefer to do it by hand

**PowerShell** — note `$env:USERPROFILE`, not `%USERPROFILE%`, and no `/d` on
`cd`:

```powershell
robocopy "Z:\StephensU\medaka\annotations\multiview_annotator_3node" "$env:USERPROFILE\medaka_annotator_3node" /E
cd "$env:USERPROFILE\medaka_annotator_3node"
.\run_pectoral_3node.bat
```

**cmd.exe:**

```bat
robocopy "Z:\StephensU\medaka\annotations\multiview_annotator_3node" "%USERPROFILE%\medaka_annotator_3node" /E
cd /d "%USERPROFILE%\medaka_annotator_3node"
run_pectoral_3node.bat
```

Mixing the two is the one mistake worth warning about: `%USERPROFILE%` pasted
into PowerShell does not expand, and you get a folder *named* `%USERPROFILE%`
containing everything. `setup_local.ps1` detects that and says so.

`run_pectoral_3node.bat` refuses to build its virtualenv on a network drive
and tells you this instead. That is deliberate: the virtualenv is 1–2 GB, and
putting one on shared bucket storage is slow for you, wasteful for everyone
else, and would break the checksums of the folder it sits in.

Paths containing spaces are fine — tested.

## What it opens

```text
seed  Z:\StephensU\medaka\annotations\sleap_pectoral_seed\
          pectoral-seed-20260804T103622JST-3d5f46b7c830\final\
          pectoral_seed_139_r8train_v1.pkg.slp
edits …\pectoral-seed-…\edits\pectoral_edits.pkg.slp
```

139 moments × 3 views = 417 view-frames, 1,251 instances. `Ctrl+S` quick-saves
and is what auto-resume reads back next time; `Ctrl+Shift+S` writes the
self-contained `_full` package — **that is the one to send back**.

Saving over the network is slower than locally. If it becomes annoying, pass
a local `--out`:

```text
run_pectoral_3node.bat --out "%USERPROFILE%\pectoral_edits.pkg.slp"
```

and copy the `_full` file back to the `edits\` folder when you finish.

## The job

`pectoral` is the centre point between the left and right pectoral fins.

- **1,139 instances already have one**, placed automatically at **t = 0.30**
  along the mouth→tail line. That number is a *guess from anatomy* — there has
  never been a pectoral label in this project to derive it from. Every one of
  them needs looking at and dragging onto the animal. A point left untouched
  records a straight line, not an observation.
- **112 instances have none**, because their mouth or tail had no coordinates
  to interpolate between. Ctrl + right-click any keypoint of that fish →
  **Place pectoral here**, then click the spot. Do **not** use *Add instance*
  for these — that builds a whole new fish and would duplicate it.

Interior nodes are drawn as a smaller half-filled circle. Mouth stays solid,
tail stays hollow, and the tail→mouth orientation arrow is unchanged.

## Hotkeys

| Key | Action |
|-----|--------|
| `←` / `→` | previous / next frame group |
| `=` / `-` / `0` | zoom every view in / out / fit each image · `Ctrl+0` fits each view to its own instances |
| Mouse wheel | zoom the view under the cursor, toward the cursor (the other views do not move) |
| Drag empty area | pan that view only |
| Click (no drag) | nothing (no view moves) |
| Hold `Space` | hide every marker while held (display only) |
| `1`–`9` | hide / show fish ID_1–ID_9 in all views (display only; a hidden fish cannot be clicked, so the one under it can; the next moment shows all again) |
| `I` | Add-instance mode: click mouth, then tail. The pectoral is seeded at t = 0.30 and must be dragged |
| `F` | pair every instance across the three views (calibration, all nodes); propose the points a fish lacks in one view. Never deletes; says **CHECK THE IDs** when two pairings fit almost equally |
| `Ctrl+Z` | undo the last edit on this moment (F, swaps, deletes, adds, drags, hidden/visible) |
| Drag a keypoint | press on it or within a few px of it: the nearest point moves (never the view); release to commit |
| Right-click a keypoint | toggle hidden ↔ visible |
| Ctrl + right-click | menu: **Swap ID in this view only**, Swap ID across all views, **Place \<missing node\> here**, delete keypoint / instance / fish |
| `Esc` | cancel a pending instance or placement |
| `Ctrl+S` | quick save (every frame stays on its own experiment, see 2026-12-09) |
| `Ctrl+Shift+S` | full save (embedded frames) — send this one back |

## Checking it still works

`run_tests.bat` re-runs 54 checks: 24 on the data model, 24 driving the real
window offscreen (drag, hide, place a missing node, add an instance, swap IDs,
both delete scopes, save and reload), and 6 on zoom and pan geometry; plus 35
on F, the per-view swap and Ctrl+Z (`tests/test_f_rematch.py`, synthetic fish
projected through the real calibration) and the quick-save safety checks.
Since 2026-12-09 `tests/test_zoom.py` checks per-view zoom and pan, and two
more files cover dragging / hiding (`tests/test_point_drag.py`) and the
quick-save experiment keys (`tests/test_quicksave_keys.py`).

## Fixed 2026-12-09: shifted quick save, linked views, drags that panned

Found by the labeller on contact1 batch 1 (2026-12-08 release); details and
measurements in `CHANGES.md`.

- **Quick save keyed every frame to the wrong experiment** once every moment
  of one experiment had been visited (sleap-io 0.7 numbers videos from the
  embedded dataset name, the annotator listed them by first use): 450 of 450
  frames after 15 edited moments. A quick save now references each frame's
  source video. The full save is unchanged.
- **Views zoom and pan independently.** One shared `focus_xyz` moved all
  three views together, and could not be solved near the surface or a
  corner. A plain click no longer re-centres anything.
- **A drag on or near a point moves that point.** The text labels lie above
  the points, so a press on a point could pan the view instead (28 of 81
  drags from a point's exact centre). The nearest point within its radius
  (at least 12 px) is now taken.
- **Display-only hiding**: hold Space for all markers, `1`–`9` for one fish.

## Fixed 2026-12-08: F deleted instances and mis-paired close fish

Reported by the labeller on contact1 batch 1, moments 6 and 7. Three problems,
all reproduced on that file before the fix:

- **F deleted instances.** F took the most recently edited view as an anchor
  and paired each other view to it on its own, scoring a pair by projecting the
  mouth-tail midpoint into the third view. A fish at the water surface
  triangulates a few mm above it (z ≈ 191–196 mm against a 186 mm water line),
  where the top camera cannot project; the pair was scored "no match", the
  Hungarian solver assigned it anyway, and the instance was skipped. Moment 6
  lost 2–4 of its 9 instances and moment 7 lost 2–4, depending on the anchor.
  Fish absent from the anchor view were dropped as well.
- **Close fish were paired by whichever view was edited last.** On moment 8
  (three fish in contact) the result changed with the anchor.
- **A single view could not be corrected**: Swap ID always swapped all three
  views.

Now F matches all three views jointly. Each candidate fish is scored with the
calibration's hypothesis score (mean squared distance from the triangulated
point to each observed water ray, mm², summed over mouth, pectoral and tail),
which needs no projection. Every instance lands in exactly one fish, and F
refuses rather than change the number of instances in a view. It keeps the
current pairing unless another fits better by more than 10 mm², so a pairing
fixed by hand survives a later F. When every fish has all three views and
another pairing fits within 30 mm², F says **CHECK THE IDs**. When a proposed
point would fall above the surface for a camera, it is moved just inside the
water first.

Ctrl + right-click offers **Swap ID in this view only** (or a new ID for that
instance), and `Ctrl+Z` undoes the last edit on the moment.

Measured on the contact packages: across all 449 moments of contact1 batch 1,
contact2 batch 1 and the labeller's returned file, F lost no instance and
took a median 22 ms (max 62 ms). On the labeller's 8 finished moments the
labels fit at a median of 0.6 mm² per node (72 node triplets, max 5.6); 2 of
them are flagged CHECK THE IDs (gaps of 5 and 7 mm² to the next pairing).

The saved file stores each view's instances, not which fish they are, so the
IDs only link the views inside a session. Full record:
`medaka-3d/docs/decisions/2026-12-08-annotator-f-rematch.md`.

## Fixed 2026-08-04: mouse-wheel zoom ignored the pointer

Reported by the experimenter. Wheel zoom anchored to the centre of the pane
instead of the cursor.

`set_image` pinned the scene rect to the 1200×1200 frame. `centerOn` can only
scroll within the scene rect, so once the scaled image fitted inside the pane —
**every ordinary working zoom, including the one `0` / fit picks** — there was
no scroll range left and `centerOn` silently became a no-op. The pane showed
the image centred no matter which focus it was handed. The zoom arithmetic had
been correct all along; the renderer discarded it.

Measured before the fix: **55–66 px of drift below zoom ~1.0, 0 px above it** —
the boundary being exactly where the scaled image stops fitting the viewport.

Two consequences that were invisible until this was fixed:

- **drag-to-pan was clamped the same way**, up to 47 px of error, and the focus
  could sit 269 px off the pane centre;
- **back-projection could return `NaN`.** `abs(nan) < 1e-6` is `False`, so a
  degenerate Jacobian slipped past the determinant guard and `np.clip`
  preserved the `NaN`. The clamping had been hiding it; making the focus
  effective would have let a single wheel click over the grey margin throw the
  view somewhere meaningless. It now returns the previous focus unchanged.

Wheel zoom over the grey surround outside the frame anchors to the nearest
point on the image. A point out there has no position in the tank, so there is
nothing for the calibration to solve.

All three fixes are in `tests/test_zoom.py`, which fails 5 of its 6 checks
against the pre-fix annotator and passes against this one.

## Notes

- `sleap-io` is pinned to **0.7.0** in `pyproject.toml`, and the pin matters:
  0.8.x re-keys re-embedded multi-view frames on save, which corrupts
  auto-resume as a side-view image/annotation mismatch. Do not relax it.
- The annotator reads its node list from the seed's own skeleton, so this same
  bundle opens a 2-node seed unchanged.
- `data/videos/` is a fallback for reading raw recordings and is never used
  here, because the seed embeds every frame it needs.

## Provenance

- 3-node GUI: derived from the 2026-07-22 bundle, generalised from a hardcoded
  two-node skeleton on 2026-08-04. The pristine original is preserved at
  `Z:\StephensU\medaka\annotations\multiview_annotator_source\bundle-2node-20260722\`.
- `annotator_helpers.py`, `calibration/`, `pyproject.toml`, `uv.lock` and
  `requirements.txt` are copied from that bundle **unmodified**.
- Full record:
  `medaka-3d/docs/decisions/2026-08-04-three-node-skeleton.md`.
- 2026-12-08 F re-pairing: `pyqt_multiview_annotator.py`, `README.md`,
  `run_tests.bat` changed and `tests/test_f_rematch.py` added. The files as
  they were before are kept at
  `Z:\StephensU\medaka\annotations\multiview_annotator_source\prefix-20261208-f-rematch\`.
