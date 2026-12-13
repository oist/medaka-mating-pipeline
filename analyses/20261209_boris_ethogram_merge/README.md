# Merge v1 and p2 BORIS annotations onto the p2 ethogram

Status: **draft, 2026-12-09.** The mapping is partly provisional; see the open items below.

## Question

How can the v1 BORIS exports (`archive/boris/*_FCMC.csv`, 24 files) and the p2 exports
(`archive/boris/p2/*_FCMC.csv`, 34 files) be combined into one event table that uses the
p2 behaviour names? The two sets cover different recordings and do not overlap.

## Decisions (user, 2026-12-09)

- v1 `Courtship` -> `quick circle`. Applies whatever the target's sex.
- v1 `Display` -> `incomplete qc`. Applies whatever the target's sex. **Provisional.**
- v1 `Dash` -> `attack` (all of them).
- v1 `Approach` is kept and maps to `approach`. The definition differs from p2
  (median duration 9.7 s in v1 vs 1.8 s in p2).
- `Ready` marks the moment the whole scene is stable: the water surface and the image are
  stable in all three views, and the hand and net have left. It defines where the coordinate
  analysis starts. Ready is to be added to every p2 video using this definition.
- The six empty p2 exports (M_1_1, M_1_2, M_1_3, H_2_3, L_2_2, L_2_3) have **not been
  annotated yet**. This is different from zero events.
- v1 `Touch`, `Jerk`, and `Threat` -> `other`. In v1, `other` covers only these three
  behaviours, so v1 `other` counts are not comparable with p2 `other`.

The full mapping is in [ethogram_map.csv](ethogram_map.csv). The run stops if a raw label is
missing from the map.

## Run

```powershell
.venv\Scripts\python.exe analyses\20261209_boris_ethogram_merge\merge.py
```

Outputs go to `output/`:

- `events_merged.csv`: one row per event, holding the raw label, `p2_fine`, `p2_coarse`, and
  the mapping status.
- `coverage.csv`: for each recording and behaviour, one of `coded`, `not_coded`,
  `not_annotated`, `unknown`, or `coarse_only`. Treat anything other than `coded` as missing,
  never as zero. To correct a default, write `coverage_overrides.csv` with the columns
  `recording,p2_fine,coverage,basis`.
- `ready_times.csv`: the analysis-start markers.
- `per_file_counts.csv`, `review_odd_subjects.csv`, `summary.json`, and
  `inputs_manifest.json` (SHA-256 of every input).

## Merged BORIS project

```powershell
.venv\Scripts\python.exe analyses\20261209_boris_ethogram_merge\build_merged_project.py `
    --v1 H:\medaka_3d_tracking.boris --p2 H:\medaka_behavioral_tagging.boris `
    --media-root G:\medaka-3D-data --media-prefix medaka_202512
```

This writes `output/medaka_behavior.boris`, which is also copied to
`G:\medaka-3D-data\medaka_behavior.boris`. Media paths are relative
(`medaka_202512\<rec>\...`), and BORIS resolves them from the folder that holds the project file.
Keep the project next to `medaka_202512`; the drive letter does not matter. The earlier build at
`H:\medaka_p2_merged.boris`, which uses `videos_raw\...` paths, is superseded. The project has 58
observations: all 34 p2 observations and 24 v1 observations. Its ethogram is the p2 ethogram
plus `Ready` (point event, key R). v1 codes are converted with `ethogram_map.csv`; the original
code is kept in each event comment as `[v1:<code>]`. v1 `Jerk` point events become
zero-length `other` states. The source projects are not modified.

- v1 `O_2_1` (9 events, unfinished) and `O_2_2` (empty) share their observation ids with p2 and
  are not merged. Their events are in `output/v1_observations_not_merged.json`.
- The archived CSV for K_1_2 relabels seven bouts at 292-393 s from `m1tf` to `m2tf`
  (pipeline commit 4f95aef, 2026-11-10). The v1 project was never updated, so the build applies
  that correction explicitly. The affected events carry `[subject m1tf->m2tf, see 4f95aef]`.
- Before writing, every observation is re-paired into intervals and compared with the archived
  CSV exports. All 52 non-empty observations match exactly; the six empty p2 observations are
  empty in both the project and the exports.
- The P_2_2 and P_2_3 camera folders were missing on G:. On 2026-12-09 they were downloaded
  from the Drive mirror with rclone. All 24 files match the Drive MD5s, and the H: copies match
  as well.

## To check during the Ready pass

[ready_pass_checklist.csv](ready_pass_checklist.csv) lists the events to confirm by video. It
holds the seven K_1_2 bouts corrected to `m2tf` (2026-12-09 user: the correction is expected to be
right, to be confirmed while adding Ready) and three other flagged events. Fill in `verdict`.

## Ready pass on proxy videos (2026-12-10)

The full videos make BORIS slow to seek. Each observation plays three HEVC streams at
1200x1200 and 166 fps, with a keyframe only every 250 frames, and mpv debug logging floods the
GUI thread. By 2026-12-10 the user had added Ready to 16 p2 observations in the main project.
For the other 12, `make_ready_proxies.py` writes the first 300 s of each camera to
`G:\medaka-3D-data\ready_proxy\` as 600x600 H.264 with a keyframe every 10 frames. It also writes
`G:\medaka-3D-data\ready_pass.boris`, which holds those 12 observations with relative proxy paths.
Each proxy is checked to have exactly the original's frame timestamps over those 300 s, so a
time read in the proxy project is the same time in the full video. After the pass, close BORIS
and run `merge_ready_back.py --media-root G:\medaka-3D-data`. It copies only `Ready` events into
`medaka_behavior.boris`, backs that file up first, and reports any other edits without merging
them. The proxies can then be deleted.

## Clean-up and Ready merge (2026-12-13)

The user reviewed and corrected the v1 observations in BORIS. `cleanup_main_project.py` then
applied the following user decisions to `G:\medaka-3D-data\medaka_behavior.boris`:

- Every `approach` and `chase` event, in both v1 and p2, became `follow`: 66 approach and 148
  chase start/stop events, which make 33 and 74 intervals. `approach` and `chase` were removed from the ethogram.
- Where an approach ended exactly where a follow of the same subject began, the two were joined
  into one follow bout. This happened 10 times, all in P_1 and P_2_1.
- `sneak` uses one individual as subject (`m1tf` -> `m1`, `m2tf` -> `m2`). Before the change, v1
  used `m1`/`m2` for 32 events and `m1tf`/`m2tf` for 10, and p2 used only `m1tf`/`m2tf`.
- No behaviour outside the p2 ethogram remained, so nothing went to `other`.

Each changed event carries `[was:...]` in its comment. Every interval before and after the
change was compared, and the run would have stopped on any overlap. The project was backed up
first to `medaka_behavior.before_cleanup_20261213_224825.boris`.

`merge_ready_back.py` then copied the 12 Ready markers from `ready_pass.boris`, after applying
the same clean-up to that file. No other event differed. All 52 annotated observations now have
exactly one Ready. Only the six unannotated p2 videos have none. `ethogram_map.csv` and
`merge.py` still describe the CSV exports. The final extraction should read
`medaka_behavior.boris` directly.

## All experiments in the project (2026-12-13)

The proxies and `ready_pass.boris` were deleted after the Ready merge. `medaka_202512` holds 71
experiment folders. `add_missing_observations.py` added an empty observation for 12 of the 13
that had none: B_1_1, C_1_1, C_1_2, N_1_2, N_1_3, N_2_1, N_2_2, M_2_1, M_2_2, M_2_3,
`20260106_E_2_1_FCMC_P2` (1000 s), and `20260113_M_1_2_FCMC_P2` (229 s). The `_P2` folders are
second recordings, and their times count from their own video start. The project was backed up first to
`medaka_behavior.before_add_obs_20261213_225503.boris`.
2026-12-13 user: the two `_P2` recordings are not used. Their empty observations were removed
(backup `medaka_behavior.before_drop_P2_20261213_225624.boris`), and the script now excludes
them. The project holds 68 observations, 16 of them not yet annotated.

`20260115_N_2_3_FCMC` was skipped. All three videos have no moov atom and cannot be opened, and
the folder lacks the frametimes and metadata files that the other folders have. The Drive copy
has the same sizes, so the recording itself was not finalised, not damaged in copying.
2026-12-13 user: N_2_3's data were lost through an accident during the experiment. N_2_3 is
excluded from annotation and analysis, and no recovery will be attempted. Group N trial 2
therefore has only days 1 and 2.

## Old names on G: (found 2026-12-09)

The 2026-11-24 rename (`H:\BORIS_RENAME_LOG_20261124.txt`) changed only files on H:.
The video folders under `G:\medaka-3D-data\medaka_202512` already use the same names as
`H:\videos_raw`. The following stale BORIS copies on G: still carry old or wrong names:

- `20260109_K_1_3_FCMC.csv` (K_1_3 is 20251225) in the old G: `boris_events` copy. It is now
  in `G:\medaka-3D-data\boris_events\_superseded_20260421_G_copy\`.
- `G:\medaka_3d_tracking.boris` (2026-04-21, older and smaller than the H: copy), which holds
  an observation named `20260109_K_2_3_FCMC`.
- `G:\medaka_3d_tracking\models\boris\medaka_3d_tracking.boris`, which holds
  `2025125_K_1_1_FCMC` and test observations.

P_2_2 and P_2_3 on G: were not a naming problem: the folders existed but held no videos. They
were filled from Drive on 2026-12-09.

## Caveats

- v1 `Courtship` and `Display` reach their fine p2 labels through a mapping decision, not
  through re-annotation. Analyses of fine labels should report v1 and p2 separately.
- Annotation boundaries differ between the versions: v1 `Dash` has a median duration of
  0.13 s, while p2 `attack` and `attempted att` have medians of 0.08 s and 0.07 s.
- `20251220_E_1_2` has its spawn marker at 2100.0 s, which is the end of the video.
- `G_1_2` and `G_1_3` contain only the Ready marker.

## Next step

Add Ready to the p2 videos, annotate the six empty p2 videos, and then rerun the merge.
Confirm the provisional Display mapping.

## BORIS exports on G: (2026-12-09)

`H:\boris_events` (62 files, holding the v1 exports, `p2/`, and the 2026-11-24 rename backup) was
copied into `G:\medaka-3D-data\boris_events`. Every file was verified by MD5. The older G: copy
was a 12-file subset. Its two outdated files were moved to `_superseded_20260421_G_copy/`:
`20260109_K_1_3_FCMC.csv`, which has the same events as `20251225_K_1_3` under a wrong name,
and an older `boris_behavior_summary_simple.csv`. `boris_behavior_summary.csv` and
`boris_behavior_summary_four.csv` exist only on G: and were left in place.
The raw exports keep the original K_1_2 subjects (`m1tf`). The pipeline archive copy carries the
4f95aef correction, and the merged project applies it explicitly.
Deleting `H:\boris_events` was blocked by a safety check and is left to the user.
