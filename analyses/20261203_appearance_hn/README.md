# Appearance candidates of H_1, H_2, N_1 and N_2 (60-s procedure)

Status: **registered 2026-12-03 before any chain or appearance run of these recordings
existed; runs finished 2026-12-04 (10 of 11 recordings have candidates; h13 failed).**

## Question

Can the 60-s per-recording appearance procedure name the fish of trios H_1, H_2, N_1 and N_2,
so that their review can start from appearance names instead of a full human ID-pass? This
folder only produces the candidates; no step reads a human reference, and none exists yet for
these recordings.

Owner: JingyiZou99. Reviewer: supervisor. PR: not opened.

## Inputs, fixed

- Recordings (11): H_1_1, H_1_2, H_1_3, N_1_1, N_1_2, N_1_3 (`20260106_*`), H_2_1, H_2_2,
  H_2_3, N_2_1, N_2_2 (`20260115_*`). N_2_3 is left out: its raw folder has no frame
  metadata (`metadata.csv` gives no frame count or rate) and the bucket holds no SLEAP output
  for it.
- SLEAP output: the bucket's `sleap_output/<rec>/s14_bottomup_3node_reviewed/` (merged
  `{top,side1,side2}_cam.slp` and `*.merge.json`; the per-chunk `*.frames_*.slp` not copied),
  fetched 2026-12-03 through the `gdrive:` copy of the bucket into
  `G:/20261110/sleap_output/` (log `G:/20261110/work/batch_logs/hn_fetch_20261203.log`).
- Review packages: the bucket's `review_packages/<rec>/s14_bottomup_3node_reviewed_m3dfull/`,
  same fetch, into `G:/20261110/review_packages/`.
- Raw videos: `G:/videos_raw/<rec>/`, already on this PC. `experiment_metadata.json` written
  for the twelve H/N raw folders on 2026-12-03 with the old pipeline's generator
  (`python -m scripts.common.experiment_metadata --dir G:/videos_raw/<rec>`), as for E/G/O and
  K/P before; all eleven used recordings name `cam0_top.mp4`, `cam1_side.mp4`,
  `cam2_side.mp4`, 348,600 frames at 166 fps.
- Chains: built on this PC with `scripts.reconstruction_3d.medaka3d_chain` (cache + chain,
  `chain-c28-c33-c30v4-c34`) in three lanes, `G:/20261110/work/batch_logs/chain_laneHN_{A,B,C}_20261203.log`
  (`chain_lane_wait.sh` starts each recording once its fetch is logged done).

## Method, fixed

[config_prepare.toml](config_prepare.toml) is
`analyses/20261127_appearance_60s/config_prepare.toml` with only the recordings, run ids
(`appearance_local60_20261203_<key>`), output folders and chain paths changed; every other
setting (`lab`, `lambda_mm`, `[crops]`, `[train]`, `[gap]`, `[evaluate]`, each recording's
`cache_dir`, `crop_source` and `[warning]` including `preparation_seconds = 60`) was checked
equal by script when the file was written.

[run_hn.py](run_hn.py) is `analyses/20261127_appearance_60s/run_60s.py` with the recording order
changed and the per-trio steps removed (one encoder per trio changed no recording by more than
0.05 percentage points in the 60-s study). Staging: `appearance_staging_dir` of this PC
(`D:/appearance_staging`, about 25 GB per recording).

```powershell
$env:MEDAKA3D_ROOT = "D:\githubdesk\medaka-3d-runs"   # separate clone of medaka-3d at 3b65039
.venv\Scripts\python.exe analyses\20261203_appearance_hn\run_hn.py
```

## Limits declared now

- No human reference exists for these recordings; accuracy cannot be measured here. The 60-s
  scoring of K_1, P_1, E_1, G_1 and O_1 (14 of 15 recordings at most 1 % of named time wrong
  against the ID-pass, P_1_2 3.17 %) is the only evidence of how well the procedure works,
  and it comes from other fish.
- Which appearance code is which fish (F, M1, M2) is not decided by the procedure; a reviewer
  names the codes once per recording from the crop gallery before any use.
- Trios, three days each; days are repeated measures. N_2 has two recordings.

## Findings

Run status only; no accuracy can be stated (no human reference). Driver finished
2026-12-04 09:34.

1. Ten of eleven recordings produced the S candidate, exported to
   `<work_dir>/identity_candidates/<experiment>/appearance_local60_20261203_<key>/S`. Nine
   also produced G. h23 has no G by design: the runner computes G only when at least one gap
   has disagreeing names on its two sides, and h23 has none (0 disagreeing gaps), so G would
   equal S.
2. h13 produced nothing (see the attempts table): naming stopped at the 2.0-s seed interval.
3. Interval naming per recording (`evaluation/interval_names.csv`, lower-risk intervals by
   how they were named) and disagreeing gaps (`summary.json`, `switch_rate`):

| Key | global | partial_two | partial_one | unknown | disagreeing gaps / gap s |
| --- | ---: | ---: | ---: | ---: | --- |
| h11 | 182 | 24 | 51 | 101 | 9 / 232 |
| h12 | 162 | 23 | 59 | 104 | 5 / 253 |
| h13 | 1 | 0 | 0 | 371 | (evaluate failed) |
| n11 | 195 | 18 | 44 | 71 | 9 / 176 |
| n12 | 133 | 6 | 16 | 14 | 7 / 110 |
| n13 | 151 | 16 | 46 | 29 | 6 / 113 |
| h21 | 156 | 12 | 26 | 43 | 4 / 87 |
| h22 | 143 | 5 | 33 | 25 | 1 / 132 |
| h23 | 86 | 7 | 19 | 14 | 0 / 87 |
| n21 | 165 | 22 | 86 | 49 | 2 / 216 |
| n22 | 177 | 21 | 61 | 26 | 5 / 204 |

Next: a reviewer names the codes id0/id1/id2 as F, M1, M2 once per recording from the crop
gallery; only then can the candidates feed a review. h13 needs a decision on its seed.

## Attempts and changes

| Date | Change or attempt | Evidence/output run | Outcome and next decision |
| --- | --- | --- | --- |
| 2026-12-03 | Registered; SLEAP output and packages fetched; metadata written; chains and driver started | `run_state.json`, `G:/20261110/work/batch_logs/` | running |
| 2026-12-03 | Attempt 1 of bundle (h11, n11) | `attempt1_logs/` | failed in 1–3 s: the runner snapshots its config by its path relative to the medaka-3d checkout and refused a config outside it (the 60-s study's config lived inside medaka-3d then). No data step ran. The partial h11 run folder was moved to `appearance_local60_20261203_h11.failed_bundle_20261203` in staging |
| 2026-12-04 | Driver now runs against a separate medaka-3d clone at the same commit (`D:/githubdesk/medaka-3d-runs`, `3b65039`, own `uv sync --locked` venv, copied `configs/paths.local.toml`) with `MEDAKA3D_ROOT` set; it writes a byte-identical copy of `config_prepare.toml` into `<clone>/analyses/20261203_appearance_hn/` and refuses the upstream checkout. No setting changed | `run_hn.py`, `driver.log` | restarted 02:32 |
| 2026-12-04 | H_2_1 chain: c28 stopped with `OSError: [Errno 22]` while spawning its lambda processes (three lanes ran c28 at the same time); rerun from c28, inputs unchanged | `chain_laneHN_C_retry_20261204.log` | failed again in the same place (child: `pickle data was truncated`), again while another lane's c28 ran. c28 states 4–7 GB per arm, 7 arms at once; commit headroom was about 25 GB with one other c28 running. Suspected memory exhaustion, not confirmed |
| 2026-12-04 | H_2_1 retry 2 from c28, queued to start only after lanes A and B finish, so no other c28 runs | `chain_laneHN_C_retry2_20261204.log` | queued |
| 2026-12-04 | H_2_1 retry 2, alone | `chain_laneHN_C_retry2_20261204.log` | ok (c28 55.1 min; chain done 07:00) |
| 2026-12-04 | h13 evaluate | `run_h13_evaluate.log`, staging `.../appearance_local60_20261203_h13/evaluation/interval_names.csv` | failed: naming reached only the seed interval (1 `global`, 371 `unknown`; other recordings 133–195 `global`), so one identity had no clean descriptor in some camera and the G step stopped (`np.stack` of a missing centroid). Training was normal (silhouette 0.97 top, 0.93 side). The seed interval is H_1_3's first lower-risk interval after 60 s, 60.0–62.0 s (2.0 s; h12's is 35.9 s); suspected cause: too few clean crops in it to seed the constrained labelling, not confirmed. No S or G candidate. Not retried: any fix changes the procedure (seed choice) and needs a decision |
| 2026-12-04 | N_2_1 chain: c28 failed with the same error (03:08–04:35), while two other c28 ran (N_1_3 and the H_2_1 retry). All three failures ran beside at least one other c28 and took 65–87 min before stopping, but several successful c28 runs also overlapped another one, so overlap alone does not explain them. Rerun from c28 queued after H_2_1 retry 2, alone | `chain_laneHN_A_retry_20261204.log` | ok (c28 53.6 min alone; chain done 08:07). All 11 chains now built |
| 2026-12-04 | h23: evaluate wrote no G candidate (`export_G` recorded `absent`); S exported | `run_state.json` | to check when the findings are written |
| 2026-12-04 | h11 complete (bundle to S/G exports). The n11 partial folder from attempt 1 blocked its bundle ("run directory already exists"); moved to `appearance_local60_20261203_n11.failed_bundle_20261203`. `ORDER` changed to put h21 last, because the driver waits on each chain in order and H_2_1's chain comes last now; order only, no setting changed. Stale n11 bundle and h21 wait entries removed from `run_state.json` (copy of the attempt-1 state in `attempt1_logs/`) | `run_state.json` | restarted 03:50, n11 extracting |
