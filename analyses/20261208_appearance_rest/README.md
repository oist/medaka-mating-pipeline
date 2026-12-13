# Appearance candidates of the 40 recordings without appearance runs (60-s procedure)

Status: **registered 2026-12-08 before any chain or appearance run of these recordings
existed; runs finished 2026-12-11 (39 of 40 recordings have candidates; i23 failed).**

## Question

Can the 60-s per-recording appearance procedure name the fish of the remaining recordings,
so that their review can start from appearance names instead of a full human ID-pass? This
folder only produces the candidates; no step reads a human reference.

Owner: JingyiZou99. Reviewer: supervisor. PR: not opened.

## Inputs, fixed

- Recordings (40), listed in [recordings.txt](recordings.txt): every recording with SLEAP
  output under `G:/medaka-3D-data/sleap_output/` (65) that has no appearance run yet, minus
  P_2_2 and P_2_3, whose raw video folders on this PC hold no video (only
  `experiment_metadata.json`). Recordings with candidates already: E_1, G_1, K_1, O_1, P_1
  (`analyses/20261127_appearance_60s`) and H_1, H_2, N_1, N_2 (`analyses/20261203_appearance_hn`;
  H_1_3 failed there and is not rerun here). Not available: N_2_3, E_2_1_P2, M_1_2_P2.
- SLEAP output: `G:/medaka-3D-data/sleap_output/<rec>/s14_bottomup_3node_reviewed/`, the
  bucket's output copied by another session. 22 recordings have merged chunk output
  (`*.merge.json`), 18 a single whole-video inference (`*.inference.log`); every one has the
  three `{top,side1,side2}_cam.slp`.
- Raw videos: `G:/medaka-3D-data/medaka_202512/<rec>/`. Each folder's bucket
  `experiment_metadata.json` named `Z:` video paths; it was kept as
  `experiment_metadata.bucket.json` and the file rewritten on 2026-12-08 with the old
  pipeline's generator (`python -m scripts.common.experiment_metadata --dir <folder>`), as for
  the earlier groups. All 40 name three views with 348,600 frames at 166 fps, and the videos
  exist.
- Chains: `scripts.reconstruction_3d.medaka3d_chain` (cache, then c27, then c28 to c34,
  `chain-c28-c33-c30v4-c34`) in three lanes, `D:/m3d_work/batch_logs/chain_lane_rest.sh`, logs
  `D:/m3d_work/batch_logs/chain_lane{0,1,2}_20261208.log`. At most two c28 run at once (all
  three c28 failures of 2026-12-03/04 ran beside two other c28). A recording that fails from
  c28 on is retried once with no other c28 running; a second failure writes
  `D:/m3d_work/chain_status/<rec>.failed`.
- medaka-3d checkout: a second clone of medaka-3d at `3b65039`,
  `D:/githubdesk/medaka-3d-runs-d`, with its own `uv sync --locked` venv. Its
  `configs/paths.local.toml` differs from `D:/githubdesk/medaka-3d-runs` only in
  `work_dir = D:/m3d_work/work` and `sleap_output_dir`: G: had 27 GB free and the chains need
  about 1 GB per recording. The calibration was copied to `D:/m3d_work/calibration` (the
  chain looks for it next to `work_dir`). The upstream checkout `D:/githubdesk/medaka-3d` is
  not used and stays unmodified.

## Method, fixed

[config_prepare.toml](config_prepare.toml) is `analyses/20261203_appearance_hn/config_prepare.toml`
with only the recordings, run ids (`appearance_local60_20261208_<key>`), output folders and
chain paths changed (`chain_dir` and `cache_dir` absolute on D:). Every other setting was
checked equal by script when the file was written.

[run_rest.py](run_rest.py) is `analyses/20261203_appearance_hn/run_hn.py` with the recordings
taken from the config and one addition: a recording with a `.failed` chain marker is recorded
failed instead of waited on. Exports go to `D:/m3d_work/work/identity_candidates/`.

```powershell
$env:MEDAKA3D_ROOT = "D:\githubdesk\medaka-3d-runs-d"
.venv\Scripts\python.exe analyses\20261208_appearance_rest\run_rest.py
```

## Limits declared now

- No human reference exists for these recordings; accuracy cannot be measured here. The only
  evidence of how well the procedure works is the 60-s scoring of K_1, P_1, E_1, G_1 and O_1.
- Which code is which fish (F, M1, M2) is not decided by the procedure; a reviewer names the
  codes once per recording from the crop gallery before any use.
- A recording whose first lower-risk interval after 60 s is very short may fail as H_1_3 did;
  such a recording is recorded, not retried with another seed.
- Days of a trio are repeated measures. Groups B and C have fewer than three recordings here.

## Findings

Run status only; no accuracy can be stated (no human reference). Last step finished
2026-12-11 17:04.

1. 39 of 40 recordings produced the S candidate, exported to
   `D:/m3d_work/work/identity_candidates/<experiment>/appearance_local60_20261208_<key>/S`.
   36 also produced G; f12, f13 and g22 have none by design (0 disagreeing gaps, so G would
   equal S).
2. i23 (I_2_3) produced nothing: naming stopped at the seed interval, as for h13 in
   `analyses/20261203_appearance_hn` (attempts table).
3. m13 and l21 needed reruns (attempts table); their candidates come from the reruns.
4. F_1 and G_2 have far fewer lower-risk intervals (32–47) than the other recordings
   (78–698); k21 has the most `unknown` intervals (306). Not investigated.
5. Interval naming per recording (`evaluation/interval_names.csv`) and disagreeing gaps
   (`summary.json`, `switch_rate`):

| Key | global | partial_two | partial_one | unknown | disagreeing gaps / gap s | G |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| d11 | 122 | 6 | 18 | 43 | 5 / 63 | ok |
| d12 | 95 | 0 | 11 | 14 | 3 / 36 | ok |
| d13 | 71 | 1 | 0 | 6 | 1 / 16 | ok |
| f11 | 42 | 0 | 2 | 3 | 2 / 11 | ok |
| f12 | 32 | 0 | 0 | 0 | 0 / 6 | absent |
| f13 | 32 | 3 | 1 | 3 | 0 / 9 | absent |
| b11 | 148 | 11 | 20 | 56 | 7 / 72 | ok |
| c11 | 121 | 6 | 11 | 24 | 1 / 50 | ok |
| c12 | 125 | 8 | 16 | 26 | 1 / 62 | ok |
| i11 | 156 | 8 | 14 | 35 | 9 / 53 | ok |
| i12 | 136 | 3 | 8 | 20 | 5 / 41 | ok |
| i13 | 197 | 10 | 27 | 36 | 4 / 84 | ok |
| l11 | 75 | 6 | 12 | 7 | 2 / 33 | ok |
| l12 | 70 | 3 | 7 | 14 | 6 / 79 | ok |
| l13 | 108 | 5 | 15 | 16 | 8 / 58 | ok |
| e21 | 270 | 37 | 82 | 158 | 27 / 285 | ok |
| e22 | 184 | 28 | 29 | 64 | 6 / 158 | ok |
| e23 | 186 | 17 | 35 | 51 | 15 / 116 | ok |
| g21 | 30 | 0 | 0 | 2 | 2 / 5 | ok |
| g22 | 31 | 0 | 0 | 1 | 0 / 5 | absent |
| g23 | 32 | 0 | 0 | 3 | 1 / 8 | ok |
| k21 | 273 | 41 | 78 | 306 | 50 / 401 | ok |
| k22 | 205 | 27 | 50 | 97 | 10 / 177 | ok |
| k23 | 170 | 5 | 10 | 23 | 10 / 60 | ok |
| i21 | 115 | 8 | 15 | 30 | 5 / 75 | ok |
| i22 | 135 | 6 | 19 | 47 | 4 / 99 | ok |
| m11 | 151 | 8 | 12 | 16 | 4 / 54 | ok |
| m12 | 103 | 3 | 23 | 10 | 4 / 116 | ok |
| i23 | 1 | 0 | 0 | 246 | (evaluate failed) | - |
| m13 | 151 | 4 | 10 | 34 | 10 / 41 | ok |
| l21 | 161 | 4 | 20 | 43 | 6 / 68 | ok |
| l22 | 115 | 8 | 14 | 24 | 14 / 108 | ok |
| l23 | 119 | 8 | 30 | 35 | 19 / 223 | ok |
| m21 | 96 | 1 | 4 | 7 | 3 / 27 | ok |
| m22 | 116 | 3 | 6 | 6 | 9 / 30 | ok |
| m23 | 121 | 8 | 27 | 20 | 1 / 108 | ok |
| o21 | 102 | 1 | 11 | 7 | 4 / 113 | ok |
| o22 | 83 | 1 | 9 | 9 | 6 / 66 | ok |
| o23 | 133 | 2 | 6 | 19 | 8 / 85 | ok |
| p21 | 153 | 8 | 32 | 39 | 18 / 122 | ok |

Next: a reviewer names the codes id0/id1/id2 as F, M1, M2 once per recording from the crop
gallery; only then can the candidates feed a review. i23 needs the same seed decision as h13.

## Attempts and changes

| Date | Change or attempt | Evidence/output run | Outcome and next decision |
| --- | --- | --- | --- |
| 2026-12-08 | Registered; metadata rewritten; second runner clone made; three chain lanes and the driver started 17:59 | `run_state.json`, `D:/m3d_work/batch_logs/` | running |
| 2026-12-08 | D_1_1 chain: c28 failed (18:52–20:05) beside another c28 and a c27; retried alone | `chain_lane0_20261208.log` | ok 21:23. D_1_1–D_1_3 chains built |
| 2026-12-08 | Owner asked for I_2 first. Chains: the three fixed lanes were stopped at 22:19 (their bash only; the running F_1_1 c27 and F_1_2/F_1_3 c28 processes continue, watched by `orphan_watch.sh`, which frees their c28 slot and releases the recording for a retry if its chain did not finish ok). Replaced by two lanes, `chain_lane_queue.sh`, on one priority queue `queue_20261208b.txt` (I_2_1, I_2_2, I_2_3, F_1_1–3, then the old lanes' order): a recording is claimed once (`D:/m3d_work/claims/`), c27 runs only if its provenance is not ok, so no step is rerun over a built chain. Two lanes instead of three: commit headroom was 5.9 GB with two c28 running. Steps and settings unchanged | `D:/m3d_work/batch_logs/chain_laneQ_{a,b}_20261208.log`, `orphan_F_1_*.log` | running |
| 2026-12-08 | Driver: `run_rest.py` now takes recordings in priority order (i21, i22, i23, then the config order) and runs the first whose chain has finished, instead of waiting on each chain in order; thread B trains in the order prepared. No step setting changed. The driver was stopped at 22:19 during d11 train and d12 extract; both partial run folders were moved to `<run id>.aborted_reorder_20261208` in staging and their entries reset to `chain_wait`; state and logs before the restart in `attempt2_logs/` | `run_state.json`, `driver.log` | restarted 22:21; d11 rerunning from bundle |
| 2026-12-09 | i23 (I_2_3) evaluate | `run_i23_evaluate.log`, staging `.../appearance_local60_20261208_i23/evaluation/interval_names.csv` | failed as h13 did: naming reached only the seed interval (1 `global`, 246 `unknown`), then `np.stack` of the centroids failed (shapes (4,1,16) vs (1,3): an identity had no descriptor in some view). Training ran normally. No S or G candidate. Not retried: needs the same seed decision as h13 |
| 2026-12-10 | L_2_1 chain: c28 failed twice with `ArrayMemoryError` (1.04 GiB array, shape (12, 432000, 3, 3, 3)) after 711 min (beside another lane) and 618 min (no other c28, but c27 and the driver running); other recordings' c28 took 30–60 min. `.failed` written; driver recorded l21 `chain_wait` failed | `D:/m3d_work/work/medaka3d_chain_logs/20260115_L_2_1_FCMC/c28.log` | rerun queued (below) |
| 2026-12-10 | m13 (M_1_3) extract failed after 917 s: `side1_cam: retrieve failed at frame 182728`. The video has all 348,600 packets and ffmpeg decodes 1095–1107 s without error; the failure fell inside L_2_1's first c28 run (02:05–13:56), so memory exhaustion is suspected, not confirmed | `attempt2_logs/run_m13_extract.log` | rerun queued (below) |
| 2026-12-11 | `D:/m3d_work/batch_logs/finish_rest_20261211.sh`: once lane A and the driver are idle, m13's partial run folder is moved to `<run id>.failed_extract_20261210` and m13 rerun from bundle; then L_2_1's c28 is rerun with nothing else running and `--workers 2` (how many λ arms are solved at once; the arms and their settings are unchanged), the chain completed, and the driver run again for l21 | `finish_rest_20261211.log`, `c28_workers2.log` | queued 02:34 |
