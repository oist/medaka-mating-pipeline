# Appearance candidates of all five first trials with a 60-s preparation exclusion

Status: **finished 2026-11-28: 15 per-recording and 15 per-trio runs, 58 exports (G_1_2 has no G); registered 2026-11-27 before any run existed.**

## Question

The appearance candidates S and G (Registration 4, K_1/P_1 procedure) for
K_1, P_1, E_1, G_1 and O_1 with the preparation exclusion at 60 s instead of
300 s ([decision](../../docs/decisions/2026-11-27-analysis-start-60s.md)).
No step reads a human reference; scoring is
[20261127_identity_scoring_60s](../20261127_identity_scoring_60s/README.md).

Owner: JingyiZou99. Reviewer: supervisor. PR: not opened.

## Method, fixed

As [20261125_local_appearance_rerun](../20261125_local_appearance_rerun/README.md)
(per recording, then one encoder per trio), with:

- [config_prepare.toml](config_prepare.toml): the K_1/P_1 configuration
  `config_appearance_six_v1.toml`, checked equal by script in `[crops]`,
  `[train]`, `[gap]`, `[evaluate]`, `lab`, `lambda_mm` and every warning
  setting except `preparation_seconds = 60`. Fifteen recordings.
- [config_group.toml](config_group.toml): `config_appearance_group_v1.toml`
  sections, five trios.
- Driver [run_60s.py](run_60s.py): the earlier driver with the order E, G, O,
  then K, P.

## Inputs

E/G/O chains as in the local rerun. K_1 and P_1 chains rebuilt on this PC
2026-11-27 from `G:\20261110\sleap_output\<rec>\` (K: `s16_bottomup_3node_uncapped`,
P: `s14_bottomup_3node_reviewed`) with `G:\20261110\work\batch_logs\chain_lane_slp.sh`
(lanes C and D). `experiment_metadata.json` written for the six K/P raw folders
with the old pipeline's generator, as for E/G/O.

## Findings

No step here reads a human reference; for accuracy see
[20261127_identity_scoring_60s](../20261127_identity_scoring_60s/README.md).

## Attempts and changes

| Date | Change or attempt | Evidence/output run | Outcome and next decision |
| --- | --- | --- | --- |
| 2026-11-27 | Registered; K/P chains started; driver started | `run_state.json`, `G:\20261110\work\batch_logs\` | running |
| 2026-11-28 | Attempt 1 stopped while waiting for the P_1_2 chain. Every evaluate finished, every S/G export failed: `medaka3d.identity_candidate_export` still required names to be withheld before 300 s. P_1_1 bundle failed: the runner treats key `p11` as the original P-1-1 Registration 1--3 inputs (`KeyError: link_config`) | `attempt1_logs/` (export logs, P_1_1 bundle log, `run_state_attempt1.json`); empty run dir renamed `failed_20261128_p11_dispatch__appearance_local60_20261127_p11` | Export now takes a required `--analysis-start-s` (historical drivers pass 300, this one the recording's `preparation_seconds`); P_1_1 runs under key `p11v`/`g_p11v` with the same run ids; driver resumes from `run_state.json`, skipping steps recorded `ok` |
| 2026-11-28 | Attempt 2: all 46 E/G/O/K exports and the whole P_1_1 run `ok`; P_1_2 prepare and P_1_3 bundle failed with `No space left on device` (H:, exFAT, full) | `attempt2_logs/`; state under `superseded.attempt2_disk_full_H` in `run_state.json`; partial runs renamed `failed_20261128_disk_full__*` | The three P_1 staging folders moved to `D:\appearance_staging\` (P_1_1 outputs re-hashed equal to their provenance, which still names the H: path; exFAT allows no junction). This PC's `appearance_staging_dir` is now `D:/appearance_staging`; E/G/O/K runs stay on H:. P_1_2 and P_1_3 rerun from bundle, then the P_1 group |
| 2026-11-28 | Attempt 3: P_1_2/P_1_3 bundle, extract, prepare `ok`; the model thread stopped at G_1_2 (its G export was recorded `absent`, which the resume treated as not done, and looked for the run on D:) | `attempt2_logs/driver_resume2_threadB_crash.log` | Resume skips exports recorded `ok` or `absent`; rerun for P_1_2/P_1_3 train, evaluate, exports and the P_1 group |
| 2026-11-28 | Attempt 3 finished: P_1_2, P_1_3 train/evaluate/exports and the P_1 group `ok` | `run_state.json` (`finished` 12:23:36) | Complete; scored in identity60_20261127_r1 |
