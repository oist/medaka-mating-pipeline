# How accurate are the rerun appearance identities on E_1, G_1 and O_1? (registration)

Status: **registered 2026-11-26 before any score of these runs existed.**
Supersedes [20261124_e1_g1_identity_scoring](../20261124_e1_g1_identity_scoring/README.md),
which was never run: its inputs were on the bucket, which this PC cannot reach.

## Question

The appearance candidates S and G were rerun on the Molec PC from locally
rebuilt chains, with the K_1/P_1 procedure (one encoder per recording, then one
per trio; [20261125_local_appearance_rerun](../20261125_local_appearance_rerun/README.md)).
No step of that run read a human reference. Against the finished ID-pass
reviews, how often are these candidates right, and how much do they name?
This adds three trios (E, G, O) to the two (K, P) scored by the
[six-recording study](../20261108_six_recording_identity/README.md).

Owner: JingyiZou99. Reviewer: supervisor. PR: not opened.

## Method, fixed

Exactly the six-recording study's registered framework and quantities, run
unchanged through [run_scoring.py](run_scoring.py) with [config.toml](config.toml).
Its `[matching]` and `[quantities]` were checked equal to the study's by
script; `[chain]` and `[package]` equal it apart from the `20261110/` prefix
of this PC's layout. Both variants, as in the study's phases 2 and 3:

```powershell
.venv\Scripts\python.exe analyses\20261126_ego_identity_scoring\run_scoring.py references
.venv\Scripts\python.exe analyses\20261126_ego_identity_scoring\run_scoring.py score --variant per_recording --tag per_recording
.venv\Scripts\python.exe analyses\20261126_ego_identity_scoring\run_scoring.py score --variant per_group --tag per_group
.venv\Scripts\python.exe analyses\20261126_ego_identity_scoring\run_scoring.py report --tags per_recording per_group
```

Output: `G:\20261110\work\ego_identity_scoring\ego_identity_20261126_r1\`.

## Inputs, fixed

| Input | Location on this PC |
| --- | --- |
| Chain | `G:\20261110\work\c34_microflip\<rec>__chain-c28-c33-c30v4-c34\`, rebuilt 2026-11-25/26 |
| Appearance runs | `H:\appearance_staging\<rec>\appearance_local_20261125_*` (per recording), `appearance_localgroup_20261125_*` (per trio) |
| Review packages, ID-pass | `G:\20261110\review_packages\<rec>\s14_bottomup_3node_reviewed_m3dfull\` |
| Package CSV | `G:\20261110\reconstruction_3d\<rec>\s14_bottomup_3node_reviewed_m3dfull\` |
| Frame times | `G:\videos_raw\<rec>\top_cam\frametimes.npy` |

ID-pass state when registered: E_1_1--3, G_1_1--3, O_1_1, O_1_2 at 100%
watched. Their ledgers were copied, with SHA-256 checked, to
`H:\medaka_human_labels_backup\20261126_id_pass\` (`manifest.json`). The E_1
and G_1 ledgers equal the 2026-11-24 backup; O_1_1 changed after it (its
review was then unfinished).

## Limits declared now

- O_1_3 is left out: its ID-pass is at 61%. O_1 is two recordings here.
- The review packages of E_1, G_1, O_1_1 and O_1_2 were built from the bucket
  chains; the scored chains were rebuilt here. `build_references` reads the
  review onto the chain by position (`same_slot_max_mm = 1.0`) and stops if
  fewer than 99.5% of the package positions find a slot. The E_1 and G_1
  bucket chains predate the `3b5b64e` adapter repair, so a stop there is a
  possible outcome, not a failure of the candidates.
- E_1/E_2 and G_1/G_2 are the same trios; days are repeated measures. Three
  trios, not eight independent units.
- G is not produced for G_1_1 and G_1_2 (either variant); G is scored where it
  exists.
- The ID-pass names males by the reviewer's judgement; the scorer compares
  partitions and reports naming separately, as in the six-recording study.

## Findings

Run `ego_identity_20261126_r2`, seven recordings (E_1_1 not scored, see
Attempts). Scored time is after the first 300 s; "named" is the fraction of
review-known fish-seconds a candidate names, "wrong" is of the named ones.
Registered thresholds: wrong/named <= 1%, named >= 90%.

| Recording | S named | S wrong/named | G named | G wrong/named |
| --- | --- | --- | --- | --- |
| E_1_2 | 99.66% | 0.46% (24.6 fish-s) | 99.68% | 0.46% |
| E_1_3 | 99.92% | 0 | 99.95% | 0 |
| G_1_1 | 100.00% | 0 | not produced | |
| G_1_2 | 100.00% | 0 | not produced | |
| G_1_3 | 100.00% | 0 | 100.00% | 0 |
| O_1_1 | 100.00% | 0 | 99.62% | 0 |
| O_1_2 | 97.02% | 0 | 98.08% | 0 |

(per-recording encoders; `scores/per_recording/summary_table.csv`.)

- S meets both thresholds in all seven recordings, in both variants; G in
  all five where it exists. The only wrong naming is E_1_2's 24.6 fish-s, one
  wrong-male contact episode out of 265, the same in S and G and in both
  variants.
- The per-trio encoders give the same S scores to the reported precision as
  the per-recording encoders, and G within about 1 fish-s. On these trios the
  extra pooled training changed nothing measurable.
- A0 (first-segment names carried by slot) is wrong for 65% (E_1), 15%
  (G_1) and 28% (O_1) of named time, so the chain alone does not keep the
  identities; the appearance candidates carry the result.
- Limits: two or three days per trio, three trios, repeated measures; E_1_1
  is unscored and O_1_3 unreviewed. `report/summary_table.md` prints `nan` in
  its Recording column (a display defect of the study's `report_study.py`,
  not changed here); the CSVs under `scores/` carry the names.

## Attempts and changes

| Date | Change or attempt | Evidence/output run | Outcome and next decision |
| --- | --- | --- | --- |
| 2026-11-26 | Registered; config checked against the study's; ID-pass backed up | `H:\medaka_human_labels_backup\20261126_id_pass\manifest.json` | run references |
| 2026-11-26 | r1 `references` stopped at E_1_1: 0.9900 of its package positions find a slot of the rebuilt chain within 1 mm, under the registered 0.995. Diagnosed without changing the gate: all other seven recordings 0.9975--0.9990; every package CSV equals its manifest's hash | `ego_identity_20261126_r1/references/` (partial, kept) | gate kept; r2 leaves E_1_1 out |
| 2026-11-26 | r2: E_1_1 removed from `[recordings]` and `[groups]`; references, both variants, report | `G:\20261110\work\ego_identity_scoring\ego_identity_20261126_r2\` | see Findings. E_1_1 needs a decision: a package rebuilt on the new chain needs a fresh ID-pass, or the bucket chain, or a recorded change of the gate |
| 2026-11-27 | O_1_3 ID-pass reached 100% watched (session ended 18:03; backup `H:\medaka_human_labels_backup\20261127_id_pass_O_1_3\`, SHA-256 checked). r3 = r2 plus O_1_3; all steps exit 0 | `G:\20261110\work\ego_identity_scoring\ego_identity_20261127_r3\` | O_1_3: S named 99.997%, G 99.998%, 0 wrong (both variants); A0 wrong 86%. O_1 trio (3 recordings): S 99.0% named, 0 wrong, 394/395 contact episodes correct, 1 withheld; G 99.2%, 0 wrong |
| 2026-11-27 | Summary figures ([plot_summary.py](plot_summary.py)): per-recording named and wrong shares of S and G for K_1/P_1 (values copied from the six-recording README, phase 2) and E_1/G_1/O_1 (r3); wrong share of A0 versus S and G per E/G/O trio | `ego_identity_20261127_r3/figures/` (`summary_values.csv`, two PNG) | descriptive only |
