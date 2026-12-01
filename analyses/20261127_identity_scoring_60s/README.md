# Appearance identity of all five first trials with a 60-s analysis start (registration)

Status: **scored 2026-11-28 (run `identity60_20261127_r1`); registered
2026-11-27 before any score of these runs existed.**

## Question

With the analysis start moved from 300 s to 60 s
([decision](../../docs/decisions/2026-11-27-analysis-start-60s.md)), how
accurate are the appearance candidates S and G on K_1, P_1, E_1, G_1 and O_1
(15 recordings, every ID-pass finished), against the human ID-pass?

Owner: JingyiZou99. Reviewer: supervisor. PR: not opened.
Replaces, for the reported numbers, [20261126_ego_identity_scoring](../20261126_ego_identity_scoring/README.md)
(E/G/O, 300 s) and the six-recording study's K/P scores (300 s, bucket runs).

## Inputs, fixed

- Chains: all fifteen rebuilt on the Molec PC with the same code
  (`G:\20261110\work\c34_microflip\`); K_1 from
  `s16_bottomup_3node_uncapped`, the others from `s14_bottomup_3node_reviewed`.
- Appearance runs: [20261127_appearance_60s](../20261127_appearance_60s/README.md),
  per recording (`appearance_local60_20261127_*`) and per trio
  (`appearance_localgroup60_20261127_*`).
- Review packages, ID-pass, package CSVs, frame times: as in the E/G/O
  scoring; ID-pass archived in `medaka-mating-pipeline/archive/id_pass/`
  (2026-11-27, SHA-256 in its `MANIFEST.json`).

## Method, fixed

The six-recording framework through [run_scoring.py](run_scoring.py) and
[config.toml](config.toml), `[matching]` and `[quantities]` equal to the
study's (checked by script). Two changes, both registered here:

1. `analysis_start_s = 60`.
2. The package-to-chain gate in `build_references.py` counts observed package
   positions only. On all nine E/G/O recordings the positions that found no
   chain slot were exactly the positions the package export interpolated
   across chain gaps (E_1_1: 10,383 of 10,383), so the old gate stopped E_1_1
   for positions that have no chain counterpart by construction.

```powershell
.venv\Scripts\python.exe analyses\20261127_identity_scoring_60s\run_scoring.py references
.venv\Scripts\python.exe analyses\20261127_identity_scoring_60s\run_scoring.py score --variant per_recording --tag per_recording
.venv\Scripts\python.exe analyses\20261127_identity_scoring_60s\run_scoring.py score --variant per_group --tag per_group
.venv\Scripts\python.exe analyses\20261127_identity_scoring_60s\run_scoring.py report --tags per_recording per_group
```

## Limits declared now

- Five trios, three days each; days are repeated measures.
- K_1 and P_1 chains and appearance runs are new local runs, not the bucket
  runs of the six-recording study; differences from its numbers are expected
  from the window change and GPU nondeterminism.
- P_1_1 is scored against the ID-pass only (the Jingyi review is not on this PC).

## Findings

Run `identity60_20261127_r1`, output `G:\20261110\work\identity_scoring_60s\identity60_20261127_r1\`
(`report/summary_table.md`, `report/trio_summary.md`, timelines; figures from
[plot_summary.py](plot_summary.py) in `figures/`). Scored against the human
ID-pass, which is a single review and not ground truth.

1. **14 of 15 recordings meet both thresholds with S and with G** (wrong <= 1 %
   of named time, named >= 90 %), in both variants. G_1_2 has no G candidate.
   Named fraction is >= 97.4 % everywhere (S lowest on O_1_2, 97.4 %).
2. **P_1_2 fails with S and G at 3.17 % wrong**, all of it the male--male
   conflict of 1417--1513 s already described in the six-recording study
   (nine contact episodes, both males exchanged against the review, the female
   always right). It is unresolved: geometry and appearance point to two chain
   exchanges that the review does not record; a video check decides it.
3. **Per trio, wrong share of named time (per-recording encoder, S / G)**:
   K_1 0.02 / 0.05 %, P_1 1.07 / 1.07 %, E_1 0.16 / 0.16 %, G_1 0.00 / 0.00 %
   (G on two recordings), O_1 0.00 / 0.00 %. The chain alone with its first
   names carried (A0) is wrong 29--61 % of named time per trio.
4. **One encoder per trio changes nothing material**: per-group and
   per-recording differ by at most 0.05 percentage points on any recording;
   E_1_1 is the largest difference (S 0.03 against 0.08 %).
5. Other non-zero recordings: E_1_2 0.41 % (one episode), K_1_2 0.04 / 0.12 %,
   E_1_1 0.08 %, K_1_3 0.02 %.

Seeded review ledgers for watching the S naming in `id_pass_gui --ledger-dir`
(medaka-mating-pipeline `scripts/review/appearance_pass.py`): every package
has `appearance_pass_S__appearance_local60_20261127_<rec>/`; the S codes took
the ID-pass names on its first segment with agreement 1.0 in all fifteen.

## Attempts and changes

| Date | Change or attempt | Evidence/output run | Outcome and next decision |
| --- | --- | --- | --- |
| 2026-11-27 | Registered | none | run after the appearance runs finish |
| 2026-11-28 | references, per_recording, per_group, report; P_1 runs read from `D:\appearance_staging` (moved, see the appearance README) | `identity60_20261127_r1` | Findings above; figures by `plot_summary.py` |
| 2026-11-28 | `report` rerun after fixing `report_study.py`, whose recording-name pattern knew only K and P (E/G/O rows read `nan` in `summary_table.md`); numbers unchanged, previous report copied aside before the rerun | `identity60_20261127_r1/report` | Tables name all fifteen recordings |
| 2026-11-28 | P_1_2 per-crop appearance evidence (medaka-mating-pipeline `scripts/review/appearance_evidence.py`, diagnostic centroids reproducing the run's nearest-centroid agreement 0.9961/0.9922/0.9918): from 1417.1 s to 1512.5 s the crop majority votes name ID_1 = M1 and ID_2 = M2 in every 0.25-s bin with votes on both males, the reverse of the ID-pass; both edges sit on male-male contacts (about 10 mm apart). Figure: `<package>/appearance/appearance_local60_20261127_p12/figures/20260113_P_1_2_FCMC_1395-1535s.png`. Under the same vote rule the other fourteen recordings have 0-6 disagreements of 0.5-8 s each | `G:\20261110\review_packages\20260113_P_1_2_FCMC\...\appearance\` | Still unresolved: appearance is consistent and strong, but the ID-pass is the human reference; a video check of the two contacts in the correction GUI (`id_pass_gui --appearance`, key A or V) decides it |
