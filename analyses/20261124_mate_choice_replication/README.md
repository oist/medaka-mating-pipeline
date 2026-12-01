# Does the K-1 mate-choice pattern replicate in other trios? (K_1, P_1, E_1, G_1; O_1 pending)

Status: **executed 2026-11-24 (r3, 300-s start); rerun 2026-11-27 with a 60-s
analysis start and O_1 (run `mate_choice_20261127_r4`, the current result).**
The r3 text below the r4 section is kept as the earlier result.
Exploratory and descriptive. O_1 is configured but not analysed: its ID-pass
is in progress (O_1_1 open in the GUI, O_1_2 not started) and O_1_3 has no
review package yet.

## Question

In K_1 the female spent most of her near-male time with one male, from the
start of the recording, and spawned with that male. Does the same pattern
appear in the other trios that have a finished ID-pass: P_1 and E_1 (and G_1,
whose BORIS files hold no behaviour), and later O_1?

Owner: JingyiZou99. Reviewer: supervisor. PR: not opened.
Related hypotheses: [PRIOR_FINDINGS](../../docs/PRIOR_FINDINGS.md) 1.1, 1.3,
1.5, 1.8. This analysis follows the 1.1 re-verification recipe items 3-5
(threshold sweep, block bootstrap, groups outside K). It does not do item 2
(an independent female anchor): F/M1/M2 come from the human ID-pass.

## Inputs, fixed

- Review packages (`<review root>/<recording>/<package>/`): `review_data.npz`
  (`nodes3d_filled`, pectoral node), `id_pass/id_segments.csv` (usable
  segments and the F/M1/M2 naming in each), `id_pass/id_pass_summary.json`,
  `id_pass/human_events.csv`, and the proxy manifest (frame rate).
- BORIS tabular exports from `medaka-mating-pipeline/archive/boris` (branch
  `data/boris-canonical-names-20260113`, where the P_1_2 file carries its
  canonical recording name).
- Every file is pinned by SHA-256 in [inputs.lock.json](inputs.lock.json);
  the run stops on any change. Run on the Molec PC with the review root
  `G:\20261110\review_packages` (a copy of the shared review packages made
  2026-11-10; the K/P/E/G ID-pass files were finished between 2026-11-01 and
  2026-11-10). The bucket was not reachable; nothing here was read from it.
- Settings: [config.toml](config.toml). Code: [mate_choice.py](mate_choice.py).

```powershell
.venv\Scripts\python.exe analyses\20261124_mate_choice_replication\mate_choice.py `
  --review-root G:\20261110\review_packages `
  --boris-root D:\githubdesk\medaka-mating-pipeline\archive\boris `
  --out G:\20261110\work\analyses\mate_choice_replication
```

Outputs (outside Git): `G:\20261110\work\analyses\mate_choice_replication\mate_choice_20261124_r3\`
with `per_recording.csv`, `threshold_sweep.csv`, `bins_3min.csv`,
`poster_bins.csv` (the original K-1 binning, 10 x 210 s from 0 s),
`naming_check__<recording>.csv`, two figures and the provenance record.

## Method

- **Frames.** Only frames inside an ID-pass usable segment count, with the
  segment's naming. Recording time >= 300 s is the analysed window; the
  stretch from the reviewer's analysis start to 300 s is reported separately
  as descriptive only. Unusable, unwatched and missing time stay in the
  printed denominators (`post300_valid_pct`).
- **Association** (the K-1 metric): near-time = frames with the female's
  pectoral node within *d* mm of a male's pectoral node; M1's share =
  near(M1) / (near(M1) + near(M2)). *d* = 30 mm (primary) and 20, 12, 8 mm.
  The 95 % interval resamples whole 60-s blocks (2000 resamples, fixed seed).
- **Time course**: ten 3-min bins over 300-2100 s; a bin with < 10 s of
  near-time is not read for direction.
- **Spawn male**: the male (m1tf / m2tf) of the BORIS wrap that holds the
  BORIS spawn point.
- **Naming check**: for every BORIS male-to-female bout (m1tf / m2tf, any
  behaviour), is the male BORIS names the nearer ID-pass male over the bout's
  usable frames? >= 80 % agreement = names consistent.
- Sensitivity: the same metric on frames where all three pectoral nodes were
  triangulated (`post300_measured`), and on the pre-spawn window.

## Findings

### r4 (2026-11-27): analysis start 60 s, O_1 added

Analysis start 60 s ([decision](../../docs/decisions/2026-11-27-analysis-start-60s.md));
frames before each reviewer's own analysis start (31--91 s) are outside every
ID-pass segment and so are excluded as well. Bins: 11 x 3 min over 60--2040 s.
O_1 pinned (ID-pass finished 2026-11-26/27). Naming check consistent in every
K, P, E and O recording (0.86--1.00).

| Recording | M1 share < 30 mm [95% CI] | preferred (CI excludes 0.5) | spawn male (time) | same | bins favouring other (of 11) |
| --- | --- | --- | --- | --- | --- |
| K_1_1 | 0.19 [0.12, 0.25] | M2 | M2 (496 s) | yes | 0 |
| K_1_2 | 0.15 [0.11, 0.20] | M2 | M2 (819 s) | yes | 0 |
| K_1_3 | 0.27 [0.21, 0.34] | M2 | M2 (733 s) | yes | 1 |
| P_1_1 | 0.82 [0.75, 0.89] | M1 | M1 (637 s) | yes | 0 |
| P_1_2 | 0.75 [0.65, 0.84] | M1 | none | - | 3 |
| P_1_3 | 0.65 [0.54, 0.74] | M1 | M2 (251 s) | **no** | 2 |
| E_1_1 | 0.48 [0.42, 0.55] | none | M1 (1810 s) | - | 5 |
| E_1_2 | 0.54 [0.47, 0.60] | none | M1 (2100 s) | - | 4 |
| E_1_3 | 0.54 [0.46, 0.60] | none | M2 (784 s) | - | 5 |
| O_1_1 | 0.79 [0.71, 0.86] | M1 | M1 (1214 s) | yes | 0 |
| O_1_2 | 0.96 [0.92, 0.98] | M1 | M1 (1642 s) | yes | 0 |
| O_1_3 | 0.95 [0.89, 1.00] | M1 | M1 (387 s) | yes | 0 |
| G_1_1 | 0.66 [0.57, 0.74] | M1 | no BORIS behaviour | - | 4 |
| G_1_2 | 0.76 [0.71, 0.82] | M1 | no BORIS behaviour | - | 0 |
| G_1_3 | 0.59 [0.52, 0.66] | M1 | no BORIS behaviour | - | 3 |

1. **O_1 replicates the K_1 pattern**: one male (M1) is favoured on all three
   days (79--96%), in every readable bin, and is the spawn male on all three
   days; before spawning the share is 0.79 / 0.93 / 0.92.
2. **P_1_3, now inside the window**: the female spawned with M2 at 251 s.
   Between the review start (91 s) and the spawn her near-time went to M2
   (M1 share 0.06, 144 s of valid time); after spawning she associated with M1.
   So the pre-spawn association names the spawn male here; the whole-recording
   share does not.
3. K_1 and P_1_1 unchanged in direction. E_1 still shows no preference on any
   day. G_1_3 now excludes 0.5 narrowly (0.59 [0.52, 0.66]).
4. Of the four trios with spawning (K, P, E, O), the "whole-recording
   preferred male = spawn male" pattern holds in K_1 (3/3) and O_1 (3/3),
   partly in P_1 (1 of 2 spawns; the other matches the pre-spawn association),
   and not in E_1. Descriptive, n = 4 trios.

### r3 (2026-11-24, 300-s start, superseded)

Naming check: ID-pass M1/M2 agree with BORIS m1/m2 in every K, P and E
recording (agreement 0.86-1.00; 7-71 bouts each). So "spawn male" and the
association below are in the same naming within each recording. G_1 has no
BORIS bout to check against.

| Recording | valid after 300 s | M1 share, < 30 mm [95 % CI] | preferred | BORIS spawn male (time) | preferred = spawn male | bins favouring the other male (of 10) | before 300 s (descriptive) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| K_1_1 | 98.1 % | 0.17 [0.10, 0.24] | M2 | M2 (496 s) | yes | 0 | 0.32 |
| K_1_2 | 95.7 % | 0.14 [0.09, 0.20] | M2 | M2 (819 s) | yes | 0 | 0.19 |
| K_1_3 | 94.2 % | 0.26 [0.19, 0.33] | M2 | M2 (733 s) | yes | 1 | 0.36 |
| P_1_1 | 96.4 % | 0.86 [0.80, 0.92] | M1 | M1 (637 s) | yes | 0 | 0.54 |
| P_1_2 | 98.2 % | 0.82 [0.73, 0.89] | M1 | none recorded | - | 1 | 0.41 |
| P_1_3 | 99.4 % | 0.73 [0.65, 0.82] | M1 | M2 (251 s, before 300 s) | **no** | 0 | 0.10 |
| E_1_1 | 96.0 % | 0.48 [0.40, 0.55] | none (CI holds 0.5) | M1 (1810 s) | - | 4 | 0.51 |
| E_1_2 | 98.5 % | 0.54 [0.46, 0.60] | none (CI holds 0.5) | M1 (2100 s, last 10 s) | - | 4 | 0.56 |
| E_1_3 | 96.5 % | 0.54 [0.45, 0.61] | none (CI holds 0.5) | M2 (784 s) | - | 4 | 0.55 |
| G_1_1 | 100.0 % | 0.69 [0.61, 0.78] | M1 | no BORIS behaviour | - | 2 | 0.43 |
| G_1_2 | 99.9 % | 0.76 [0.70, 0.82] | M1 | no BORIS behaviour | - | 0 | 0.70 |
| G_1_3 | 99.9 % | 0.56 [0.48, 0.65] | none (CI holds 0.5) | no BORIS behaviour | - | 3 | 0.70 |

1. **K_1 is reproduced** on the ID-pass data: the female's near-time goes
   to M2 (74-86 %), on all three days, in every 3-min bin but one, already
   before 300 s, and M2 is the spawn male on all three days. The old
   association indices (0.80 / 0.61 / 0.71 for the preferred male) become
   0.83 / 0.86 / 0.74; the direction holds at 8-30 mm.
2. **P_1 shows a strong, stable preference too** (M1, 73-86 %, from the
   first bin after 300 s), but it does not consistently predict the spawn
   male. P_1_1: M1 preferred and M1 spawned. P_1_2: no spawn. **P_1_3: the
   female spawned with M2 at 251 s**; in the descriptive stretch before
   300 s her near-time went to M2 (M1 share 0.10), and after spawning she
   associated with M1 for the rest of the recording. The 300-s rule removes
   the whole pre-spawn period of P_1_3, so this recording cannot test
   "preference before spawning" inside the declared window.
3. **E_1 does not replicate.** No preference on any day (M1 share 0.48-0.54,
   every interval includes 0.5; 4 of 10 bins favour the other male), at
   every threshold from 12 to 30 mm, although the female spawned on all three
   days (M1, M1, M2). In E_1 association time does not identify the spawn
   male.
4. G_1 (no spawn recorded): M1 preferred on days 1-2, no clear preference on
   day 3.
5. Sensitivity: measured-only frames change no share by more than 0.003.
   Restricted to the time between 300 s and the spawn wrap, K keeps M2
   (M1 share 0.30 / 0.17 / 0.17, wide intervals because the windows are
   175-466 s), P_1_1 keeps M1 (0.89), and E stays near 0.5 (0.48, 0.55).

Summary for the question: the K-1 pattern ("one male favoured from the start
and that male is the spawn male") is seen in 1 of 3 other trios with
spawning (P_1, partly: strong stable preference, but one of two spawns went
to the other male), and not in E_1. With n = 3 trios that spawn (K, P, E),
this is descriptive; it does not support a general claim either way.

## Limitations

- Days of one trio are repeated measures of the same fish; the independent
  unit is the trio (n = 4 here: K_1, P_1, E_1, G_1). Whether "M1" is the same
  physical male on different days depends on the reviewer naming males
  consistently across days, which is not checked here; within a recording
  the naming is checked against BORIS.
- The near-time metric counts each male separately; both can be < 30 mm at
  once.
- The spawn male comes from one BORIS spawn point and the wrap holding it;
  P_1_3's BORIS image index of the spawn equals the wrap start (the time
  column, used here, places the spawn 16 s into the wrap).
- G_1 BORIS files hold no behaviour, so G_1 has no naming check and no spawn
  male.
- O_1 is not analysed. When its ID-pass is finished, pin it
  (`--pin 20260109_O_1_1_FCMC ...`) and run under a new `run_id`; O_1_3
  first needs its review package (its m3dfull chain output is on the
  bucket, not on this PC).

## Next step

1. Finish the O_1 ID-pass, pin and rerun (new run_id); O_1's BORIS has a
   spawn in every day (1214 s, 1642 s, 387 s).
2. Decide with the supervisor whether the spawn-male question may use the
   pre-300-s stretch (P_1_3 spawns at 251 s, O_1_3 at 387 s).
3. Align the time course with male-male aggression bouts (PRIOR_FINDINGS 1.8).

## Attempts and changes

| Date | Change or attempt | Evidence/output run | Outcome and next decision |
| --- | --- | --- | --- |
| 2026-11-24 | Registered; 12 recordings pinned; run | `mate_choice_20261124_r1` | completed; the timeline legend hid the P_1_3 before-300 s point |
| 2026-11-24 | Figure only: legend outside the axes, before-300 s drawn as an open circle not joined to the bins | `mate_choice_20261124_r2` | every table identical to r1 (checked with `diff`) |
| 2026-11-24 | Lint-only code changes (formatting, explicit `zip(strict=False)`, line length); rerun | `mate_choice_20261124_r3` | every table identical to r2; r3 is the reported run (its provenance hashes the committed script) |
| 2026-11-27 | Analysis start 300 s -> 60 s (bins 11 x 3 min from 60 s); window names `post300`/`before300` renamed `post_start`/`before_start` in code and outputs; O_1 pinned and analysed | `mate_choice_20261127_r4` | reported result (r4 section of Findings) |
