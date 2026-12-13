# Who drives female-male approaches, and how does the female respond to courtship?

Status: **registered 2026-12-08 before any number of this configuration existed; run
2026-12-08 (`approach_20261208_r2`, the reported run).** Exploratory and descriptive.

## Question

The association share (time the female's pectoral node is < 30 mm from each male,
[mate_choice_replication](../20261124_mate_choice_replication/README.md) r4) counts time
together. It cannot tell whether the female seeks a male or a male follows her. Two
follow-up questions:

- **1.3 Approach and departure.** When the female and a male come within 30 mm, which of
  the two moved to close the distance? When they separate, which one moved away? If the
  female leads approaches to the preferred male and does not leave him, the association
  is more likely to be her choice.
- **1.2 Response to courtship.** After each BORIS male-to-female courtship bout, does the
  female stay, leave, or go on to a wrap, and does this differ between the two males?

Owner: JingyiZou99. Reviewer: supervisor. PR: not opened.

## Inputs, fixed

- The recordings, review packages, BORIS files and SHA-256 pins of
  `analyses/20261124_mate_choice_replication` (`config.toml`, `inputs.lock.json`). The
  run stops if any input differs from its pin. Nothing is re-pinned here.
- The preferred male of each recording: `preferred_male` in that analysis's r4 output
  `mate_choice_20261127_r4/per_recording.csv`, pinned by hash in [config.toml](config.toml).
- Recordings: K_1, P_1, E_1, O_1 (12 recordings, ID-pass and BORIS), and G_1 (3
  recordings, ID-pass, no BORIS behaviour, so in 1.3 only). H_1 and N_1 have no ID-pass
  yet. N_1_2 and N_1_3 also have no BORIS file.
- Settings: [config.toml](config.toml). Code: [approach_initiative.py](approach_initiative.py).
  Synthetic checks of the event logic: [check_approach.py](check_approach.py).

```powershell
.venv\Scripts\python.exe analyses\20261208_approach_initiative\check_approach.py
.venv\Scripts\python.exe analyses\20261208_approach_initiative\approach_initiative.py `
  --review-root G:\20261110\review_packages `
  --boris-root D:\githubdesk\medaka-mating-pipeline\archive\boris `
  --association-csv G:\20261110\work\analyses\mate_choice_replication\mate_choice_20261127_r4\per_recording.csv `
  --out G:\20261110\work\analyses\approach_initiative
```

Outputs (outside Git): `G:\20261110\work\analyses\approach_initiative\approach_20261208_r2\`:
`events.csv` (every approach and departure), `close_bouts.csv`, `courtship_response.csv`
(every BORIS courtship bout), `per_male_approach.csv`, `per_male_courtship.csv`,
`speeds.csv`, `status.csv`, `approach_and_courtship.png` and the provenance record.

## Method, fixed

Positions: the 3D pectoral node (`nodes3d_filled`) of F, M1 and M2, named by the ID-pass
segment that holds each frame. Frames outside usable segments are not used. Only events
at or after 60 s count (the r4 coverage start).

**1.3 Close bouts and crossings.**
- A close bout of a female-male pair is a run of frames with distance < 30 mm. Two runs
  are one bout when the apart stretch between them is shorter than 0.5 s, fully usable,
  and inside one ID-pass segment. This stops jitter around 30 mm from creating events.
- The first frame of a bout is an **approach**; the first frame after it is a
  **departure**. A crossing is observed only if the frame on its other side is usable and
  in the same segment.
- **Who led.** In the window of +- 0.5 s around the crossing, each frame step is split
  between the two fish: the female's movement along the unit vector from her to the male,
  and the male's movement along the unit vector from him to her. The two parts add up to
  the change in distance (to first order). For an approach, the fish that moved more
  toward the other led. For a departure, the fish that moved more away led. The window
  must be fully usable and inside one segment, otherwise the event is counted as
  unscored.
- Per recording and male: number of bouts, close time, the female-led share of
  approaches and of departures with a 95 % Wilson interval, and the median bout length
  after female-led vs male-led approaches.
- Sensitivity: windows of +- 0.25 s and +- 1.0 s; events whose window holds only measured
  (not filled) positions.

**1.2 Female response to courtship.**
- Bouts: BORIS male-to-female (`m1tf`, `m2tf`) state events of behaviour courtship (K, E,
  O ethograms) or quick circle / incomplete qc (P ethogram), starting at or after 60 s.
  BORIS m1/m2 are the ID-pass M1/M2; r4's naming check found them consistent in every
  K, P, E and O recording (0.86-1.00).
- Each bout is followed from its start to its end + 1 s. Outcome, first rule that
  applies:
  1. `unscorable`: fewer than 80 % of the window frames are usable;
  2. `wrap`: the same male starts a BORIS wrap in the window;
  3. `female_left` / `male_left`: the first departure from that male in the window, by
     who led it (1.3); `left_unscored` if that departure is unscored;
  4. `stayed`: the pair is < 30 mm at some point and does not separate;
  5. `never_close`: the pair is never < 30 mm in the window.
- Also per bout: the female's total movement away from the male and the male's movement
  toward her during the bout (usable steps only).
- Per recording and male: outcome counts and the share of `female_left` among decided
  bouts (`wrap` + `female_left` + `male_left` + `stayed`), with a 95 % Wilson interval.

**Preferred male.** `preferred_male` from r4 (the male with the larger < 30 mm share after
60 s). In E_1 the r4 interval includes 0.5, so "preferred" there carries no preference.

## Limits declared now

- Who moved is measured from 3D pectoral positions only; heading and body posture are not
  used. Quick circles are male movement around the female, so male-led departures during
  courtship are expected and do not mean the female stayed willingly.
- Events within a recording are not independent (repeated approaches by the same pair).
  The Wilson interval treats them as independent and is therefore too narrow. The
  independent unit is the trio; days are repeated measures.
- Filled (interpolated) positions are used where a node was not triangulated. Close
  contact is where filling is most frequent; the measured-only sensitivity shows its
  effect.
- The K_1 packages come from the uncapped detection run, the others from the run capped at
  6 instances (see the mate-choice README).

## Findings

> **Wording correction, 2026-12-09.** "Preferred male" below means only the male with the
> larger < 30 mm association share in r4. It is not a mate choice: it is defined in
> recordings without spawning (P_1_2, G_1) and in P_1_3, E_1_1 and E_1_3 it is not the
> male the female spawned with. The spawn-male regrouping (next section) replaces it for
> any statement about choice; the tables below are kept as run.

Run `approach_20261208_r2`, 15 recordings, 10,884 crossing events after 60 s, 98.6 % of
them scored (window usable). "pref" = preferred male (larger < 30 mm share in r4),
"other" = the other male. Female-led shares, +- 0.5 s window:

| Recording | approaches F-led, pref / other | departures F-led, pref / other | close bouts, pref / other | median speed F / M1 / M2 (mm/s) |
| --- | --- | --- | --- | --- |
| K_1_1 | 0.01 / 0.04 | 0.84 / 0.92 | 309 / 117 | 23 / 55 / 43 |
| K_1_2 | 0.01 / 0.03 | 0.80 / 0.87 | 352 / 149 | 25 / 57 / 48 |
| K_1_3 | 0.01 / 0.04 | 0.86 / 0.91 | 348 / 178 | 26 / 63 / 55 |
| P_1_1 | 0.08 / 0.19 | 0.75 / 0.64 | 190 / 82 | 23 / 36 / 28 |
| P_1_2 | 0.10 / 0.13 | 0.84 / 0.56 | 208 / 94 | 18 / 27 / 30 |
| P_1_3 | 0.04 / 0.10 | 0.81 / 0.65 | 190 / 105 | 20 / 38 / 38 |
| E_1_1 | 0.12 / 0.10 | 0.78 / 0.87 | 272 / 257 | 42 / 50 / 50 |
| E_1_2 | 0.07 / 0.06 | 0.84 / 0.82 | 257 / 244 | 42 / 53 / 52 |
| E_1_3 | 0.06 / 0.04 | 0.82 / 0.72 | 188 / 221 | 28 / 47 / 43 |
| O_1_1 | 0.05 / 0.24 | 0.70 / 0.68 | 265 / 111 | 22 / 42 / 30 |
| O_1_2 | 0.08 / 0.38 | 0.58 / 0.29 | 162 / 22 | 24 / 36 / 18 |
| O_1_3 | 0.08 / 0.13 | 0.56 / 0.25 | 133 / 8 | 19 / 37 / 11 |
| G_1_1 | 0.67 / 0.56 | 0.61 / 0.65 | 219 / 141 | 44 / 36 / 30 |
| G_1_2 | 0.71 / 0.69 | 0.58 / 0.57 | 309 / 120 | 38 / 28 / 24 |
| G_1_3 | 0.62 / 0.63 | 0.62 / 0.60 | 176 / 122 | 40 / 31 / 27 |

Every share moves by at most a few points with a +- 0.25 s or +- 1.0 s window or with
measured-only windows (`per_male_approach.csv`), except where the other male has fewer
than 25 events (O_1_2, O_1_3).

1. **In K, P, E and O the males make the approaches.** The female led 1-12 % of
   approaches to the preferred male and 3-38 % to the other. She swims at about half the
   males' speed (median 18-42 mm/s; males 27-63, except the rarely-close M2 of O_1_2 and
   O_1_3 at 18 and 11), which explains part of this, but not shares as low as 1 % in K_1.
2. **The female leads most departures** (56-92 % in every pair with at least 25 events;
   the exceptions are O_1's other male, 8 and 21 events), although she is the slower fish. The
   pattern is "a male comes, the female moves away".
3. **The female does not lead approaches to the preferred male more often.** In K, P and
   O her share of approaches is *lower* for the preferred male than for the other. The
   preferred male instead comes close far more often (close bouts 1.8-17 times the other
   male's in K, P and O). In these trios the association share therefore follows which
   male approaches her more; this analysis gives no sign that she seeks him. Departures
   do not separate the males consistently (K: she leaves the other male slightly more;
   P and O: she leaves the preferred male more). In E_1, where r4 found no preference,
   the two males do not differ on any measure.
4. **G_1 does not fit.** The female leads about 60-70 % of approaches to both males, and
   she is *faster* than both males (38-44 vs 24-36 mm/s), the reverse of every other
   trio. Either G_1 behaves differently (its BORIS files hold no behaviour, so there is
   no independent record of it), or the role named F in the G_1 ID-pass is not the
   female. **Do not read G_1 until its F is checked on video.**

**1.2 Female response to courtship** (`per_male_courtship.csv`). BORIS courtship comes
almost only from the preferred male (K 36-51 bouts vs 1-4, O 13-21 vs 0, P 11-13 vs 1-5),
so a comparison between the two males is not possible: the other male has at most 5
bouts in any recording. For the preferred male's courtship:

| Trio | decided bouts | stayed | female left | male left | wrap within 1 s |
| --- | --- | --- | --- | --- | --- |
| K_1 (3 days) | 128 | 89 (70 %) | 28 (22 %) | 10 | 1 |
| P_1 (3 days) | 35 | 23 (66 %) | 8 (23 %) | 4 | 0 |
| O_1 (3 days) | 50 | 46 (92 %) | 3 (6 %) | 1 | 0 |
| E_1 (3 days, pref. not significant) | 10 | 4 | 5 | 0 | 1 |

5. During and just after the preferred male's courtship the female mostly stays within
   30 mm (66-92 % in K, P, O); she leaves in 6-23 % of bouts. In E_1 she left half of
   the 10 decided bouts. Wraps rarely start within 1 s of a courtship bout's end, so
   this window does not measure acceptance; the time from courtship to wrap would.
6. Together with point 3: the female moves away from most approaches (point 2), but
   tolerates the preferred male's courtship. That reads more like the female accepting
   or tolerating a persistent male than like her seeking him. This is descriptive,
   n = 4 trios.

## By spawn male and period, normalised by time (post hoc, 2026-12-09)

Added after the r2 results were seen, so it is exploratory. `spawn_split.py` regroups the
r2 events (none recomputed) and adds time-normalised measures from the same pinned
positions. Output (outside Git): `G:\20261110\work\analyses\approach_initiative\approach_20261208_r2_by_period\`
(`per_male.csv`, `per_period.csv`, `spawn_periods.csv`, `spawn_vs_no_spawn_*.csv`,
`by_period.png`, `courtship_response.png`, `spawn_vs_no_spawn.png`).

- Male role: spawn male (the male of the BORIS wrap that holds the spawn point; matches r4
  in all 11 spawned recordings) / non-spawn male. Recordings without spawn (P_1_2, G_1 x3)
  keep M1 / M2.
- Period: `before` = 60 s to the start of the spawning wrap, `after` = from its end, the
  wrap itself left out; `no_spawn` = 60 s to the end. The `before` periods last 175 s
  (P_1_3) to 2030 s (E_1_2); E_1_2 spawns at the end of the recording and has no `after`.
- Normalisation: close time as a share of the pair's tracked time, close bouts per tracked
  minute, BORIS courtship bouts per minute of the period, median speeds within the period.
  Who-led and courtship outcomes are shares of events already.
- G_1 BORIS files hold only a "Ready" point (and one "Jerk"), no courtship or wrap, so G_1
  has no courtship rate (not zero). G_1's "no spawn" status is the experimenter's record,
  not BORIS. The experimenter confirmed on 2026-12-09 that G_1's F is the female.

7. **Males lead approaches in every period**, to spawn and non-spawn males alike (A, B
   rows of `by_period.png`).
8. **Before spawning the spawn male is near the female far more, per unit time**, in K, P
   and O: 17-45 % of tracked time within 30 mm vs 1-12 % for the non-spawn male, and 4.7-13
   vs 0.4-6 close bouts per tracked minute. **E_1 is the exception**: both males 15-21 %
   and 6-9 bouts per minute on all three days.
9. **Before spawning only the spawn male courts** (BORIS, 0.07-1.4 bouts per minute; the
   non-spawn male at most 0.07). The non-spawn male's courtship appears after spawning
   (up to 0.42 per minute).
10. Female response to courtship (`courtship_response.png`): she stayed through 62 % of
    the spawn male's pre-spawning courtship in K (n = 29), 50 % in P (10), 43 % in E (7),
    100 % in O (23). P_1_2 (no spawn): 82 % for M1 (11). Small n except K.

**Spawned vs not spawned** (`spawn_vs_no_spawn.png`, `spawn_vs_no_spawn_tests.csv`).
Spawned recordings contribute their `before` period, recordings without spawn the whole
recording. Exact two-sided Mann-Whitney on recordings (11 vs 4; treats days of one trio as
independent, so it overstates the evidence) and G_1's rank among the five trio means (one
non-spawning trio, so no trio-level test can reach p < 0.4).

| Measure | spawned | no spawn | p (recordings) | G_1 rank of 5 | P_1_2 |
| --- | --- | --- | --- | --- | --- |
| approaches led by the female | 10 % | 52 % | 0.026 | 1 (highest) | 11 % (P spawned days 22, 14 %) |
| departures led by the female | 77 % | 64 % | 0.078 | 5 (lowest) | 76 % |
| time within 30 mm of a male | 36 % | 22 % | 0.056 | 5 (lowest) | 35 % |
| close bouts per tracked minute | 13.1 | 10.3 | 0.14 | 4 | 9.0 |
| close time with the nearer male | 75 % | 69 % | 0.49 | 4 | 75 % |
| female / male speed | 0.81 | 1.21 | 0.14 | 1 (highest) | 0.64 |

11. **The differences between spawned and non-spawned recordings come from G_1.** P_1_2,
    the non-spawning day of a spawning trio, sits with P_1's spawning days on every
    measure. In G_1, which never spawned, the female leads most approaches, swims faster
    than the males, and spends the least time near either male of any trio. With one
    non-spawning trio this is a description of G_1, not a test of spawning.
12. Courtship cannot be compared between spawned and non-spawned recordings (G_1 has no
    BORIS courtship annotation; P_1_2 is a single recording).

## Next step

1. G_1's F identity: confirmed by the experimenter on 2026-12-09 (finding 4's caution is lifted). Annotating G_1 in BORIS would allow the courtship comparison.
2. A chance level for "who led": the female-led share expected from the speeds alone
   (for example, by pairing the female's movement with a male's movement from another
   time). Without it, point 1 is a comparison against 50 %, not against chance.
3. Time from courtship to wrap and to spawning, per male (replaces the 1-s window of
   1.2 as a measure of acceptance).
4. Add H_1 and N_1 when their ID-pass is finished (pin in the mate-choice analysis first).
5. Day-to-day consistency within each trio (F/M1/M2 naming is consistent across days).

## Attempts and changes

| Date | Change or attempt | Evidence/output run | Outcome and next decision |
| --- | --- | --- | --- |
| 2026-12-08 | Registered; synthetic checks pass (4 of 4) | `check_approach.py` | run next |
| 2026-12-08 | First run | `approach_20261208_r1` | completed; the female is much slower than the males in K, P, E, O and faster in G_1, which the tables did not show |
| 2026-12-08 | Added `speeds.csv` (median and mean speed of each fish, 0.1-s steps after 60 s); no other change; rerun | `approach_20261208_r2` | every r1 table byte-identical in r2 (checked with `cmp`); r2 is the reported run |
| 2026-12-09 | Summary figure of r2 (`plot_summary.py`) | `approach_20261208_r2_figures/summary.png` | its "preferred male" label is the association label, not a choice; superseded by the spawn split |
| 2026-12-09 | Post hoc regrouping by spawn male and before / after the spawning wrap (`spawn_split.py`) | `approach_20261208_r2_spawn_split` | spawn male matches r4 in all 11 spawned recordings; findings 7-10 |
| 2026-12-09 | Panel F (no-spawn recordings, M1 vs M2) replaced by a spawned vs no-spawn comparison: role-free measures, Mann-Whitney on recordings and G_1's trio rank (`spawn_split.py`, rerun into the same folder) | `approach_20261208_r2_spawn_split` | finding 11: every difference comes from G_1; check G_1's F on video first |
| 2026-12-09 | Normalised by time (close time share of tracked time, bouts per tracked minute, courtship per minute, speeds per period); G_1 and P_1_2 added to the per-period figure; `spawn_split.py` now reads positions (`--review-root`) | `approach_20261208_r2_by_period` | supersedes `approach_20261208_r2_spawn_split` (raw counts); findings 7-12 |
