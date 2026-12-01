# Where do the quick-circle / attack detectors fail? (K-1, P-1)

Status 2026-11-24: detectors reproduced, candidates and sweep written, **blind review not
started**. Findings below are label-free descriptions and a BORIS-based parameter sweep; what
the disagreements *are* is decided by the review.

## Question

For K_1 and P_1, the v8 continuous detectors (G8+rot for quick circle, G8+seq for attack) and
BORIS disagree on many bouts. In which scenes do false alarms (FP) and misses (FN) occur, and
are they the annotation's criterion (stricter or different from what the machine learned) or
something else (tracking, other behaviours, timing)? Then: which detector parameters to use.

## Steps and commands (Molec PC, data on `G:\20261110`)

`configs/paths.Molec.toml` (untracked, this machine only) points the review root at
`G:\20261110\review_packages` and the runs folder at `G:\20261110\runs`.

```powershell
# 1. frame scores of the v8 G8 detectors (5 min): out-of-sample for every recording
.venv\Scripts\python.exe -m scripts.analysis.behavior_g8 --run-name 20261124_g8_fpfn
# 2. disagreement list + review queue, and the BORIS-based parameter sweep
$RUN = "G:\20261110\runs\behavior_features\outputs\20261124_g8_fpfn"
.venv\Scripts\python.exe -m scripts.analysis.behavior_fpfn candidates --run $RUN
.venv\Scripts\python.exe -m scripts.analysis.behavior_fpfn sweep --run $RUN
# 3. blind review (any PC with the review environment and the proxies)
.venv-review\Scripts\python.exe -m scripts.analysis.behavior_fpfn_gui --run $RUN [--target qc|att]
# 4. after (part of) the review
.venv\Scripts\python.exe -m scripts.analysis.behavior_fpfn summary --run $RUN
```

`scripts/analysis/review_fpfn.ps1` starts step 3.

### 1. Detectors (`behavior_g8.py`)

The G8 path of `20261110_KP_trio_focalB_discrete_continuous_v8.ipynb`, verbatim: same
recordings, v3b cleaning, variables, `HistGradientBoostingClassifier` settings and class weights
(qc none, attack balanced), smoothing (124 / 5 frames) and train-F1 threshold. Training
recordings K_1_1, K_1_2, P_1_1, P_1_2 get cross-fitted scores (each from a model fitted on the
other three); K_1_3 and P_1_3 get the model fitted on all four. **The reproduction is exact:**
cross-fitted train F1 / threshold qc 0.479 / 0.1720, attack 0.434 / 0.8309, and the per-recording
AP (qc K_1_3 0.511, P_1_3 0.608; attack K_1_3 0.473) equal the numbers v8 printed. Repeated
days of one trio are on both sides of the split, as in v8.

### 2. Candidates (`behavior_fpfn.py candidates`)

Per recording and pair (qc: M1->F and M2->F; attack: M1<->M2), with v8's bookkeeping:

| kind | meaning | qc | attack |
| --- | --- | --- | --- |
| FN | BORIS bout, < 50 % of its usable frames detected | 83 | 36 |
| FP | machine run on no BORIS frame of the class, >= 1 "none" frame (v8 false alarm) | 175 | 145 |
| FP_other | machine run only on frames BORIS gives another behaviour of the pair (not scored in v8) | 18 | 50 |
| TP | found BORIS bout (20 per target enter the queue as blind controls) | 98 | 73 |

The review queue holds 537 items (all FP and FN, up to 40 FP_other and 20 TP per target),
shuffled per target and interleaved, so any prefix is a balanced sample. Each candidate carries
label-free context (pair distances, speeds, rotation, blocked share) and the BORIS bouts within
1 s.

### 3. Review GUI (`behavior_fpfn_gui.py`)

2026-11-28 changes: names are the ID-pass ledger replayed frame by frame (`scripts/review/id_names.py`),
so every fish has its name on every frame; frames outside the ID-pass usable segments show the name
thin and with `?` (`M1?`: the reviewer's name, not certified there) instead of a grey `?` with no
name (35% of the first queued item, att-K_1_2-0-65811, was drawn that way before). A 3D view (the
three fish, 0.5 s trails, the distance of the ringed pair) sits beside the three cameras, which zoom
onto the ringed fish (Z: whole tank). The timeline shows whether the names are certified and, once
revealed, the machine's smoothed score with its threshold, machine-positive frames and the BORIS
frames. **Browse mode** (B or `--browse`) shows the verdicts at once and filters the queue by target,
kind (FP / FN / FP_other / TP), recording and reviewed state: for looking at what the machine's and
BORIS's false positives and negatives look like. Answers saved there carry `blind = 0` and are left
out of the counts. A panel counts, among reviewed items, TP / FP / FN / TN of the machine and of BORIS
against the blind reviewer (`behavior_fpfn.error_table`, also in `summary.md`); the queue is
disagreement-enriched, so these are counts, not rates.

Blind first: the clip (interval +- 1 s, three full-rate proxy views at real time, 1x fixed; F red /
M1 blue / M2 green from the ID-pass, the two fish in the question ringed, yellow border = interval)
is shown with the question only. Keys 1-5: yes clear / yes incomplete-borderline / no, another
interaction (which) / no, nothing / cannot judge - always about the two ringed fish as seen, since
a name can be wrong. Then the machine's and BORIS's verdicts are revealed and Enter saves; a note
is optional. The scene and the causes (distances, speeds, contact, third fish, tracking and naming
errors against the ID-pass, timing against BORIS) are computed from the data, not asked of the
reviewer (2026-11-27: the scene-tag step was removed; 21 items saved before carry no tags). Labels: `<run>/fpfn/review_labels.csv` (rewritten atomically at every save) and
the append-only `review_labels.log.jsonl`. **These are human-made data: copy them to the shared
asset storage after each session.**

How the answers are read (`summary`): FP judged "yes" = BORIS missed it (annotation incomplete
or criterion); "partial" = borderline, a criterion question; "other" = the machine confused
another interaction; "none" = machine noise. FN judged "yes" = machine missed a clear
behaviour; "other"/"none" = the BORIS label is doubtful. The sweep is then repeated with FP
judged yes/partial added as positives and FN judged other/none removed.

## Findings before the review (descriptive; BORIS as reference)

- At v8's setting the detectors find 98/181 quick-circle bouts (K 85/137, **P 13/44**) at 0.49
  false-alarm runs per pair-minute, and 73/109 attack bouts at 0.78 per pair-minute.
- **False alarms concentrate in K**: quick circle 143 of 175 FP, attack 105 of 145 FP. K and P
  use different ethograms (K: Courtship / Dash; P: quick circle, incomplete qc / attack,
  attempted att). Whether K's annotation is narrower is a question for the review.
- **Most false alarms are short.** 129 of 175 quick-circle FP last < 1 s (found bouts: median
  1.57 s); 96 of 145 attack FP last < 0.06 s (10 frames).
- **Another behaviour underneath**: 50 attack detections lie on BORIS follow (45) / chase (14)
  bouts, 18 quick-circle detections on follow. v8 did not score these.
- Quick-circle misses have the male further from the female than found bouts (median 15 vs
  11 mm; closest 5.8 vs 3.4 mm) and a maximum score just under the threshold (median 0.13 vs
  0.172).

### Parameter sweep (BORIS reference, `fpfn/sweep_*.csv`, `sweep_boris.png`)

Threshold x0.4-x2.5, score smoothing, a minimum run duration and a merge gap, all on the stored
out-of-sample raw scores. Settings chosen on the four training recordings, checked on K_1_3 +
P_1_3:

| target | setting (chosen on train) | train bouts / FA per pair-min | held-out bouts / FA per pair-min |
| --- | --- | --- | --- |
| qc | v8 (smooth 124, x1.0, no minimum) | 63/115, 0.514 | 35/66, 0.425 |
| qc | smooth 248, x1.0, min run 1.0 s, merge 0.5 s | 66/115, 0.162 | 34/66, **0.104** |
| qc | smooth 248, x0.4, min run 1.0 s, merge 0.5 s | 83/115, 0.451 | **49/66**, 0.415 |
| attack | v8 (smooth 5, x1.0, no minimum) | 37/64, 0.699 | 36/45, 0.940 |
| attack | v8 + min run 0.03 s | 36/64, 0.397 | 36/45, **0.594** |
| attack | smooth 3, x0.877, min run 0.06 s | 37/64, 0.262 | 35/45, **0.511** |

A minimum run duration removes most false alarms at no loss of found bouts on held-out data;
for quick circle, a longer smoothing plus the minimum also allows a much lower threshold (+14
held-out bouts at the same false-alarm rate). These are proposals against BORIS: if the review
finds that many short "false alarms" are real behaviours BORIS did not mark, the trade-off
changes; rerun `summary` after the review before adopting a setting. Only two groups, so a
setting chosen here is not validated on a new trio (E_1 is the next test).

## Outputs

`G:\20261110\runs\behavior_features\outputs\20261124_g8_fpfn\`: `scores__<recording>.npz`
(frame scores, labels, context), `thresholds.json` (with the reproduction check),
`provenance.json` (input hashes incl. BORIS files and ID-pass ledgers), `fpfn/candidates.csv`,
`fpfn/candidates_meta.json`, `fpfn/sweep_per_recording.csv`, `fpfn/sweep_summary.csv`,
`fpfn/sweep_boris.png`; after the review `fpfn/review_labels.csv` and `fpfn/summary*`.

The scores were written by `behavior_g8.py` before lint-only edits (unused imports, explicit
`check=False`); the computation is unchanged.
