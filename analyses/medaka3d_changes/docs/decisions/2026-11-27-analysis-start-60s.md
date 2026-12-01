# 2026-11-27: analysis start 60 s instead of 300 s

Status: **decided by the student owner (JingyiZou99) on 2026-11-27; to be
confirmed by the supervisor in review.** Supersedes the 300-s exclusion in
[AGENTS.md](../../AGENTS.md) and the analysis window of the
[dataset delivery plan](2026-09-30-dataset-delivery.md).

## Decision

Each recording's analysis window starts at **60 s** (recording time), not
300 s. Frames before the reviewer's own analysis start in the ID-pass are
never inside a usable ID-pass segment, so an analysis that reads identity
from the ID-pass starts at `max(60 s, reviewer's start)` automatically.

## Why

The 300-s rule removed the first five minutes of every recording. In P_1_3
the spawn happens at 251 s, so the whole pre-spawn period was outside the
window and the mate-choice question could not be asked of that recording.
The reviewers' own analysis starts (the frame from which the ID-pass names
the fish) lie between 31 and 91 s in all fifteen reviewed recordings of
K_1, P_1, E_1, G_1 and O_1:

| > 60 s | E_1_1 64.0 s, O_1_1 78.4 s, P_1_3 91.4 s |
| --- | --- |
| <= 60 s | the other twelve (31.4--53.3 s) |

So with 60 s, three recordings begin at their reviewer's start instead.

## What changes

- Mate choice: `analyses/20261124_mate_choice_replication`, run
  `mate_choice_20261127_r4`.
- Appearance identity: the per-recording warning setting
  `preparation_seconds` (the time before which candidates name nothing) and
  the scoring's `analysis_start_s` become 60 s. Appearance runs and scores
  made with 300 s stay as they are, labelled by their run ids; new runs carry
  new ids.

## Open

- The supervisor should confirm that nothing in the experimental procedure
  (handling, settling) makes 60--300 s unsuitable. If it does, analyses can
  report both windows.
