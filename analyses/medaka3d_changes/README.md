# Local changes moved out of medaka-3d (2026-12-01)

All work done in the local `medaka-3d` checkout after it was cloned from
`oist/medaka-3d` (clone at commit `ad610fd`, 2026-11-24 12:24 +0900) was moved
into this repository. `medaka-3d` was then restored to `ad610fd`, so it is
again an unmodified upstream checkout that this repository calls.

Every file was first committed here byte-identical to its source (commit
"Move local medaka-3d identity analyses into this repository verbatim",
checked by SHA-256). The following commit made the scripts run from this
repository; its diff is the complete list of what changed for that.

## What is where

| Location in this repository | Origin in medaka-3d |
| --- | --- |
| `analyses/20261124_e1_g1_identity_scoring/` | untracked analysis folder |
| `analyses/20261124_mate_choice_replication/` | untracked analysis folder |
| `analyses/20261125_local_appearance_rerun/` | untracked analysis folder (incl. run logs) |
| `analyses/20261126_ego_identity_scoring/` | untracked analysis folder |
| `analyses/20261127_appearance_60s/` | untracked analysis folder (incl. run logs) |
| `analyses/20261127_identity_scoring_60s/` | untracked analysis folder |
| `analyses/20261108_six_recording_identity/` | copy of the upstream study at `ad610fd`, with the local edits to `build_references.py` and `report_study.py`, and `identity_candidate_export.py` (the local edit of `src/medaka3d/identity_candidate_export.py`) |
| `scripts/analysis/b01_behavior_windows.py`, `b02_matched_separability.py` | `tools/` at commits `3e81bf1`, `930ad7d`, `c55d7c2` (branch `fix/b01-boris-p12-name`, also on GitHub) |
| `analyses/medaka3d_changes/docs/decisions/2026-11-27-analysis-start-60s.md` | untracked decision record |
| `analyses/medaka3d_changes/AGENTS.md`, `docs/decisions/2026-09-30-dataset-delivery.md` | local edits to upstream documents (records) |
| `analyses/medaka3d_changes/analyses/20261109_*/run_fifteen.py`, `20261112_*/run_candidates.py` | local edits to two older upstream runs (records; they add `--analysis-start-s 300`) |
| `analyses/medaka3d_changes/tests/test_identity_candidate_export.py` | local edit to the upstream test (record) |
| `01_committed_b01_b02_vs_ad610fd.patch`, `02_uncommitted_tracked_changes.patch` | all of the above as diffs against `ad610fd` |

`*.log` files are gitignored here (`.gitignore`: `*.log`); the run logs exist on
disk but are not tracked.

## Running the analyses from this repository

They need a medaka-3d checkout with its virtual environment: `$MEDAKA3D_ROOT`,
or `medaka-3d` next to this repository. `analyses/medaka3d_checkout.py` finds
it, fails loudly if it is missing, and re-runs a script under medaka-3d's
interpreter when started with another one. From this repository's root:

```powershell
python analyses\20261127_identity_scoring_60s\run_scoring.py references
python analyses\20261127_appearance_60s\run_60s.py
python analyses\20261124_mate_choice_replication\mate_choice.py --help
```

What changed for that:

- The scripts' `REPO` is now the medaka-3d checkout (from
  `medaka3d_checkout.py`), not their parent folder. `medaka3d`,
  `configs/paths.local.toml` and the unmodified
  `analyses/20261031_p11_identity_evaluation` still come from there, and
  child processes still run with medaka-3d as working directory.
- The study (`train_group_encoder.py`, `export_identity_s/g.py`, and through
  `run_scoring.py` `build_references.py`, `score_candidates.py`,
  `report_study.py`) comes from this repository's copy, so the local edits
  are used while medaka-3d stays unmodified. Its `P11_ANALYSIS` points at
  medaka-3d; `export_identity_s/g.py` import the local
  `identity_candidate_export.py` (explicit `--analysis-start-s`).
- `analyses/conftest.py` keeps the root `pytest -q` (this repository's CI)
  out of `analyses/`, which needs medaka-3d.

Provenance written by `medaka3d.provenance` records medaka-3d's git revision
(it asks git in the package's own checkout), not this repository's. Recorded
SHA-256 values of the moved scripts refer to their verbatim versions in the
first commit.

Checks on 2026-12-01: every entry point resolves medaka-3d, the study and the
P11 folder; `run_60s.py` / `run_rerun.py` resolve existing runner, trainer and
S/G export files; `--help` / usage of `mate_choice.py`, `run_scoring.py` and
the S export work (the first two started with this repository's Python 3.11
and re-run under medaka-3d's); the upstream export test, pointed at the local
module, passes (6 tests). No analysis was rerun.
