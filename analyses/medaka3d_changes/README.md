# Local changes moved out of medaka-3d (2026-12-01)

All work done in the local `medaka-3d` checkout after it was cloned from
`oist/medaka-3d` (clone at commit `ad610fd`, 2026-11-24 12:24 +0900) was moved
into this repository. `medaka-3d` was then restored to `ad610fd`, so it is
again an unmodified upstream checkout that this repository calls
(see `scripts/reconstruction_3d/medaka3d_chain.py`).

Every copied file was checked byte for byte (SHA-256) against its source
before anything in `medaka-3d` was removed.

## What is where

| Location in this repository | Origin in medaka-3d |
| --- | --- |
| `analyses/20261124_e1_g1_identity_scoring/` | untracked analysis folder |
| `analyses/20261124_mate_choice_replication/` | untracked analysis folder |
| `analyses/20261125_local_appearance_rerun/` | untracked analysis folder (incl. run logs) |
| `analyses/20261126_ego_identity_scoring/` | untracked analysis folder |
| `analyses/20261127_appearance_60s/` | untracked analysis folder (incl. run logs) |
| `analyses/20261127_identity_scoring_60s/` | untracked analysis folder |
| `analyses/medaka3d_changes/docs/decisions/2026-11-27-analysis-start-60s.md` | untracked decision record |
| `analyses/medaka3d_changes/<path>` for `AGENTS.md`, `docs/decisions/2026-09-30-dataset-delivery.md`, four older `analyses/*/` scripts, `src/medaka3d/identity_candidate_export.py`, `tests/test_identity_candidate_export.py` | uncommitted edits to tracked files (full modified copies) |
| `analyses/medaka3d_changes/tools/b01_behavior_windows.py`, `tools/b02_matched_separability.py` | commits `3e81bf1`, `930ad7d`, `c55d7c2` (branch `fix/b01-boris-p12-name`, also on GitHub) |
| `01_committed_b01_b02_vs_ad610fd.patch` | the b01/b02 commits as one diff against `ad610fd` |
| `02_uncommitted_tracked_changes.patch` | the uncommitted tracked-file edits as one diff |

`*.log` files are gitignored in this repository (`.gitignore` line `*.log`);
the run logs exist on disk here but are not tracked unless that rule is
changed.

## Caveat: the scripts still depend on medaka-3d

The moved analysis scripts were copied verbatim and not edited, so recorded
provenance hashes remain valid. They still locate code relative to their own
position (`REPO = Path(__file__).resolve().parents[2]`, then `REPO / "src"`,
`REPO / ".venv"`, `REPO / "analyses/20261108_six_recording_identity"`), i.e.
they expect to sit inside a medaka-3d checkout. Run from this location they
will not find `medaka3d`.

They also depend on the edits above. In particular the 60-s runs pass
`--analysis-start-s` to the S/G export, which only exists in the modified
`src/medaka3d/identity_candidate_export.py`, and the scoring scripts use the
modified observed-position gate in `20261108_six_recording_identity/build_references.py`.

To reproduce them, apply the changes to a separate medaka-3d checkout:

```bash
git -C <medaka-3d checkout> switch -c local-changes ad610fd
git -C <medaka-3d checkout> apply <this folder>/01_committed_b01_b02_vs_ad610fd.patch
git -C <medaka-3d checkout> apply <this folder>/02_uncommitted_tracked_changes.patch
cp docs/decisions/2026-11-27-analysis-start-60s.md <medaka-3d checkout>/docs/decisions/
cp -r ../2026112* <medaka-3d checkout>/analyses/
```
