# How accurate are the frozen appearance identities on E_1 and G_1? (registration)

Status: **superseded 2026-11-26 by
[20261126_ego_identity_scoring](../20261126_ego_identity_scoring/README.md)**
(same framework, appearance runs rebuilt on the Molec PC); never executed.
Registered 2026-11-24. The E_1 and G_1 ID-pass
reviews are finished (2026-11-07 to 2026-11-10), but the inputs this scoring
needs (C34 chain outputs and the appearance runs) are on the shared bucket,
which was not reachable from the PC where this was written. Nothing below is a
result.

## Question

The fifteen-recording run produced appearance identity candidates S and G for
E_1 and G_1 without any reference
([its README](../20261109_unreviewed_identity_candidates/README.md)). Now that
E_1 and G_1 have human ID-pass reviews, how often are those candidates right,
and how much do they name? This adds two trios (E, G) to the two (K, P)
scored by the [six-recording study](../20261108_six_recording_identity/README.md).
O_1 follows under a new run id once its ID-pass is finished.

Owner: JingyiZou99. Reviewer: supervisor (Machiroi). PR: not opened.

## Method, fixed

Exactly the six-recording study's registered framework and quantities, run
unchanged through [run_scoring.py](run_scoring.py) with
[config.toml](config.toml) (whose `[matching]`, `[quantities]`, `[chain]` and
`[package]` were checked equal to the study's):

```powershell
.venv\Scripts\python.exe analyses\20261124_e1_g1_identity_scoring\run_scoring.py references
.venv\Scripts\python.exe analyses\20261124_e1_g1_identity_scoring\run_scoring.py score --variant per_recording --candidates A0 N_carry S G
.venv\Scripts\python.exe analyses\20261124_e1_g1_identity_scoring\run_scoring.py report --tags per_recording_A0-N_carry-S-G
```

Only the per-recording variant exists for these recordings (one encoder per
recording; no per-group encoder was trained for E or G).

## Inputs (on the bucket)

- Chain: `work/c34_microflip/<rec>__chain-c28-c33-c30v4-c34/C34-label__<rec>__lam0.767.npz`
- Appearance runs: `work/appearance/<rec>/appearance_unrev_20261109_<e11..g13>/`
- Review packages: `review_packages/<rec>/s14_bottomup_3node_reviewed_m3dfull/`
  (`id_pass/`, `review_manifest.json`) and the package CSV under
  `reconstruction_3d/`. The ID-pass ledgers used must equal the copies hashed in
  `H:\medaka_human_labels_backup\20261124_id_pass\manifest.json` (interim
  backup made 2026-11-24); check before running, and register a difference.
- Frame times: `medaka_202512/<rec>/top_cam/frametimes.npy`.

## Limits declared now

- E_1_1 was already noted as having an ID-pass when the fifteen-recording run
  was registered; nothing in that run read it.
- G_1_1 and G_1_2 have no G candidate (no disagreeing gap); G is scored
  where it exists.
- E_1 and E_2 are the same trio; G_1 and G_2 likewise. This scoring is two
  trios, not six independent units.
- The ID-pass names males by the reviewer's judgement; the scorer compares
  partitions and reports naming separately, as in the six-recording study.

## Findings

None yet.

## Attempts and changes

| Date | Change or attempt | Evidence/output run | Outcome and next decision |
| --- | --- | --- | --- |
| 2026-11-24 | Registered; config and wrapper checked to load the study scripts with this config | none | run on a machine with the bucket |
