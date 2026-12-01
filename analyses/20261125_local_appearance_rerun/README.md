# Appearance identity candidates rerun on the Molec PC (E_1, G_1, O_1)

Status: **registered 2026-11-25 before any run of this configuration existed.**
This executes the frozen Registration 4 pipeline (S and G) again, on a PC
without bucket access, from chains regenerated on that PC. It is not a
scoring study: no reference is read by any step. Scoring against the ID-pass
is a later, separate step (for E_1 and G_1 the registration in
[20261124_e1_g1_identity_scoring](../20261124_e1_g1_identity_scoring/README.md)
would need its `appearance_run` paths pointed at these runs under a new run id).

## Question

For the nine recordings with a finished or ongoing ID-pass and no appearance
outputs on this PC (E_1_1--3, G_1_1--3, O_1_1--3), what do the frozen
appearance candidates S and G look like when the whole input chain is
rebuilt locally from the 3-node `.slp` files? The earlier runs
(`appearance_unrev_20261109_*`, `appearance_unrev_20261112_*`) exist only on
the bucket, which this PC cannot reach.

Owner: JingyiZou99. Reviewer: supervisor. PR: not opened.

## Inputs, fixed

| Input | Location on this PC | Notes |
| --- | --- | --- |
| 3-node detections | `G:\20261110\sleap_output\<rec>\s14_bottomup_3node_reviewed\<view>.slp` | the 2026-11-10 copy of the bucket files (`robocopy_log.txt`) |
| Detection cache | `G:\20261110\work\c01_s16_predictions\bottomup\<rec>__<view>.npz` | rebuilt here by `medaka3d_chain cache` (medaka-mating-pipeline) |
| Chain | `G:\20261110\work\c34_microflip\<rec>__chain-c28-c33-c30v4-c34\` | rebuilt here by `medaka3d_chain chain` (c27 -> c28 -> c33 -> c30 v4 -> c34), lambda 0.767 |
| Video, frame times | `G:\videos_raw\<rec>\` | local copy of `medaka_202512` |
| Calibration | `G:\20261110\calibration\fixed_refractive_192x192x186\...\calibration\` | the three bundle files and manifest of `medaka-mating-pipeline/calibration_results/fixed_refractive_192x192x186`; the chain checks the bundles byte for byte |

`configs/paths.local.toml` on this PC: `raw_data_dir = G:/videos_raw`,
`work_dir = G:/20261110/work`, `appearance_staging_dir = H:/appearance_staging`.
Because `raw_data_dir`'s parent is `G:\` (exFAT, no junctions), the configs'
`chain_dir` and `cache_dir` carry the prefix `20261110/`. Apart from the
recordings, run ids and those two paths, [config_prepare.toml](config_prepare.toml)
equals the K_1/P_1 per-recording configuration
`analyses/20261031_p11_identity_evaluation/config_appearance_six_v1.toml`, and
[config_group.toml](config_group.toml) equals the K_1/P_1 per-group
configuration `config_appearance_group_v1.toml` (both checked section by
section by script).

### Chain code state

The chain code (`tools/c27`, `c28`, `c33`, `c30`, `c34`, `c01`, `src/`) is
unchanged between `3e81bf1` (the revision that wrote O_1_3's bucket chain)
and the revision used here. O_1_3's regenerated `C34-label` file is checked
against the SHA-256 registered in
[20261112_g2_o1_identity_candidates](../20261112_g2_o1_identity_candidates/README.md)
(`25dd122a...`). The bucket chains of E_1 and G_1 were written before the
2026-11-02 adapter repair (`3b5b64e`), so their regenerated chains are not
expected to be byte-identical to the 11/9 inputs; this run therefore does not
reproduce `appearance_unrev_20261109_*` for E_1 and G_1.

## Method, fixed

The same procedure as K_1 and P_1 in the
[six-recording study](../20261108_six_recording_identity/README.md) (phases 2
and 3, its "Commands"), with the same scripts unchanged:

1. Per recording, `config_prepare.toml`: `run_appearance_clean.py` bundle,
   extract, prepare, train, evaluate; S and G exports.
2. Per trio (E_1, G_1, O_1), `config_group.toml`: bundle and prepare of each
   recording (reusing step 1's crops), `train_group_encoder.py --group`
   (one encoder per trio, pooled crops of its three days), evaluate of each
   recording; S and G exports.

Driver: [run_rerun.py](run_rerun.py), which also waits for each recording's
chain (`c34.provenance.json` status `ok`). Exports:
`G:\20261110\work\identity_candidates\<rec>\<run id>\{S,G}`.

```powershell
.venv\Scripts\python.exe analyses\20261125_local_appearance_rerun\run_rerun.py
```

Recording order: O_1_3, E_1_1--3, G_1_1--3, O_1_1, O_1_2; trios as their
three recordings are done.

## Limits declared now

- GPU training is not bit-reproducible, so S and G here can differ from the
  bucket runs even for O_1_3, whose chain is checked equal.
- E_1 and E_2, G_1 and G_2 are the same trios; days are repeated measures.
- O_1_3 has no ID-pass yet; its review package is built from the same chain.

## Findings

None yet.

## Attempts and changes

| Date | Change or attempt | Evidence/output run | Outcome and next decision |
| --- | --- | --- | --- |
| 2026-11-25 | Registered; local path config and calibration copy made; O_1_3 chain, m3dfull and review package started (`medaka3d_batch`); chains of the other eight started (cache + chain only, review packages untouched) | `G:\20261110\work\batch_logs\` | running |
| 2026-11-25 | First driver (per recording only, from the G_2/O_1 configuration) stopped before any step ran; its configuration lacked the `[crops]`/`[train]`/`[gap]`/`[evaluate]` sections. Replaced by the K_1/P_1 procedure (per recording, then per trio) and configurations copied from the K_1/P_1 files | `run_state.json` | driver restarted, waiting for chains |
| 2026-11-25 | O_1_3 chain finished (`medaka3d_batch`, 295 min, exit 0). Regenerated `C34-label__20260109_O_1_3_FCMC__lam0.767.npz` SHA-256 `25dd122a7496c0c8d86c75959b6c4ace5961c3d62a7b3c99c11d09f9a2523c08`, **equal** to the bucket chain's registered hash. m3dfull CSV, review package and trajectory QC built | `G:\20261110\work\medaka3d_chain_logs\20260109_O_1_3_FCMC\batch.log` | chain reproduced byte for byte |
| 2026-11-25 | Attempt 1 of the driver: O_1_3 `bundle` failed in 5 s. The local copy of `medaka_202512` lacks `experiment_metadata.json` (present for 3 of 77 folders; it is a derived manifest written by the old pipeline, not camera output); `bundle` reads it only for each view's video file name. Wrote it for the nine recordings with the old pipeline's own generator (`python -m scripts.common.experiment_metadata --dir G:/videos_raw/<rec>`, from each camera's `metadata.csv`); all nine name `cam0_top.mp4`, `cam1_side.mp4`, `cam2_side.mp4`, 348,600 frames, and the files exist. Failed run directory renamed `failed_20261125_no_metadata__appearance_local_20261125_o13`; state kept as `run_state_attempt1_metadata_missing.json`, log as `run_o13_bundle_attempt1.log`. No configuration or script changed | `run_state_attempt1_metadata_missing.json` | driver restarted (attempt 2) 23:59 |
| 2026-11-26 | Chain lane B finished (E_1_2, G_1_1, G_1_3, O_1_2, all `c34.provenance.json` status `ok`); lane A has E_1_1, E_1_3, G_1_2 done, O_1_1 running. Driver attempt 2: O_1_3, E_1 and G_1 per-recording steps and the E_1 and G_1 trio steps all exited 0. G was not produced for g11, g12, g_g11, g_g12 (`export_G` `absent`, as in the bucket runs of G_1_1 and G_1_2) | `run_state.json` | O_1_1, O_1_2 and the O_1 trio pending |
| 2026-11-26 | Lane A finished (O_1_1 `ok`, 13:27). Driver attempt 2 finished 14:53: every step of all nine recordings and of the E_1, G_1, O_1 trios exited 0. 32 exports under `G:\20261110\work\identity_candidates\`: S for all 18 runs, G for 14 (absent for G_1_1 and G_1_2 in both variants) | `run_state.json` | complete; scoring against the ID-pass is a separate, not yet started step |
