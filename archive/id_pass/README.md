# archive/id_pass/

Human ID-pass reviews (`scripts/review/id_pass_gui.py`), one folder per
finished recording: `<recording>/<package>/id_pass/` exactly as the GUI wrote
it, plus that package's `review_manifest.json`, which names (and hashes) the
3D CSV the review was made on. Human-made data: do not edit; copy to
`/bucket/StephensU/medaka` when it is reachable.

Snapshot taken 2026-11-27 from `G:\20261110\review_packages` on the Molec PC.
Only reviews at 100% watched are included (15 recordings: K_1, P_1, E_1, G_1,
O_1). K_2_1 (23% watched, still open) is left out. `MANIFEST.json` lists each
recording's review summary and the SHA-256 of every file, each checked
against its source when copied.

| File | Content |
| --- | --- |
| `human_events.csv` | every mark: names (4/5/6), swaps, X unusable ranges (`danger`), B wrong-pose ranges (`pose_bad`), analysis start |
| `id_segments.csv` | usable segments and the F/M1/M2 naming of the package ids in each |
| `id_pass_summary.json` | watched / usable shares, counts, parameters |
| `coverage.csv`, `session_log.csv`, `id_pass_clock.json` | what was watched, sessions, playback time |
| `id_human.png`, `id_machine.png`, `id_agreement.json` | figures and the machine-risk agreement |

An X range means position, identity and pose are all unusable; analyses drop
those frames whole.
