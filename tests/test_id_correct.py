"""Correction pass: ledger name replay, appearance agreement, the appearance swaps, and the complete export."""

import json

import numpy as np
import pandas as pd
import pytest

from scripts.review import id_correct as C
from scripts.review import id_segments as S
from scripts.review.id_names import LABELS, names_from_events
from scripts.review.ledger import COVERAGE_COLUMNS, EVENT_COLUMNS, SESSION_COLUMNS

FIDS = ["ID_1", "ID_2", "ID_3"]


def _events(rows):
    out = []
    for i, (kind, fish, frame, value, *end) in enumerate(rows):
        out.append({"event_id": f"e{i}", "group": f"g{i}", "kind": kind, "fish": fish, "frame": str(frame),
                    "frame_end": str(end[0]) if end else "", "frame_marked": str(frame), "value": value,
                    "risk_id": "", "session": "s", "created": "", "note": ""})
    return pd.DataFrame(out, columns=EVENT_COLUMNS)


def test_inserted_swap_renames_the_fish_from_then_on():
    frames = np.arange(100)
    base = [("label", "ID_1", 5, "F"), ("label", "ID_2", 5, "M1"), ("label", "ID_3", 5, "M2"),
            ("swap", "ID_2|ID_3", 60, "1")]
    names = names_from_events(_events(base), FIDS, frames)
    assert [LABELS[i] for i in names[0]] == ["F", "M1", "M2"]       # first names hold from frame 0
    assert [LABELS[i] for i in names[70]] == ["F", "M2", "M1"]
    # A swap of tracks 1 and 2 at 30 exchanges the two males from 30 on, also after the later swap.
    more = names_from_events(_events(base + [("swap", "ID_1|ID_2", 30, "1")]), FIDS, frames)
    assert (more[:30] == names[:30]).all()
    relabel = {0: 1, 1: 0, 2: 2}
    assert all(tuple(more[t]) == tuple(relabel[x] for x in names[t]) for t in range(30, 100))


def test_transpositions_reach_the_target():
    for cur in C.PERMS:
        for tgt in C.PERMS:
            state = list(cur)
            for i, j in C.transpositions(cur, tgt):
                state[i], state[j] = state[j], state[i]
            assert tuple(state) == tgt


def _app(n, votes_for, fps=4.0):
    """Appearance evidence whose every frame votes ``votes_for(t)`` (label per track) with certainty."""
    logp = np.full((n, 3, 3), -20.0, np.float32)
    for t in range(n):
        for k, label in enumerate(votes_for(t)):
            if label >= 0:
                logp[t, k, label] = 0.0
            else:
                logp[t, k] = np.nan
    z = np.zeros((3, n, 3), np.int32)
    return C.Appearance(folder=None, logp=logp, n_views=np.ones((n, 3), np.int8), cand_label=np.zeros((n, 3), np.int8),
                        crop_row=z - 1, crop_part=z.astype(np.int8), gallery=np.zeros((3, 3, 1, 4, 4, 3), np.uint8),
                        record={"run": "x", "candidate": "S"})


def test_appearance_plan_takes_the_appearance_names_only_inside_the_disagreement():
    fps, n = 8.0, 400             # two frames per bin (BIN_S * fps = 2), each a vote
    ledger = np.tile(np.array([0, 1, 2], np.int8), (n, 1))
    truth = lambda t: (1, 0, 2) if 150 <= t < 250 else (0, 1, 2)  # noqa: E731  the review missed two exchanges
    app = _app(n, truth, fps)
    bins = C.appearance_bins(app, 0, fps)
    codes = C.agreement_codes(bins, ledger, 0)
    runs = C.disagreement_runs(bins, codes, fps, ledger, 0)
    assert [(r["start"], r["end"], r["perm"]) for r in runs] == [(150, 249, (1, 0, 2))]
    xyz = np.zeros((n, 3, 3))
    xyz[:, :, 0] = [0.0, 50.0, 100.0]
    xyz[151, 1, 0] = xyz[249, 1, 0] = 2.0      # the two contacts, where the evidence flips (bins of 2 frames)
    plan = C.appearance_plan(runs[0], ledger, xyz, 0, fps)
    assert plan["pairs"] == [(0, 1)] and plan["back"] == [(0, 1)]
    assert plan["start"] == 151 and plan["end"] == 250             # closest approach; back right after it
    events = _events([("label", "ID_1", 0, "F"), ("label", "ID_2", 0, "M1"), ("label", "ID_3", 0, "M2"),
                      ("swap", "ID_1|ID_2", plan["start"], "1"), ("swap", "ID_1|ID_2", plan["end"], "1")])
    named = names_from_events(events, FIDS, np.arange(n))
    assert (named[:151] == ledger[:151]).all() and (named[250:] == ledger[250:]).all()
    assert all(tuple(named[t]) == (1, 0, 2) for t in range(151, 250))


def test_one_deviating_track_is_not_a_disagreement():
    fps, n = 8.0, 100
    ledger = np.tile(np.array([0, 1, 2], np.int8), (n, 1))
    app = _app(n, lambda t: (0, 2, -1) if 40 <= t < 60 else (0, 1, 2), fps)   # track 3 unseen, track 2 deviates
    bins = C.appearance_bins(app, 0, fps)
    codes = C.agreement_codes(bins, ledger, 0)
    assert (codes[20:30] == 0).all() and (codes[:20] == 1).all()       # bins of two frames
    assert C.disagreement_runs(bins, codes, fps, ledger, 0) == []


def test_resolved_ranges_make_frames_usable():
    status = S.frame_status(0, 100, 10, np.zeros(100, bool), np.zeros((0, 2), int), [(0, 99)], [], [(40, 49)], 10.0,
                            resolved=[(45, 49, "interp")])
    assert (status[40:45] == S.UNUSABLE).all() and (status[45:50] == S.RESOLVED).all()
    issues = C.issue_list(status, 0, [])
    assert [(r["kind"], r["start"], r["end"]) for r in issues] == [("unusable", 40, 44)]
    assert C.issue_list(status, 0, [], min_frame=60) == []


def _package(tmp_path, n=400, fps=10.0):
    pkg = tmp_path / "exp" / "pkg_m3dfull"
    pkg.mkdir(parents=True)
    t = np.arange(n, dtype=float)
    xyz = np.zeros((n, 3, 3), np.float32)
    xyz[:, 0, 0], xyz[:, 1, 0], xyz[:, 2, 0] = t * 0.1, 50 + t * 0.1, 100 + t * 0.1
    xyz[195:206, 1, 0] = xyz[195:206, 0, 0] + 3                   # tracks 1 and 2 touch around frame 200
    xyz[300:303, 2] = np.nan                                       # a hole in the package
    nodes = np.repeat(xyz[:, :, None, :], 3, axis=2)
    nodes[:, :, 0, 1] += 5                                         # mouth 5 mm off the centre
    np.savez(pkg / "review_data.npz", frames=np.arange(n), fish_ids=np.array(FIDS), node_names=np.array(
        ["mouth", "pectoral", "tail"]), xyz=xyz, nodes3d_filled=nodes, node_source=np.zeros((n, 3, 3), np.int8),
        is_interpolated=np.zeros((n, 3), bool), view_present=np.ones((n, 3, 3), bool))
    (pkg / "review_manifest.json").write_text(json.dumps({"fps": fps}), encoding="utf-8")
    ledger = pkg / "id_pass"
    ledger.mkdir()
    _events([("analysis_start", "*", 0, "1"), ("label", "ID_1", 0, "F"), ("label", "ID_2", 0, "M1"),
             ("label", "ID_3", 0, "M2"), ("swap", "ID_1|ID_2", 200, "1")]).to_csv(ledger / "human_events.csv",
                                                                                 index=False)
    pd.DataFrame([{"session": "s", "frame_start": "0", "frame_end": str(n - 1), "speed": "2", "mode": "play",
                   "wall_start": "", "wall_end": ""}], columns=COVERAGE_COLUMNS).to_csv(ledger / "coverage.csv",
                                                                                     index=False)
    pd.DataFrame(columns=SESSION_COLUMNS).to_csv(ledger / "session_log.csv", index=False)
    return pkg


def test_export_refuses_until_complete_then_bridges_and_fills(tmp_path):
    from scripts.review.export_verified import BRIDGED, FILLED, OBSERVED, build

    pkg = _package(tmp_path)
    verified = C.init_ledger(pkg)
    assert (pkg / "id_pass" / "human_events.csv").read_bytes() == (verified / "human_events.csv").read_bytes()
    with pytest.raises(SystemExit, match="not complete"):          # the swap's danger run is unusable
        build(pkg, verified, min_start_s=0)
    events = pd.read_csv(verified / "human_events.csv", dtype=str, keep_default_na=False)
    lo, hi = 190, 210
    extra = _events([("resolved", "*", lo, "interp", hi)])
    extra["event_id"], extra["group"] = "r1", "r1"
    pd.concat([events, extra]).to_csv(verified / "human_events.csv", index=False)
    table, rec = build(pkg, verified, min_start_s=0)
    assert rec["checks"]["complete"] and rec["checks"]["nan_positions"] == 0
    assert rec["checks"]["every_frame_F_M1_M2_once"] and rec["checks"]["rows"] == 3 * 400
    f = table[table.label == "F"].set_index("frame")
    m1 = table[table.label == "M1"].set_index("frame")
    assert f.loc[150, "package_id"] == "ID_1" and f.loc[250, "package_id"] == "ID_2"   # the swap at 200
    assert (f.loc[lo:hi, "position_source"] == BRIDGED).all() and f.loc[lo - 1, "position_source"] == OBSERVED
    x = f.loc[lo - 1:hi + 1, "X"].to_numpy()
    assert np.allclose(x, np.linspace(x[0], x[-1], len(x)))        # a straight line across the contact
    assert np.allclose(f.loc[lo:hi, "mouth_Y"] - f.loc[lo:hi, "Y"], 5.0)   # nodes bridged with the centre
    hole = table[(table.frame >= 300) & (table.frame <= 302) & (table.package_id == "ID_3")]
    assert (hole.position_source == FILLED).all() and hole.X.notna().all()
    assert (m1.loc[lo:hi, "identity_status"] == "resolved_interp").all()
    with pytest.raises(SystemExit, match="exists"):
        C.init_ledger(pkg)


def test_appearance_disagreement_is_an_issue_only_where_the_id_pass_kept_the_frames():
    status = np.full(100, S.WATCHED_SAFE, np.int8)
    status[40:60] = S.UNUSABLE                                     # discarded in the ID-pass
    inside = {"start": 42, "end": 55, "perm": (1, 0, 2)}
    kept = {"start": 70, "end": 80, "perm": (1, 0, 2)}
    issues = C.issue_list(status, 0, [inside, kept])
    assert [(r["kind"], r["start"]) for r in issues] == [("unusable", 40), ("appearance", 70)]
    bins = {"start": np.arange(0, 100, 10), "step": 10}
    codes = np.array([1, 1, 1, 1, 2, 2, 1, 2, 1, 0], np.int8)
    assert C.display_codes(bins, codes, status, 0).tolist() == [1, 1, 1, 1, 2, 2, 1, 3, 1, 0]
