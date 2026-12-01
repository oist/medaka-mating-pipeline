"""Event review (version 2): events of a synthetic package, decisions, and the complete export."""

import numpy as np
import pandas as pd
import pytest

from scripts.review import event_queue as Q
from test_id_correct import _package  # noqa: E402  (tests/ is on sys.path under pytest)


def _decide(pkg, choices):
    ev = Q.load_events(pkg / Q.FOLDER)
    rows = [{"event_id": e.event_id, "decision": choices(e), "start": e.start, "end": e.end, "reviewer": "t",
             "saved_at": "", "seconds_on_item": 0, "note": ""} for e in ev.itertuples()]
    pd.DataFrame(rows).to_csv(pkg / Q.FOLDER / "decisions.csv", index=False)
    return ev


def test_events_decisions_and_complete_export(tmp_path, monkeypatch):
    from scripts.review import export_events as X

    monkeypatch.setattr(Q, "MIN_START_S", 0.0)
    pkg = _package(tmp_path)
    nodes_path = pkg / "review_data.npz"
    with np.load(nodes_path) as z:
        d = {k: z[k] for k in z.files}
    d["nodes3d_filled"][250:280, 2, 2, 0] += 40.0     # ID_3 tail misplaced 30 frames (> the 12-frame auto repair)
    np.savez(nodes_path, **d)
    monkeypatch.setattr(Q, "id_pass_state", lambda package, pkg_, min_start_s=0.0: _state(package, pkg_))
    events, record = Q.build_events(pkg)
    kinds = dict(zip(events.kind, events.group))
    assert kinds.get("discarded") == "identity"                   # the swap's danger run around frame 200
    geo = events[events.group == "geometry"]
    assert ((geo.track == 2) & (geo.start <= 250) & (geo.end >= 279)).any()
    (pkg / Q.FOLDER).mkdir()
    events.to_csv(pkg / Q.FOLDER / "events.csv", index=False)
    with pytest.raises(SystemExit, match="not every event"):
        X.build(pkg)
    _decide(pkg, lambda e: "discard" if e.group == "identity" else "bridge")
    table, rec = X.build(pkg)
    c = rec["checks"]
    assert c["all_events_decided"] and c["nan_positions"] == 0 and c["every_frame_F_M1_M2_once"]
    assert c["rows"] == c["rows_expected"]
    disc = events[events.kind == "discarded"].iloc[0]
    inside = table[(table.frame >= disc.start) & (table.frame <= disc.end)]
    assert (~inside.identity_ok).all() and (inside.position_source_name == "discarded_filled").all()
    m2 = table[(table.label == "M2") & (table.frame >= 252) & (table.frame <= 277)]
    assert (m2.position_source_name == "bridged").all() and m2.position_ok.all() and m2.identity_ok.all()
    assert (m2.tail_X - m2.X).abs().max() < 20                    # the 40 mm offset is gone
    outside = table[(table.frame < 150)]
    assert outside.identity_ok.all() and outside.position_ok.all()


def _state(package, pkg):
    from scripts.review import id_segments as S
    from scripts.review.id_names import names_from_events
    from scripts.review.ledger import COVERAGE_COLUMNS, EVENT_COLUMNS, read_csv, swap_list, watched_intervals

    events = read_csv(package / "id_pass" / "human_events.csv", EVENT_COLUMNS)
    cov = read_csv(package / "id_pass" / "coverage.csv", COVERAGE_COLUMNS)
    n, fps = len(pkg["frames"]), pkg["fps"]
    dmap = S.danger_map(pkg["xyz"], pkg["present"], pkg["interp"], fps)
    status = S.frame_status(0, n, 0, dmap["danger"], dmap["runs"], watched_intervals(cov),
                            [f for f, _a, _b in swap_list(events, pkg["fish_ids"])], S.manual_ranges(events), fps)
    return {"events": events, "status": status, "start": 0, "reviewer_start": 0,
            "names": names_from_events(events, pkg["fish_ids"], pkg["frames"]), "params": S.SegmentParams(),
            "ledger_sha256": {}}


def test_appearance_naming_per_bin_holds_through_bins_without_votes():
    from scripts.review import id_correct as C
    from test_id_correct import _app

    fps, n = 8.0, 40              # two frames per bin
    ledger = np.tile(np.array([0, 1, 2], np.int8), (n, 1))

    def votes(t):
        if 10 <= t < 20:
            return (1, 0, 2)      # an exchange of ID_1 / ID_2 inside the discarded range
        if 20 <= t < 26:
            return (-1, -1, -1)   # no crops: the bin before holds
        return (0, 1, 2)
    bins = C.appearance_bins(_app(n, votes, fps), 0, fps)
    out = Q.appearance_naming(bins, ledger, 0, 4, 31)
    assert out.shape == (28, 3)
    assert (out[0:6] == [0, 1, 2]).all()                          # frames 4-9
    assert (out[6:22] == [1, 0, 2]).all()                         # frames 10-25: exchanged, then held
    assert (out[22:] == [0, 1, 2]).all()                          # frames 26-31
    ev = pd.Series({"kind": "discarded", "options": "bridge|keep|discard"})
    assert Q.event_options(ev, True)[0] == "appearance" and "appearance" not in Q.event_options(ev, False)


def test_split_halves_and_one_fish_decisions(tmp_path, monkeypatch):
    from scripts.review import export_events as X

    monkeypatch.setattr(Q, "MIN_START_S", 0.0)
    pkg = _package(tmp_path)
    monkeypatch.setattr(Q, "id_pass_state", lambda package, pkg_, min_start_s=0.0: _state(package, pkg_))
    events, _ = Q.build_events(pkg)
    (pkg / Q.FOLDER).mkdir()
    events.to_csv(pkg / Q.FOLDER / "events.csv", index=False)
    disc = events[events.kind == "discarded"].iloc[0]
    mid = int(disc.start + disc.end) // 2
    pd.DataFrame([{"event_id": disc.event_id, "frame": mid, "reviewer": "t", "saved_at": ""}]).to_csv(
        pkg / Q.FOLDER / Q.SPLITS_FILE, index=False)
    loaded = Q.load_events(pkg / Q.FOLDER)
    halves = loaded[loaded.event_id.str.startswith(disc.event_id + ".")]
    assert list(halves.event_id) == [f"{disc.event_id}.1", f"{disc.event_id}.2"]
    assert (halves.start.tolist(), halves.end.tolist()) == ([disc.start, mid], [mid - 1, disc.end])
    assert disc.event_id not in set(loaded.event_id)

    def choose(e):
        return {f"{disc.event_id}.1": "keep", f"{disc.event_id}.2": "bridge"}.get(e.event_id, "keep")
    ev = _decide(pkg, choose)
    dec = pd.read_csv(pkg / Q.FOLDER / "decisions.csv")
    dec["tracks"] = np.where(dec.event_id == f"{disc.event_id}.2", "0", "")   # bridge ID_1 only
    dec.to_csv(pkg / Q.FOLDER / "decisions.csv", index=False)
    assert len(ev) == len(loaded)
    table, rec = X.build(pkg)
    assert rec["checks"]["all_events_decided"] and rec["checks"]["nan_positions"] == 0
    second = table[(table.frame >= mid) & (table.frame <= disc.end)]
    bridged = second[second.position_source_name == "bridged"]
    assert set(bridged.package_id) == {"ID_1"} and len(bridged) == disc.end - mid + 1
    first_half = table[(table.frame >= disc.start) & (table.frame < mid)]
    assert (first_half.position_source_name != "bridged").all() and first_half.identity_ok.all()


def test_appearance_switch_snaps_to_the_track_jump():
    from scripts.review import id_correct as C
    from test_id_correct import _app

    fps, n = 16.0, 64             # four frames per bin
    ledger = np.tile(np.array([0, 1, 2], np.int8), (n, 1))

    def votes(t):                 # sparse crops: one vote every 3 frames; the tracks exchange at frame 26
        if t % 3:
            return (-1, -1, -1)
        return (1, 0, 2) if t >= 26 else (0, 1, 2)
    app = _app(n, votes, fps)
    bins = C.appearance_bins(app, 0, fps)
    pos = np.zeros((n, 3, 3))
    pos[:, 0, 0], pos[:, 1, 0], pos[:, 2, 0] = 0.0, 20.0, 80.0
    pos[26:, 0, 0], pos[26:, 1, 0] = 20.0, 0.0                    # both tracks jump 20 mm at frame 26
    raw = Q.appearance_naming(bins, ledger, 0, 0, n - 1)
    snapped = Q.appearance_naming(bins, ledger, 0, 0, n - 1, app.logp, pos)
    first_new = lambda x: int(np.flatnonzero((x != [0, 1, 2]).any(axis=1))[0])  # noqa: E731
    assert first_new(raw) % 4 == 0 and first_new(raw) != 26        # a bin edge
    assert first_new(snapped) == 26
    assert (snapped[26:] == [1, 0, 2]).all() and (snapped[:26] == [0, 1, 2]).all()


def test_decision_names_and_positions_round_trip():
    for names_app in (False, True):
        for pos in Q.POSITIONS:
            if names_app and pos == "discard":
                continue
            assert Q.parse_decision(Q.compose_decision(names_app, pos)) == (names_app, pos)
    assert Q.parse_decision("appearance") == (True, "keep")
    assert Q.parse_decision("appearance+bridge") == (True, "bridge")
    with pytest.raises(ValueError):
        Q.parse_decision("maybe")


def test_bridge_passes_through_anchor_frames(tmp_path, monkeypatch):
    from scripts.review import export_events as X

    monkeypatch.setattr(Q, "MIN_START_S", 0.0)
    pkg = _package(tmp_path)
    monkeypatch.setattr(Q, "id_pass_state", lambda package, pkg_, min_start_s=0.0: _state(package, pkg_))
    events, _ = Q.build_events(pkg)
    (pkg / Q.FOLDER).mkdir()
    events.to_csv(pkg / Q.FOLDER / "events.csv", index=False)
    disc = events[events.kind == "discarded"].iloc[0]
    anchor = int(disc.start + disc.end) // 2
    _decide(pkg, lambda e: "bridge" if e.event_id == disc.event_id else "keep")
    dec = pd.read_csv(pkg / Q.FOLDER / "decisions.csv")
    dec["anchors"] = np.where(dec.event_id == disc.event_id, str(anchor), "")
    dec.to_csv(pkg / Q.FOLDER / "decisions.csv", index=False)
    table, _ = X.build(pkg)
    inside = table[(table.frame >= disc.start) & (table.frame <= disc.end)]
    at = inside[inside.frame == anchor]
    assert (at.position_source_name != "bridged").all() and len(at) == 3
    assert (inside[inside.frame != anchor].position_source_name == "bridged").all()


def _cameras():
    rng = np.random.default_rng(1)
    cams = []
    for yaw in (0.0, 1.2, -1.1):
        c, s = np.cos(yaw), np.sin(yaw)
        R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        t = np.array([0.0, 0.0, 600.0])
        K = np.array([[900.0, 0, 640], [0, 900.0, 360], [0, 0, 1]])
        cams.append(K @ np.hstack([R, t[:, None]]))
    pts = rng.uniform(-100, 100, (500, 3))
    return cams, pts


def test_dlt_fit_and_triangulation_recover_the_cameras():
    from scripts.review import dlt

    cams, pts = _cameras()
    fitted = [dlt.fit(pts, dlt.project(P, pts)) for P in cams]
    X = np.array([12.0, -30.0, 45.0])
    clicks = [dlt.project(P, X)[0] for P in cams[:2]]
    got, err = dlt.triangulate(fitted[:2], clicks)
    assert np.allclose(got, X, atol=1e-3) and err.max() < 1e-3


def test_hand_placed_nodes_replace_the_tracked_ones(tmp_path, monkeypatch):
    from scripts.review import export_events as X

    monkeypatch.setattr(Q, "MIN_START_S", 0.0)
    pkg = _package(tmp_path)
    monkeypatch.setattr(Q, "id_pass_state", lambda package, pkg_, min_start_s=0.0: _state(package, pkg_))
    events, _ = Q.build_events(pkg)
    (pkg / Q.FOLDER).mkdir()
    events.to_csv(pkg / Q.FOLDER / "events.csv", index=False)
    disc = events[events.kind == "discarded"].iloc[0]
    f = int(disc.start + disc.end) // 2
    _decide(pkg, lambda e: "bridge" if e.event_id == disc.event_id else "keep")
    pkg_data = Q.load_package(pkg)
    names = list(pkg_data["node_names"])
    rows = [{"event_id": disc.event_id, "frame": f, "track": 0, "node": node, "view": view, "u": 0.0, "v": 0.0,
             "x": 1000.0 + j, "y": 2000.0, "z": 3000.0, "reproj_px": 0.5, "reviewer": "t", "saved_at": ""}
            for j, node in enumerate(names) for view in ("top_cam", "side1_cam")]
    pd.DataFrame(rows).to_csv(pkg / Q.FOLDER / Q.MANUAL_FILE, index=False)
    table, rec = X.build(pkg)
    hit = table[(table.frame == f) & (table.package_id == "ID_1")]
    assert len(hit) == 1 and hit.position_source_name.iloc[0] == "manual"
    assert hit[f"{names[0]}_X"].iloc[0] == 1000.0 and hit[f"{names[1]}_Y"].iloc[0] == 2000.0
    near = table[(table.frame == f + 1) & (table.package_id == "ID_1")]
    assert near.position_source_name.iloc[0] == "bridged"           # the bridge passes through the hand frame
    assert rec["checks"]["nan_positions"] == 0
