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


def test_camera_zoom_boxes_stay_inside_and_keep_the_pointer():
    pytest.importorskip("PyQt5")
    from scripts.review.event_gui import clamp_box, fit_box, zoom_box

    W, H = 800, 600
    box = fit_box(np.array([[100.0, 100.0], [140.0, 120.0], [np.nan, np.nan]]), 2.0, W, H, pad=10, min_size=50)
    assert np.isclose(box[2] / box[3], 2.0) and box[0] <= 100 and box[0] + box[2] >= 140
    assert fit_box(np.empty((0, 2)), 1.0, W, H, 10, 50) == (0.0, 0.0, 800.0, 600.0)
    # zooming in about a point keeps that point at the same place in the box
    z = zoom_box((0.0, 0.0, 400.0, 300.0), 100.0, 75.0, 0.5, W, H)
    assert np.allclose(z, (50.0, 37.5, 200.0, 150.0))
    # zooming out never leaves the image, and the aspect is kept
    out = zoom_box((600.0, 400.0, 200.0, 150.0), 790.0, 590.0, 10.0, W, H)
    assert out[0] >= 0 and out[1] >= 0 and out[0] + out[2] <= W + 1e-9 and out[1] + out[3] <= H + 1e-9
    assert np.isclose(out[2] / out[3], 200 / 150)
    assert clamp_box((-50.0, 700.0, 100.0, 100.0), W, H) == (0.0, 500.0, 100.0, 100.0)


def test_a_click_picks_the_fish_whose_skeleton_is_nearest():
    pytest.importorskip("PyQt5")
    from scripts.review.event_gui import nearest_fish, skeleton_samples

    edges = [(0, 1), (1, 2)]
    a = skeleton_samples(np.array([[0.0, 0.0], [50.0, 0.0], [100.0, 0.0]]), edges)
    b = skeleton_samples(np.array([[0.0, 40.0], [np.nan, np.nan], [100.0, 40.0]]), edges)   # middle node missing
    pts = {0: a, 1: b, 2: np.empty((0, 2))}
    assert nearest_fish(pts, 75.0, 5.0, 20) == 0            # on fish 0's edge, between two nodes
    assert nearest_fish(pts, 2.0, 38.0, 20) == 1
    assert nearest_fish(pts, 50.0, 300.0, 20) is None       # nowhere near a fish


def test_hand_placing_starts_from_the_2d_detections():
    pytest.importorskip("PyQt5")
    from scripts.review.event_gui import nearest_point, prefill_clicks

    kp = np.full((3, 3, 2), np.nan)
    kp[0] = [[10, 10], [20, 10], [30, 12]]
    kp[1, 0] = [5, 5]                      # side1 sees the mouth only; side2 sees nothing
    got = prefill_clicks(kp)
    assert set(got) == {0, 1}
    assert got[0][2] == (30.0, 12.0) and got[1] == [(5.0, 5.0), None, None]
    assert nearest_point(got[0], 21.0, 11.0, 5) == 1
    assert nearest_point([None, (100.0, 100.0)], 0.0, 0.0, 5) is None


def _cams():
    top = np.array([[800.0, 0, 0, 0], [0, 800, 0, 0], [0, 0, 1, 500]])
    side1 = np.array([[800.0, 0, 0, 0], [0, 0, 800, 0], [0, -1, 0, 600]])
    side2 = np.array([[0, 0, 800.0, 0], [0, 800, 0, 0], [-1, 0, 0, 700]])
    return [top, side1, side2]


def test_from_2d_keeps_the_top_bend_and_leaves_out_a_bad_camera():
    from scripts.review import dlt

    cams = _cams()
    true = np.array([[[20.0, 8.0, 30.0], [10.0, 0.0, 30.0], [0.0, 6.0, 31.0]]])          # bent at the pectoral
    kp = np.stack([np.stack([dlt.project(P, true[0])], axis=0) for P in cams], axis=1)  # (1, V, N, 2)
    bad = kp.copy()
    bad[0, 1, 2] += [40.0, 25.0]                                  # side1 puts the tail somewhere else
    top_err = lambda X: np.linalg.norm(dlt.project(cams[0], X[0]) - kp[0, 0], axis=1).max()
    anchored = Q.from_2d_nodes(bad, cams, [0, 1, 2], top_anchor=True)
    assert top_err(anchored) < 1e-6                               # the top view's bend is kept exactly
    plain = Q.from_2d_nodes(bad, cams, [0, 1, 2], top_anchor=False)
    assert top_err(plain) > 1.0                                   # a bad side camera pulls an unanchored node
    assert np.allclose(Q.from_2d_nodes(bad, cams, [0, 2], top_anchor=True), true, atol=1e-6)   # side1 left out
    only_top = Q.from_2d_nodes(kp, cams, [0], top_anchor=True, fallback=true + [0, 0, 4.0])
    assert top_err(only_top) < 1e-6                               # depth from the fallback, bend from the top
    none = Q.from_2d_nodes(kp, cams, [1], top_anchor=True)
    assert np.isnan(none).all()                                   # one side camera alone cannot rebuild a node
    assert Q.parse_views(Q.format_views([0, 2])) == [0, 2] and Q.format_views([0, 1, 2]) == ""
    assert Q.parse_views("") == [0, 1, 2]


def test_from_2d_decision_is_exported_as_from_2d(tmp_path, monkeypatch):
    from scripts.review import dlt
    from scripts.review import export_events as X

    monkeypatch.setattr(Q, "MIN_START_S", 0.0)
    pkg = _package(tmp_path)
    monkeypatch.setattr(Q, "id_pass_state", lambda package, pkg_, min_start_s=0.0: _state(package, pkg_))
    cams = _cams()
    calls = iter(range(3))
    monkeypatch.setattr(dlt, "fit", lambda xyz, uv, n=None: cams[next(calls)])
    with np.load(pkg / "review_data.npz") as z:
        arrays = dict(z)
    target = arrays["nodes3d_filled"].astype(float) + [0.0, 2.0, 0.0]          # the 2D says: 2 mm further in y
    n = len(target)
    kp = np.stack([np.stack([dlt.project(P, target[:, k].reshape(-1, 3)).reshape(n, 3, 2) for P in cams], axis=1)
                   for k in range(3)], axis=1)                                 # (n, K, V, N, 2)
    arrays.update(kp2d=kp, proj2d=np.zeros((n, 3, 3, 2)))
    np.savez(pkg / "review_data.npz", **arrays)
    events, _ = Q.build_events(pkg)
    (pkg / Q.FOLDER).mkdir()
    events.to_csv(pkg / Q.FOLDER / "events.csv", index=False)
    disc = events[events.kind == "discarded"].iloc[0]
    ev = Q.load_events(pkg / Q.FOLDER)
    rows = [{"event_id": e.event_id, "decision": "from2d" if e.event_id == disc.event_id else "keep",
             "start": e.start, "end": e.end, "reviewer": "t", "saved_at": "", "seconds_on_item": 0, "note": "",
             "tracks": "0", "anchors": "", "views": "top_cam;side2_cam", "top_anchor": "True"}
            for e in ev.itertuples()]
    pd.DataFrame(rows).to_csv(pkg / Q.FOLDER / "decisions.csv", index=False)
    table, rec = X.build(pkg)
    f = int(disc.start + disc.end) // 2
    hit = table[(table.frame == f) & (table.package_id == "ID_1")]
    assert hit.position_source_name.iloc[0] == "from_2d"
    assert np.isclose(hit["tail_Y"].iloc[0], target[f, 0, 2, 1], atol=1e-4)
    assert rec["checks"]["nan_positions"] == 0


def _plan_scene(n=30):
    """Three fish on straight lines (nodes 10 mm apart along x), seen apart by the three test cameras."""
    from scripts.review import dlt

    cams = _cams()
    t = np.arange(n, dtype=float)
    nodes = np.zeros((n, 3, 3, 3))
    for k in range(3):
        # apart in every camera (no two fish on one line of sight)
        base = np.stack([t * 0.5 + 20.0 * k, np.full(n, 40.0 * k), np.full(n, 30.0 + 25.0 * k)], axis=1)
        for j in range(3):
            nodes[:, k, j] = base + [10.0 * (1 - j), 0, 0]
    kp = np.stack([np.stack([dlt.project(P, nodes[:, k].reshape(-1, 3)).reshape(n, 3, 2) for P in cams], axis=1)
                   for k in range(3)], axis=1)                                     # (n, K, V, N, 2)
    return cams, nodes, kp


def test_dropped_frames_are_interpolated_between_kept_frames_and_hand_frames():
    cams, nodes, kp = _plan_scene()
    wrong = nodes.copy()
    wrong[10:20, 0] += [0, 0, 25.0]                                  # fish 0 wrong on frames 10-19
    plan = Q.empty_plan()
    Q.drop_frames(Q.fish_plan(plan, 0), 10, 19, "interp")            # dropped, filled by interpolation
    hand = {(15, 0): nodes[15, 0] + [0, 3.0, 0]}                     # a hand-placed key frame inside
    seg, src, _claimed = Q.apply_plan(wrong, kp, cams, plan, hand, 0, 0, 29)
    assert np.allclose(seg[:10], wrong[:10]) and np.allclose(seg[20:], wrong[20:])   # outside: as tracked
    assert np.allclose(seg[15, 0], hand[(15, 0)]) and src[15, 0] == 3
    assert np.allclose(seg[12, 0], nodes[12, 0] + [0, 3.0 * 3 / 6, 0])              # between 9 and the hand frame
    assert (src[10:15, 0] == 1).all() and (src[:, 1:] == 0).all()
    assert Q.parse_plan(Q.format_plan(plan)) == plan
    assert Q.plan_frames(plan, hand) == (9, 20)


def test_dropped_frames_rebuilt_from_2d_interpolate_only_what_is_missing():
    cams, nodes, kp = _plan_scene()
    wrong = nodes.copy()
    wrong[10:20, 0] += [0, 0, 25.0]
    kp2 = kp.copy()
    kp2[14, 0] = np.nan                                              # frame 14: fish 0 not detected at all
    kp2[12:18, 0, 1] += [30.0, 0]                                    # side1 wrong on frames 12-17
    plan = Q.empty_plan()
    fp = Q.fish_plan(plan, 0)
    Q.drop_frames(fp, 10, 19, "from2d")
    fp["views"] = [0, 2]                                             # side1 left out
    seg, src, _claimed = Q.apply_plan(wrong, kp2, cams, plan, {}, 0, 0, 29)
    assert np.allclose(seg[12, 0], nodes[12, 0], atol=1e-6) and src[12, 0] == 2
    assert src[14, 0] == 1 and np.allclose(seg[14, 0], nodes[14, 0], atol=1e-6)      # interpolated gap


def test_partner_fix_takes_back_a_detection_that_sat_on_the_corrected_fish():
    from scripts.review import dlt

    cams, nodes, kp = _plan_scene()
    kp2 = kp.copy()
    kp2[15, 1, 1, 0] = kp[15, 0, 1, 0]                               # side1: fish 1's mouth sits on fish 0's mouth
    tracked = nodes.copy()
    tracked[15, 1, 0] = np.nan                                       # (whatever the tracker made of it)
    plan = Q.empty_plan()
    hand = {(15, 0): nodes[15, 0]}
    clicks = {(15, 0): {1: {"mouth": tuple(kp[15, 0, 1, 0])}}}
    seg, src, claimed = Q.apply_plan(tracked, kp2, cams, plan, hand, 0, 0, 29, clicks)
    assert claimed[15, 1, 1, 0] and not claimed[15, 1, 1, 1:].any() and not claimed[15, 2].any()
    assert np.allclose(seg[15, 1, 0], nodes[15, 1, 0], atol=1e-6) and src[15, 1] == 4   # rebuilt from top + side2
    plan["partner"] = False
    seg_off, src_off, claimed_off = Q.apply_plan(tracked, kp2, cams, plan, hand, 0, 0, 29, clicks)
    assert not claimed_off.any() and src_off[15, 1] == 0
    assert np.isfinite(dlt.project(cams[0], seg[15, 1])).all()


def test_edit_decision_is_exported_with_its_sources(tmp_path, monkeypatch):
    from scripts.review import dlt
    from scripts.review import export_events as X

    monkeypatch.setattr(Q, "MIN_START_S", 0.0)
    pkg = _package(tmp_path)
    monkeypatch.setattr(Q, "id_pass_state", lambda package, pkg_, min_start_s=0.0: _state(package, pkg_))
    cams = _cams()
    calls = iter(range(3))
    monkeypatch.setattr(dlt, "fit", lambda xyz, uv, n=None: cams[next(calls)])
    with np.load(pkg / "review_data.npz") as z:
        arrays = dict(z)
    nodes = arrays["nodes3d_filled"].astype(float)
    n = len(nodes)
    kp = np.stack([np.stack([dlt.project(P, nodes[:, k].reshape(-1, 3)).reshape(n, 3, 2) for P in cams], axis=1)
                   for k in range(3)], axis=1)
    arrays.update(kp2d=kp, proj2d=np.zeros((n, 3, 3, 2)))
    np.savez(pkg / "review_data.npz", **arrays)
    events, _ = Q.build_events(pkg)
    (pkg / Q.FOLDER).mkdir()
    events.to_csv(pkg / Q.FOLDER / "events.csv", index=False)
    ev = Q.load_events(pkg / Q.FOLDER)
    disc = ev[ev.kind == "discarded"].iloc[0]
    a, b = int(disc.start), int(disc.end)
    plan = Q.empty_plan()
    Q.drop_frames(Q.fish_plan(plan, 0), a + 1, b - 1, "interp")
    hf = (a + b) // 2
    rows = [{"event_id": e.event_id, "decision": "edit" if e.event_id == disc.event_id else "keep",
             "start": e.start, "end": e.end, "reviewer": "t", "saved_at": "", "seconds_on_item": 0, "note": "",
             "tracks": "", "anchors": "", "views": "", "top_anchor": "",
             "plan": Q.format_plan(plan) if e.event_id == disc.event_id else ""} for e in ev.itertuples()]
    pd.DataFrame(rows).to_csv(pkg / Q.FOLDER / "decisions.csv", index=False)
    names = ["mouth", "pectoral", "tail"]
    pd.DataFrame([{"event_id": disc.event_id, "frame": hf, "track": 0, "node": node, "view": view, "u": 0.0, "v": 0.0,
                   "x": 1.0 + j, "y": 2.0, "z": 3.0, "reproj_px": 0.0, "reviewer": "t", "saved_at": "",
                   "origin": "click"} for j, node in enumerate(names) for view in ("top_cam", "side2_cam")]
                 ).to_csv(pkg / Q.FOLDER / Q.MANUAL_FILE, index=False)
    table, rec = X.build(pkg)
    id1 = table[table.package_id == "ID_1"].set_index("frame")
    assert id1.loc[hf, "position_source_name"] == "manual" and id1.loc[hf, "mouth_X"] == 1.0
    assert id1.loc[a + 1, "position_source_name"] == "bridged"
    assert id1.loc[a, "position_source_name"] != "bridged"           # the key frames stay as tracked
    assert rec["checks"]["nan_positions"] == 0


def test_drop_and_keep_frames_and_older_plans():
    fp = {"drop": [], "views": [0, 1, 2]}
    Q.drop_frames(fp, 10, 15)                                        # default: rebuilt from every SLEAP detection
    Q.drop_frames(fp, 16, 16)                                        # touches the run: same method, merged
    Q.drop_frames(fp, 30, 32, "interp")
    Q.keep_frames(fp, 12, 12)                                        # D on a dropped frame gives it back
    assert fp["drop"] == [[10, 11, "sleap"], [13, 16, "sleap"], [30, 32, "interp"]]
    assert Q.drop_run_at(fp, 14) == [13, 16, "sleap"] and Q.drop_run_at(fp, 12) is None
    older = ('{"fish":{"1":{"intervals":[[100,106,"from2d"]],"anchors":[103],"views":[0,2]}},'
             '"top_anchor":true,"partner":true}')                     # plans saved earlier the same day
    plan = Q.parse_plan(older)
    assert plan["fish"]["1"] == {"drop": [[101, 102, "from2d"], [104, 105, "from2d"]], "views": [0, 2]}
    assert Q.parse_plan(Q.format_plan(plan)) == plan and Q.plan_frames(plan, {}) == (100, 106)


def test_export_finds_the_appearance_run_on_another_drive(tmp_path):
    from scripts.review import export_events as X

    pkg = tmp_path / "pkg"
    run = pkg / "appearance" / "run_a"
    run.mkdir(parents=True)
    (run / "evidence.npz").write_bytes(b"evidence")
    record = {"folder": r"G:\elsewhere\pkg\appearance\run_a", "evidence_sha256": Q.sha256(run / "evidence.npz")}
    assert X.appearance_folder(pkg, record) == run
    with pytest.raises(SystemExit):
        X.appearance_folder(pkg, {**record, "evidence_sha256": "0" * 64})          # not the same evidence


def test_events_of_one_stretch_merge_and_inherit_their_decisions():
    raw = pd.DataFrame([
        {"event_id": "E1", "kind": "discarded", "group": "identity", "start": 100, "end": 200, "track": "-1",
         "proposal": "discard", "options": "bridge|keep|discard", "detail": "d", "swap_in": "", "swap_out": ""},
        {"event_id": "E2", "kind": "pose_marked", "group": "geometry", "start": 110, "end": 190, "track": "0",
         "proposal": "bridge", "options": "bridge|keep|discard", "detail": "p", "swap_in": "", "swap_out": ""},
        {"event_id": "E3", "kind": "jump", "group": "geometry", "start": 195, "end": 210, "track": "2",
         "proposal": "bridge", "options": "bridge|keep|discard", "detail": "j", "swap_in": "", "swap_out": ""},
        {"event_id": "E4", "kind": "appearance", "group": "identity", "start": 150, "end": 900, "track": "-1",
         "proposal": "appearance", "options": "appearance|keep|discard", "detail": "a", "swap_in": "x",
         "swap_out": "y"},
        {"event_id": "E5", "kind": "jump", "group": "geometry", "start": 500, "end": 510, "track": "1",
         "proposal": "bridge", "options": "bridge|keep|discard", "detail": "j", "swap_in": "", "swap_out": ""}])
    raw["root_start"], raw["root_end"] = raw.start, raw.end
    ev = Q.merge_same_stretch(raw)
    assert list(ev.event_id) == ["E1+E2+E3", "E4", "E5"]                # appearance events stay alone
    m = ev.iloc[0]
    assert (m.start, m.end, m.group, m.kind) == (100, 210, "identity", "discarded+pose_marked+jump")
    assert (m.names_start, m.names_end) == (100, 200) and m.members == "E1;E2;E3"
    dec = {"E2": {"decision": "bridge", "start": 120, "end": 130, "tracks": "", "anchors": "", "views": "",
                  "plan": "", "reviewer": "r", "saved_at": "1"},
           "E3": {"decision": "keep", "start": 195, "end": 210, "tracks": "", "anchors": "", "views": "",
                  "plan": "", "reviewer": "r", "saved_at": "2"}}
    part = Q.merged_decision(m, raw, dec)
    assert part["decision"] == "edit" and not part["complete"]
    assert Q.parse_plan(part["plan"])["fish"]["0"]["drop"] == [[120, 130, "interp"]]
    dec["E1"] = {"decision": "appearance", "start": 100, "end": 200, "tracks": "", "anchors": "", "views": "",
                 "plan": "", "reviewer": "r", "saved_at": "3"}
    full = Q.merged_decision(m, raw, dec)
    assert full["complete"] and full["decision"] == "appearance+edit"
    manual = pd.DataFrame({"event_id": ["E2", "E9"], "frame": [1, 2]})
    assert list(Q.manual_for(manual, m).event_id) == ["E1+E2+E3"]


def test_sleap_fill_picks_the_right_detection_among_all():
    from scripts.review import dlt

    cams, nodes, kp = _plan_scene()
    n = len(nodes)
    det = np.full((n, 3, 6, 3, 2), np.nan, np.float32)
    slots = np.full((n, 3, 3), -1, np.int8)
    for k in range(3):
        det[:, :, k] = kp[:, k]
        slots[:, k] = k
    wrong = nodes.copy()
    wrong[10:20, 0] += [0, 0, 25.0]
    kp_bad = kp.copy()
    kp_bad[10:20, 0, 1] = kp[10:20, 1, 1]                           # side1: fish 0 was given fish 1's detection
    det[10:20, 1, 5] = kp[10:20, 0, 1][:, ::-1]                      # fish 0's own side1 detection, head/tail reversed
    slots[10:20, 0, 1] = 1
    det[10:20, 1, 0] = np.nan                                        # ... and no longer in its old slot
    plan = Q.empty_plan()
    Q.drop_frames(Q.fish_plan(plan, 0), 10, 19)                      # default fill: every SLEAP detection
    seg, src, _ = Q.apply_plan(wrong, kp_bad, cams, plan, {}, 0, 0, n - 1, det=det, slots=slots)
    assert np.allclose(seg[10:20, 0], nodes[10:20, 0], atol=1e-6) and (src[10:20, 0] == 2).all()
    picked = Q.rematch_2d(det[12:13], slots[12:13, 0], nodes[12:13, 0], cams, [0, 1, 2])
    assert np.allclose(picked[0, 1], kp[12, 0, 1])                  # re-ordered head first
    far = Q.rematch_2d(det[12:13], slots[12:13, 0], nodes[12:13, 0] + [0, 0, 60.0], cams, [1])
    assert np.isnan(far).all()                                       # nothing within the gate
    assert np.isfinite(dlt.project(cams[0], seg[12, 0])).all()


def test_keep_length_moves_a_node_along_the_top_ray_to_the_usual_length():
    from scripts.review import dlt

    cams = _cams()
    true = np.array([[20.0, 8.0, 30.0], [10.0, 0.0, 30.0], [0.0, 6.0, 31.0]])
    top_uv = dlt.project(cams[0], true)[None]
    bad = true[None].copy()
    bad[0, 2] = true[2] + 0.6 * (true[2] - np.linalg.inv(cams[0][:, :3]) @ -cams[0][:, 3])   # tail too deep
    med = np.linalg.norm(true - true[1], axis=1)
    fixed = Q.keep_length(bad, top_uv, cams[0], med, pect=1)
    assert np.allclose(fixed[0, 2], true[2], atol=1e-6)                          # back to the usual length
    assert np.allclose(dlt.project(cams[0], fixed[0]), top_uv[0], atol=1e-6)     # the top view is unchanged
    assert np.allclose(fixed[0, :2], bad[0, :2])                                 # within tolerance: untouched


# ---- guide: a chaotic stretch fixed per name from clicks in the top camera ---------------------------------
def _guide_scene():
    """Three fish (bodies by name) on straight lines; tracks 0 and 1 exchange names on frame 15; the tracked
    3D inside frames 10-19 is garbage (parts of different fish mixed)."""
    cams, true, kp = _plan_scene()
    n = len(true)
    names = np.tile(np.array([0, 1, 2], np.int8), (n, 1))
    names[15:] = [1, 0, 2]
    tracked = np.stack([true[t, names[t]] for t in range(n)])        # track k carries the body named names[t, k]
    rng = np.random.default_rng(0)
    tracked[10:20] = tracked[10:20][:, [1, 2, 0]] + rng.normal(0, 8, (10, 3, 3, 3))
    return cams, true, kp, names, tracked


def _key(cams, X, head=None):
    from scripts.review import dlt

    key = {"top": dlt.project(cams[0], X)[0].tolist(), "head": None, "side": None}
    if head is not None:
        key["head"] = dlt.project(cams[0], head)[0].tolist()
    return key


def test_guide_moves_each_name_as_one_body_through_the_clicks():
    cams, true, kp, names, tracked = _guide_scene()
    plan = Q.empty_plan()
    plan["guide"] = {"a": 10, "b": 19, "labels": [0, 1, 2],
                     "keys": {str(lab): {"15": _key(cams, true[15, lab, 1])} for lab in range(3)}}
    seg, src, _claimed = Q.apply_plan(tracked, kp, cams, plan, {}, 0, 0, 29, names=names)
    assert np.allclose(seg[:10], tracked[:10]) and np.allclose(seg[20:], tracked[20:])   # outside: as tracked
    for t in range(10, 20):
        for k in range(3):                                           # each track holds the body of its name
            assert np.allclose(seg[t, k], true[t, names[t, k]], atol=1e-6), (t, k)
    assert (src[10:20] == Q.PLAN_SOURCES.index("guide")).all() and (src[:10] == 0).all()
    with pytest.raises(ValueError, match="names"):
        Q.apply_plan(tracked, kp, cams, plan, {}, 0, 0, 29)
    back = Q.parse_plan(Q.format_plan(plan))
    assert back["guide"] == Q.normalize_guide(plan["guide"])
    assert Q.plan_frames(back, {}) == (9, 20)


def test_guide_click_off_the_straight_line_bends_the_course_and_a_drag_turns_the_fish():
    cams, true, kp, names, tracked = _guide_scene()
    lab = 2
    detour = true[15, lab, 1] + [0.0, 12.0, 0.0]                     # the fish swam 12 mm aside at frame 15
    head = detour + [0.0, 10.0, 0.0]                                 # ... facing +y there
    plan = Q.empty_plan()
    plan["guide"] = {"a": 10, "b": 19, "labels": [lab], "keys": {str(lab): {"15": _key(cams, detour, head)}}}
    seg, src, _claimed = Q.apply_plan(tracked, kp, cams, plan, {}, 0, 0, 29, names=names)
    k = int(np.flatnonzero(names[15] == lab)[0])
    assert np.allclose(seg[15, k, 1], detour, atol=1e-6)
    mouth = seg[15, k, 0] - seg[15, k, 1]
    assert np.allclose(mouth / np.linalg.norm(mouth), [0, 1, 0], atol=1e-6)
    assert np.isclose(np.linalg.norm(mouth), 10.0)                   # body lengths kept
    tail = seg[15, k, 2] - seg[15, k, 1]
    assert np.allclose(tail / np.linalg.norm(tail), [0, -1, 0], atol=1e-6)
    assert np.allclose(seg[12, k, 1], true[12, lab, 1] + [0, 12.0 * 3 / 6, 0], atol=1e-6)   # linear in between
    others = [j for j in range(3) if j != k]
    assert np.allclose(seg[10:20, others], tracked[10:20, others])   # names not guided stay as they were
    assert (src[10:20, others] == 0).all()


def test_guide_depth_from_a_side_click():
    from scripts.review import dlt

    cams, true, kp, names, tracked = _guide_scene()
    lab = 0
    deeper = true[15, lab, 1] + [0.0, 0.0, 20.0]                     # top cannot see this depth; side1 can
    key = _key(cams, deeper)
    key["side"] = [1, *dlt.project(cams[1], deeper)[0].tolist()]
    plan = Q.empty_plan()
    plan["guide"] = {"a": 10, "b": 19, "labels": [lab], "keys": {str(lab): {"15": key}}}
    seg, _src, _claimed = Q.apply_plan(tracked, kp, cams, plan, {}, 0, 0, 29, names=names)
    k = int(np.flatnonzero(names[15] == lab)[0])
    assert np.allclose(seg[15, k, 1], deeper, atol=1e-5)
    plan["guide"]["keys"][str(lab)]["15"]["side"] = None             # without it: the depth of the two ends
    seg2, _src, _claimed = Q.apply_plan(tracked, kp, cams, plan, {}, 0, 0, 29, names=names)
    assert np.isclose(seg2[15, k, 1, 2], true[15, lab, 1, 2], atol=1e-5)


def test_guide_key_frames_are_about_half_a_second_apart():
    assert Q.guide_key_frames(128340, 128654, 166.0) == [128418, 128497, 128576]
    assert Q.guide_key_frames(10, 12, 166.0) == [11]
    assert Q.normalize_guide(None) is None


def test_guided_edit_is_exported_as_guided(tmp_path, monkeypatch):
    from scripts.review import dlt
    from scripts.review import export_events as X

    monkeypatch.setattr(Q, "MIN_START_S", 0.0)
    pkg = _package(tmp_path)
    monkeypatch.setattr(Q, "id_pass_state", lambda package, pkg_, min_start_s=0.0: _state(package, pkg_))
    cams = _cams()
    calls = iter(range(3))
    monkeypatch.setattr(dlt, "fit", lambda xyz, uv, n=None: cams[next(calls)])
    with np.load(pkg / "review_data.npz") as z:
        arrays = dict(z)
    nodes = arrays["nodes3d_filled"].astype(float)
    n = len(nodes)
    kp = np.stack([np.stack([dlt.project(P, nodes[:, k].reshape(-1, 3)).reshape(n, 3, 2) for P in cams], axis=1)
                   for k in range(3)], axis=1)
    arrays.update(kp2d=kp, proj2d=np.zeros((n, 3, 3, 2)))
    np.savez(pkg / "review_data.npz", **arrays)
    events, _ = Q.build_events(pkg)
    (pkg / Q.FOLDER).mkdir()
    events.to_csv(pkg / Q.FOLDER / "events.csv", index=False)
    ev = Q.load_events(pkg / Q.FOLDER)
    disc = ev[ev.kind == "discarded"].iloc[0]
    a, b = int(disc.start), int(disc.end)
    plan = Q.empty_plan()
    plan["guide"] = {"a": a, "b": b, "labels": [0, 1, 2], "keys": {}}
    rows = [{"event_id": e.event_id, "decision": "edit" if e.event_id == disc.event_id else "keep",
             "start": e.start, "end": e.end, "reviewer": "t", "saved_at": "", "seconds_on_item": 0, "note": "",
             "tracks": "", "anchors": "", "views": "", "top_anchor": "",
             "plan": Q.format_plan(plan) if e.event_id == disc.event_id else ""} for e in ev.itertuples()]
    pd.DataFrame(rows).to_csv(pkg / Q.FOLDER / "decisions.csv", index=False)
    table, rec = X.build(pkg)
    inside = table[(table.frame >= a) & (table.frame <= b)]
    assert len(inside) == 3 * (b - a + 1) and (inside.position_source_name == "guided").all()
    assert inside.identity_ok.all() and inside.position_ok.all()
    outside = table[(table.frame == a - 1)]
    assert (outside.position_source_name != "guided").all()
    assert rec["checks"]["nan_positions"] == 0


def test_guide_key_depth_from_both_side_cameras_and_not_when_ambiguous():
    from scripts.review import dlt

    cams, true, kp, names, tracked = _guide_scene()
    lab, f = 0, 15
    deeper = true[f, lab, 1] + [0.0, 0.0, 20.0]
    # every SLEAP detection (n, V, D, N, 2): fish 0 deeper than tracked in both side cameras, the others as tracked
    det = np.full((30, 3, 3, 3, 2), np.nan)
    for t in range(30):
        for k in range(3):
            body = true[t, k] + ([0.0, 0.0, 20.0] if (t, k) == (f, lab) else 0.0)
            for v in range(3):
                det[t, v, k] = dlt.project(cams[v], body)
    plan = Q.empty_plan()
    plan["guide"] = {"a": 10, "b": 19, "labels": [lab], "keys": {str(lab): {str(f): _key(cams, deeper)}}}
    seg, _src, _claimed = Q.apply_plan(tracked, kp, cams, plan, {}, 0, 0, 29, det=det, names=names)
    k = int(np.flatnonzero(names[f] == lab)[0])
    assert np.allclose(seg[f, k, 1], deeper, atol=1e-4)
    depths = Q.guide_key_depths(Q.normalize_guide(plan["guide"]), lab, [], cams, det, 0)
    assert depths[f][1] == "auto"
    det2 = det.copy()                                                # side1 only sees it: no two-camera agreement
    det2[f, 2] = np.nan
    assert Q.side_depth(det2[f], cams, plan["guide"]["keys"][str(lab)][str(f)]["top"]) is None


def test_guide_key_frames_are_capped_for_long_stretches():
    fps = 166.0
    a, b = 327005, 329407                                            # P_1_2 item 82, 14.5 s
    frames = Q.guide_key_frames(a, b, fps)
    assert len(frames) == Q.GUIDE_MAX_KEYS
    assert Q.guide_tolerance(a, b, fps) >= 2


def test_guide_swap_hint_only_for_a_clear_exchange():
    near = {0: [0.0, 0, 0], 1: [50.0, 0, 0], 2: [0.0, 80, 0]}
    assert Q.guide_swap_hint(near, {0: [1.0, 0, 0], 1: [51.0, 0, 0], 2: [0, 81.0, 0]}) is None
    hint = Q.guide_swap_hint(near, {0: [51.0, 0, 0], 1: [1.0, 0, 0], 2: [0, 81.0, 0]})
    assert hint == ((0, 1), (1, 0))
    assert Q.guide_swap_hint({0: [0.0, 0, 0], 1: [5.0, 0, 0]}, {0: [5.0, 0, 0], 1: [0.0, 0, 0]}) is None  # too close
