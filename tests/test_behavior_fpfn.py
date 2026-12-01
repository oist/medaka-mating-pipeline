import numpy as np

from scripts.analysis.behavior_fpfn import classify, merge_runs, runs


def test_runs_half_open():
    m = np.array([0, 1, 1, 0, 1, 0, 0, 1], bool)
    assert runs(m).tolist() == [[1, 3], [4, 5], [7, 8]]
    assert runs(np.zeros(4, bool)).shape == (0, 2)


def test_merge_runs_joins_short_gaps_only():
    r = np.array([[0, 5], [7, 9], [20, 22]])
    assert merge_runs(r, 2).tolist() == [[0, 9], [20, 22]]
    assert merge_runs(r, 0).tolist() == r.tolist()


def test_classify_follows_v8_bookkeeping():
    # y: 1 = BORIS class, 0 = none, -1 = other behaviour / invalid
    y = np.array([0, 0, 1, 1, 1, 1, 0, 0, -1, -1, 0, 0, 0, 1, 1, 1, 1, 0])
    yb = y.copy()
    valid = np.ones(len(y), bool)
    pred = np.zeros(len(y), bool)
    pred[2:5] = True      # 3 of 4 frames of the first bout -> found, a TP run
    pred[8:10] = True     # only on "other behaviour" frames -> FP_other
    pred[11:12] = True    # on a "none" frame -> FP
    pred[13:14] = True    # 1 of 4 frames of the second bout -> bout missed (FN), run is a TP run
    machine, bouts = classify(y, yb, valid, pred)
    kinds = [m[2] for m in machine]
    assert kinds == ["TP_run", "FP_other", "FP", "TP_run"]
    assert [(b[0], b[1], b[4]) for b in bouts] == [(2, 6, True), (13, 17, False)]


def test_classify_scores_only_usable_frames_of_a_bout():
    # a bout interrupted by excluded frames is one bout; only its y == 1 frames are scored
    yb = np.array([0, 1, 1, 1, 1, 1, 1, 0])
    y = np.array([0, 1, 1, -1, -1, 1, 1, 0])
    valid = np.array([1, 1, 1, 0, 0, 1, 1, 1], bool)
    pred = np.array([0, 1, 1, 0, 0, 0, 0, 0], bool)
    _machine, bouts = classify(y, yb, valid, pred)
    assert len(bouts) == 1
    a, b, usable, frac, found = bouts[0]
    assert (a, b, usable) == (1, 7, 4)
    assert frac == 0.5 and found


def test_error_table_counts_machine_and_boris_against_the_reviewer():
    import pandas as pd

    from scripts.analysis.behavior_fpfn import error_table

    cand = pd.DataFrame({"candidate_id": list("abcdef"), "target": ["qc"] * 6,
                         "kind": ["FP", "FP", "FN", "FN", "TP", "FP_other"]})
    labels = pd.DataFrame({"candidate_id": list("abcdef"), "q1": ["yes", "none", "partial", "other", "yes", "cant"],
                           "blind": ["1", "1", "1", "1", "0", ""]})
    t = error_table(cand, labels).set_index(["target", "source"])
    m, b = t.loc[("qc", "machine")], t.loc[("qc", "BORIS")]
    assert (m.TP, m.FP, m.FN, m.TN, m.reviewed, m.cant_judge) == (1, 1, 1, 1, 4, 1)   # e is not blind: left out
    assert (b.TP, b.FP, b.FN, b.TN) == (1, 1, 1, 1)
    assert t.loc[("att", "machine")].reviewed == 0


def test_blind_flag():
    import pytest

    pytest.importorskip("PyQt5")
    from scripts.analysis.behavior_fpfn_gui import blind_flag

    assert blind_flag(False, {}, "yes", "") == "1"
    assert blind_flag(True, {}, "yes", "") == "0"
    blind = {"q1": "yes", "q1_other": "", "blind": "1"}
    assert blind_flag(True, blind, "yes", "") == "1"                 # unchanged answer re-saved in browse mode
    assert blind_flag(True, blind, "none", "") == "0"                # changed after seeing the verdicts
    assert blind_flag(False, {"q1": "yes", "blind": "0"}, "yes", "") == "0"
    assert blind_flag(False, {"q1": "yes"}, "none", "") == "1"       # rows from before the column: blind
