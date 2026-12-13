"""Synthetic checks of the event logic in approach_initiative.py; run before the real run.

    .venv\\Scripts\\python.exe analyses/20261208_approach_initiative/check_approach.py

Every check builds a small recording with known motion and asserts what the analysis
must report. Exit code 0 = all passed.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "approach", HERE / "approach_initiative.py"
)
ai = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ai)

FPS = 166.0
CFG = {
    "fps": FPS,
    "analysis_start_s": 0.0,
    "threshold_mm": 30.0,
    "merge_gap_s": 0.5,
    "window_half_s": 0.5,
    "sensitivity_window_half_s": [0.25],
}


def recording(female_x: np.ndarray, male_x: np.ndarray) -> dict:
    """F and M1 move along x; M2 sits far away. One ID-pass segment, all measured."""
    n = len(female_x)
    pos = np.zeros((n, 3, 3))
    pos[:, 0, 0] = female_x
    pos[:, 1, 0] = male_x
    pos[:, 2, :] = [500.0, 500.0, 500.0]
    return {
        "frames": np.arange(n),
        "pos": pos,
        "measured": np.ones((n, 3), bool),
        "seg_id": np.zeros(n, np.int64),
        "n": n,
    }


def ramp(n: int, start: float, stop: float, at: int, length: int) -> np.ndarray:
    """Constant ``start``, a linear move to ``stop`` over frames at .. at+length, then ``stop``."""
    x = np.full(n, start)
    x[at : at + length] = np.linspace(start, stop, length)
    x[at + length :] = stop
    return x


def test_decomposition_is_exact_for_one_mover() -> None:
    p_f = np.column_stack([np.linspace(0, 20, 50), np.zeros(50), np.zeros(50)])
    p_m = np.tile([100.0, 0.0, 0.0], (50, 1))
    f, m = ai.movement_toward(p_f, p_m)
    assert abs(f - 20.0) < 1e-9 and abs(m) < 1e-9, (f, m)


def test_female_approaches_and_male_leaves() -> None:
    n = 2000
    female = ramp(
        n, 0.0, 40.0, at=300, length=200
    )  # female swims 0 -> 40 (to 10 mm from M)
    male = ramp(n, 50.0, 120.0, at=1200, length=200)  # later the male swims away
    bouts, events = ai.approach_events(recording(female, male), CFG)
    m1 = events[events.male == "M1"].set_index("kind")
    assert list(m1.index) == ["approach", "departure"], m1
    assert bool(m1.loc["approach", "female_led"]) is True
    assert bool(m1.loc["departure", "female_led"]) is False
    assert (bouts.male == "M2").sum() == 0


def test_jitter_at_threshold_makes_one_bout() -> None:
    n = 2000
    female = np.zeros(n)
    male = np.full(n, 50.0)
    male[400:1400] = 20.0
    male[800:830] = 31.0  # 0.18 s apart: shorter than merge_gap_s, so the same bout
    bouts, _ = ai.approach_events(recording(female, male), CFG)
    assert len(bouts[bouts.male == "M1"]) == 1, bouts


def test_unusable_frames_censor_the_event() -> None:
    n = 2000
    female = ramp(n, 0.0, 40.0, at=300, length=200)
    rec = recording(female, np.full(n, 50.0))
    rec["pos"][380:390] = np.nan  # a gap of unusable frames inside the approach window
    _, events = ai.approach_events(rec, CFG)
    approach = events[(events.male == "M1") & (events.kind == "approach")]
    assert approach.empty or not approach.scored.any(), approach


def main() -> None:
    checks = [v for k, v in globals().items() if k.startswith("test_")]
    for check in checks:
        check()
        print(f"ok  {check.__name__}")
    print(f"{len(checks)} checks passed")


if __name__ == "__main__":
    main()
