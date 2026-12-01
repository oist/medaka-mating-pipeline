"""Per-frame F / M1 / M2 names of a review package from an ID-pass ledger, as ``id_pass_gui`` shows them.

The ledger's ``label`` events name the corrected fish once and its ``swap`` events move the data
between tracks (``ledger.static_labels`` / ``swap_list`` / ``owner_series``). The names exist on every
frame once the fish are named, whether or not that frame was found usable; ``verified`` says where
the reviewer's names are certified (inside a segment of ``id_segments.csv``, or a range the
reviewer resolved in the correction pass, see ``id_correct``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.review.ledger import EVENT_COLUMNS, owner_series, read_csv, static_labels, swap_list

LABELS = ("F", "M1", "M2")


@dataclass
class LedgerNames:
    label: np.ndarray        # (n, K) int8: index into LABELS of the name on each track, -1 unnamed
    verified: np.ndarray     # (n,) bool: inside a usable segment of id_segments.csv
    unusable: np.ndarray     # (n,) bool: inside an X range of the ledger
    ledger: Path

    def name(self, t: int, k: int) -> str:
        i = int(self.label[t, k])
        return LABELS[i] if i >= 0 else ""


def names_from_events(events: pd.DataFrame, fish_ids: list[str], frames: np.ndarray) -> np.ndarray:
    """``(len(frames), K)`` label index per track (-1: the corrected fish there has no name)."""
    labels = static_labels(events, fish_ids)
    owner = owner_series(len(fish_ids), swap_list(events, fish_ids), frames)
    # As in the GUI, the first names hold for the whole recording, also before the frame they were given at.
    lut = np.array([LABELS.index(labels[f]) if labels.get(f) in LABELS else -1 for f in fish_ids], np.int8)
    return lut[owner]


def segment_mask(segments: pd.DataFrame, first: int, n: int) -> np.ndarray:
    mask = np.zeros(n, bool)
    for r in segments.itertuples():
        mask[max(0, int(r.start) - first): max(0, int(r.end) - first + 1)] = True
    return mask


def range_mask(events: pd.DataFrame, kind: str, first: int, n: int) -> np.ndarray:
    mask = np.zeros(n, bool)
    e = events[events["kind"] == kind]
    for a, b in zip(e["frame"], e["frame_end"]):
        lo = int(a)
        hi = int(b) if str(b).strip() not in ("", "nan") else lo
        lo, hi = min(lo, hi), max(lo, hi)
        mask[max(0, lo - first): max(0, hi - first + 1)] = True
    return mask


def load_ledger_names(ledger: Path, fish_ids: list[str], frames: np.ndarray) -> LedgerNames:
    ledger = Path(ledger)
    events = read_csv(ledger / "human_events.csv", EVENT_COLUMNS)
    first, n = int(frames[0]), len(frames)
    label = names_from_events(events, fish_ids, frames) if len(events) else np.full((n, len(fish_ids)), -1, np.int8)
    seg_path = ledger / "id_segments.csv"
    verified = segment_mask(pd.read_csv(seg_path), first, n) if seg_path.is_file() else np.zeros(n, bool)
    return LedgerNames(label=label, verified=verified, unusable=range_mask(events, "danger", first, n), ledger=ledger)
