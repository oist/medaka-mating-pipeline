"""Merge v1 and p2 BORIS exports onto the p2 ethogram.

Raw BORIS CSVs are read, never modified. Every raw label must appear in
ethogram_map.csv or the run stops. "Not annotated" is kept distinct from
"annotated, zero events" through coverage.csv.

Usage:
    .venv\\Scripts\\python.exe analyses\\20261209_boris_ethogram_merge\\merge.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MARKERS = {"ready"}
# Behaviours whose annotation in p2 was not systematic across videos.
P2_PARTIAL = {"approach"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def recording_of(path: Path) -> str:
    return path.stem.removesuffix("_FCMC")


def load_map(path: Path) -> pd.DataFrame:
    m = pd.read_csv(path, dtype=str).fillna("")
    m["key"] = m["behavior_raw"].str.strip().str.lower()
    dup = m[m.duplicated(["version", "key"], keep=False)]
    if not dup.empty:
        raise ValueError(f"Duplicate map rows:\n{dup}")
    return m


def pair_events(raw: pd.DataFrame, rec: str) -> pd.DataFrame:
    """START/STOP -> one row per event; POINT -> zero-length event."""
    rows = []
    for (subj, beh), g in raw.groupby(["Subject", "Behavior"], dropna=False, sort=False):
        g = g.sort_values("Time", kind="stable")
        for _, r in g[g["Behavior type"] == "POINT"].iterrows():
            rows.append((subj, beh, "POINT", r["Time"], r["Time"]))
        ss = g[g["Behavior type"].isin(["START", "STOP"])]
        types = ss["Behavior type"].tolist()
        if types != ["START", "STOP"] * (len(types) // 2) or len(types) % 2:
            raise ValueError(f"{rec}: unpaired START/STOP for {subj} {beh}: {types}")
        t = ss["Time"].to_numpy()
        rows += [(subj, beh, "STATE", t[i], t[i + 1]) for i in range(0, len(t), 2)]
    other = set(raw["Behavior type"]) - {"START", "STOP", "POINT"}
    if other:
        raise ValueError(f"{rec}: unknown Behavior type {other}")
    return pd.DataFrame(rows, columns=["subject", "behavior_raw", "event_type", "start_s", "stop_s"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--boris", type=Path, default=REPO / "archive" / "boris")
    ap.add_argument("--map", type=Path, default=HERE / "ethogram_map.csv")
    ap.add_argument("--coverage-overrides", type=Path, default=HERE / "coverage_overrides.csv")
    ap.add_argument("--out", type=Path, default=HERE / "output")
    a = ap.parse_args()

    sources = {"v1": sorted(a.boris.glob("*_FCMC.csv")), "p2": sorted((a.boris / "p2").glob("*_FCMC.csv"))}
    for v, fs in sources.items():
        if not fs:
            raise FileNotFoundError(f"No {v} BORIS files under {a.boris}")
    m = load_map(a.map)
    a.out.mkdir(parents=True, exist_ok=True)

    manifest, events, per_file, unmapped = [], [], [], []
    for version, files in sources.items():
        vmap = m[m["version"] == version].set_index("key")
        for f in files:
            rec = recording_of(f)
            manifest.append({"version": version, "recording": rec, "path": str(f), "sha256": sha256(f)})
            raw = pd.read_csv(f)
            ev = pair_events(raw, rec)
            keys = ev["behavior_raw"].astype(str).str.strip().str.lower()
            missing = sorted(set(keys) - set(vmap.index))
            unmapped += [(version, rec, k) for k in missing]
            ev["version"], ev["recording"] = version, rec
            for col in ("p2_fine", "p2_coarse", "status"):
                ev[col] = keys.map(vmap[col]) if len(ev) else []
            ev["duration_s"] = ev["stop_s"] - ev["start_s"]
            events.append(ev)
            per_file.append({
                "version": version, "recording": rec,
                "raw_rows": len(raw),
                "raw_rows_expected": int((raw["Behavior type"] == "POINT").sum()
                                         + (raw["Behavior type"] != "POINT").sum() // 2),
                "events": len(ev),
                "non_marker_events": int((~ev["p2_fine"].isin(MARKERS)).sum()) if len(ev) else 0,
            })
    if unmapped:
        raise ValueError("Labels missing from ethogram_map.csv:\n" + "\n".join(map(str, unmapped)))

    ev = pd.concat(events, ignore_index=True)
    ev = ev[["version", "recording", "subject", "behavior_raw", "p2_fine", "p2_coarse",
             "status", "event_type", "start_s", "stop_s", "duration_s"]]
    pf = pd.DataFrame(per_file)
    bad = pf[pf["raw_rows_expected"] != pf["events"]]
    if not bad.empty:
        raise ValueError(f"Event count changed during pairing:\n{bad}")

    # Ready markers (analysis start candidates).
    ready = (ev[ev["p2_fine"] == "ready"].groupby(["version", "recording"])["start_s"]
             .agg(["count", "min"]).rename(columns={"count": "n_ready", "min": "ready_s"}))
    ready = pf[["version", "recording"]].merge(ready.reset_index(), how="left")
    ready["n_ready"] = ready["n_ready"].fillna(0).astype(int)

    # Coverage defaults: coded / not_coded / not_annotated / unknown / coarse_only.
    fine_all = sorted(set(m["p2_fine"]) - {"PENDING", "", *MARKERS})
    v1_fine = set(m.loc[m["version"] == "v1", "p2_fine"]) - {"PENDING", "", *MARKERS}
    v1_pending_coarse = set(m.loc[(m["version"] == "v1") & (m["p2_fine"] == "PENDING"), "p2_coarse"])
    cov = []
    for r in pf.itertuples():
        for b in fine_all:
            if r.version == "p2" and r.events == 0:
                s, basis = "not_annotated", "empty export; user 2026-12-09: not yet watched"
            elif r.version == "v1":
                if b in v1_fine:
                    s, basis = "coded", "in v1 ethogram"
                elif b in ("attack", "attempted att") and "attack_any" in v1_pending_coarse:
                    s, basis = "coarse_only", "v1 Dash fine class pending"
                else:
                    s, basis = "not_coded", "not in v1 ethogram"
            elif b in P2_PARTIAL:
                present = ((ev["recording"] == r.recording) & (ev["p2_fine"] == b)).any()
                s, basis = ("coded", "events present") if present else ("unknown", "approach not coded in every p2 video")
            else:
                s, basis = "coded", "in p2 ethogram"
            cov.append({"version": r.version, "recording": r.recording, "p2_fine": b, "coverage": s, "basis": basis})
    cov = pd.DataFrame(cov)
    if a.coverage_overrides.exists():
        o = pd.read_csv(a.coverage_overrides, dtype=str)
        cov = cov.merge(o[["recording", "p2_fine", "coverage", "basis"]], on=["recording", "p2_fine"],
                        how="left", suffixes=("", "_override"))
        hit = cov["coverage_override"].notna()
        cov.loc[hit, "coverage"] = cov.loc[hit, "coverage_override"]
        cov.loc[hit, "basis"] = "override: " + cov.loc[hit, "basis_override"].fillna("")
        cov = cov.drop(columns=["coverage_override", "basis_override"])

    # Items for human review.
    directional = ev["subject"].astype(str).str.contains("t") | (ev["subject"] == "m1m2")
    odd = ev[~ev["p2_fine"].isin(MARKERS | {"spawn"}) & ~directional]
    odd = pd.concat([odd, ev[(ev["p2_fine"] == "wrap") & (ev["subject"] == "m2")]]).drop_duplicates()
    spawn_end = ev[(ev["p2_fine"] == "spawn") & (ev["start_s"] >= 2099.0)]

    ev.to_csv(a.out / "events_merged.csv", index=False)
    cov.to_csv(a.out / "coverage.csv", index=False)
    ready.to_csv(a.out / "ready_times.csv", index=False)
    pf.to_csv(a.out / "per_file_counts.csv", index=False)
    odd.to_csv(a.out / "review_odd_subjects.csv", index=False)
    (a.out / "inputs_manifest.json").write_text(
        json.dumps({"map_sha256": sha256(a.map), "files": manifest}, indent=1), encoding="utf-8")

    summary = {
        "files": pf.groupby("version").size().to_dict(),
        "events": len(ev),
        "events_by_status": ev["status"].value_counts().to_dict(),
        "pending_events_by_raw": ev.loc[ev["status"] == "pending", "behavior_raw"].value_counts().to_dict(),
        "ready_missing": ready.loc[ready["n_ready"] == 0, "recording"].tolist(),
        "ready_multiple": ready.loc[ready["n_ready"] > 1, "recording"].tolist(),
        "p2_not_annotated": pf.loc[(pf["version"] == "p2") & (pf["events"] == 0), "recording"].tolist(),
        "files_marker_only": pf.loc[(pf["events"] > 0) & (pf["non_marker_events"] == 0), "recording"].tolist(),
        "odd_subject_events": len(odd),
        "spawn_at_video_end": spawn_end["recording"].tolist(),
        "coverage_counts": cov.groupby(["version", "coverage"]).size().rename("n").reset_index().to_dict("records"),
    }
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
