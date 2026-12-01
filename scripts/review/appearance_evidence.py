"""What the appearance model sees, frame by frame, for one review package (for ``id_pass_gui --appearance``).

``python -m scripts.review.appearance_evidence <package> --run <appearance run folder> [--candidate S]``

An appearance run (``medaka-3d`` ``analyses/20261127_appearance_60s``; Registration 4) cuts 64x64 crops
of every chain slot in every view, embeds them with a contrastive encoder trained on that recording,
and names whole chain intervals by their nearest identity centroid (candidates N / S / G). This tool
turns that run into per-frame evidence on the package's own tracks ``ID_1..ID_3``:

* ``slot_of_pid`` - the chain slot at the package track's 3D position (mutual nearest, ``--match-mm``);
* ``cand_label`` - the candidate's name (F/M1/M2 index) of each package track, as in ``appearance_pass``;
* ``logp`` - per frame and package track, the summed log-posterior over the views of each identity,
  from every *clean* crop (lower-risk and warning intervals): ``log softmax(-|e - c_k|^2 / tau_view)``,
  where ``c_k`` is the mean embedding of the clean lower-risk crops the candidate names ``k`` and
  ``tau_view`` the run's own calibrated temperature. NaN where no clean crop exists;
* ``crop_row`` - per view, frame and package track, the row of that crop in the run's
  ``clean[_warning]/<view>.npz`` (``-1`` none; ``crop_part`` 0 lower risk, 1 warning), so the GUI shows
  the very crops the model used;
* ``gallery`` - 12 clean crops per identity and view, spread over the recording, the model's picture of
  each fish.

The centroids here are plain means of clean crops under the candidate's names, a diagnostic
re-computation, not the run's own fragment-weighted centroids; ``evidence.json`` records the
nearest-centroid agreement with the candidate's names per view. Code identities are named F/M1/M2
with the permutation that ``appearance_pass`` found (``seed.json`` of the matching appearance-pass
folder) or, without one, the same rule on the ID-pass's first usable segment - the only thing read
from the human review.

Writes ``<package>/appearance/<run name>/evidence.npz`` and ``evidence.json`` (input SHA-256).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import zipfile
from pathlib import Path

import numpy as np

from scripts.review.appearance_pass import LABELS, align, id_pass_labels, match_codes

VIEWS = ("top_cam", "side1_cam", "side2_cam")
GALLERY_N = 12
CROP = 64


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def npz_memmap(path: Path, name: str) -> np.ndarray:
    """Memory-map array ``name`` of an *uncompressed* ``.npz`` (``np.savez``) without reading it."""
    with zipfile.ZipFile(path) as zf:
        info = zf.getinfo(f"{name}.npy")
        if info.compress_type != zipfile.ZIP_STORED:
            raise ValueError(f"{path}:{name} is compressed; cannot memory-map")
    with open(path, "rb") as f:
        f.seek(info.header_offset)
        local = f.read(30)
        n_name, n_extra = int.from_bytes(local[26:28], "little"), int.from_bytes(local[28:30], "little")
        f.seek(info.header_offset + 30 + n_name + n_extra)
        version = np.lib.format.read_magic(f)
        read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = read(f)
        offset = f.tell()
    return np.memmap(path, dtype=dtype, mode="r", shape=shape, offset=offset, order="F" if fortran else "C")


def log_softmax(x: np.ndarray) -> np.ndarray:
    m = x.max(axis=-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=-1, keepdims=True))


def run_alignment(package: Path, run: Path, candidate: str, code_pid: np.ndarray,
                  fish_ids: list[str]) -> tuple[dict[int, int], dict]:
    seed = package / f"appearance_pass_{candidate}__{run.name}" / "seed.json"
    if seed.is_file():
        perm = json.loads(seed.read_text(encoding="utf-8"))["alignment"]["permutation_code_to_label"]
        return {int(k[2:]): LABELS.index(v) for k, v in perm.items()}, {"from": str(seed)}
    ref, start = id_pass_labels(package / "id_pass", code_pid.shape[0], fish_ids)
    mapping, info = align(code_pid, ref, start)
    return mapping, {"from": "id_pass first usable segment", **info}


def build(package: Path, run: Path, candidate: str = "S", match_mm: float = 1.0) -> tuple[dict, dict]:
    inputs = json.loads((run / "bundle" / "inputs.json").read_text(encoding="utf-8"))
    chain_path = Path(inputs["chain"]["path"])
    tracks_path = run / "evaluation" / f"identity_tracks_{candidate}.npz"
    summary = json.loads((run / "evaluation" / "summary.json").read_text(encoding="utf-8"))
    with np.load(package / "review_data.npz") as z:
        fish_ids = [str(f) for f in z["fish_ids"]]
        pkg_xyz = z["xyz"].astype(float)
        frames = z["frames"].astype(int)
    if frames[0] != 0:
        raise SystemExit("package frames must start at 0 (run frames are recording frames)")
    with np.load(chain_path) as z:
        chain_xyz = z["xyz"].astype(float)
    with np.load(tracks_path) as z:
        name = z["name"].astype(np.int8)                     # (n, slot) identity code
        id_xyz = z["xyz_by_identity"].astype(float)
    n = len(frames)
    if chain_xyz.shape[0] != n or name.shape[0] != n:
        raise SystemExit(f"frames differ: package {n}, chain {chain_xyz.shape[0]}, run {name.shape[0]}")
    slot_of_pid = match_codes(pkg_xyz, chain_xyz, match_mm)       # (n, pid) chain slot
    code_pid = match_codes(pkg_xyz, id_xyz, match_mm)             # (n, pid) identity code, as appearance_pass
    mapping, align_info = run_alignment(package, run, candidate, code_pid, fish_ids)
    lut = np.array([mapping[0], mapping[1], mapping[2]], np.int8)
    cand_label = np.where(code_pid >= 0, lut[np.clip(code_pid, 0, 2)], -1).astype(np.int8)

    logp = np.zeros((n, 3, 3), np.float32)
    n_views = np.zeros((n, 3), np.int8)
    crop_row = np.full((len(VIEWS), n, 3), -1, np.int32)
    crop_part = np.zeros((len(VIEWS), n, 3), np.int8)
    gallery = np.zeros((3, len(VIEWS), GALLERY_N, CROP, CROP, 3), np.uint8)
    agreement, hashes = {}, {}
    rng = np.random.default_rng(0)
    for v, view in enumerate(VIEWS):
        tau = float(summary["calibration"][view]["tau"])
        parts = []
        for part, (sub, emb_dir) in enumerate((("clean", "embeddings"), ("clean_warning", "embeddings_warning"))):
            meta_path = run / sub / f"{view}.npz"
            emb_path = run / emb_dir / f"{view}.npy"
            with np.load(meta_path) as z:
                meta = {k: z[k] for k in ("frame", "slot", "clean")}
            emb = np.load(emb_path).astype(np.float32)
            if emb.shape[0] != meta["frame"].shape[0]:
                raise SystemExit(f"{emb_path}: {emb.shape[0]} rows, {meta_path}: {meta['frame'].shape[0]}")
            hashes[f"{emb_dir}/{view}.npy"] = sha256(emb_path)
            parts.append((part, meta, emb))
        # Centroids: clean lower-risk crops under the candidate's identity names.
        _, meta0, emb0 = parts[0]
        ident0 = name[meta0["frame"], meta0["slot"]]
        use0 = meta0["clean"] & (ident0 >= 0)
        cent = np.stack([emb0[use0 & (ident0 == k)].mean(axis=0) for k in range(3)])
        d0 = ((emb0[use0, None, :] - cent[None]) ** 2).sum(axis=2)
        agreement[view] = round(float((d0.argmin(axis=1) == ident0[use0]).mean()), 4)
        for part, meta, emb in parts:
            keep = meta["clean"]
            fr, sl = meta["frame"][keep], meta["slot"][keep]
            lp = log_softmax(-((emb[keep, None, :] - cent[None]) ** 2).sum(axis=2) / tau)   # (m, code)
            lp = lp[:, np.argsort(lut)]                                                        # code -> label order
            rows = np.flatnonzero(keep)
            # chain slot -> package track at that frame
            pid_of = np.full((n, 3), -1, np.int8)
            for p in range(3):
                s = slot_of_pid[:, p]
                ok = s >= 0
                pid_of[np.flatnonzero(ok), s[ok]] = p
            pid = pid_of[fr, sl]
            ok = pid >= 0
            np.add.at(logp, (fr[ok], pid[ok]), lp[ok])
            np.add.at(n_views, (fr[ok], pid[ok]), 1)
            crop_row[v, fr[ok], pid[ok]] = rows[ok]
            crop_part[v, fr[ok], pid[ok]] = part
        # Gallery: clean lower-risk crops of each identity, spread over time.
        crops = npz_memmap(run / "clean" / f"{view}.npz", "crops")
        for k in range(3):
            label = int(lut[k])
            idx = np.flatnonzero(use0 & (ident0 == k))
            if not len(idx):
                continue
            pick = np.sort(idx[np.linspace(0, len(idx) - 1, GALLERY_N * 4).astype(int)])
            pick = np.sort(rng.choice(pick, size=min(GALLERY_N, len(pick)), replace=False))
            gallery[label, v, :len(pick)] = np.asarray(crops[pick])
    logp[n_views == 0] = np.nan
    arrays = {"fish_ids": np.array(fish_ids), "labels": np.array(LABELS), "views": np.array(VIEWS),
              "slot_of_pid": slot_of_pid, "cand_label": cand_label, "logp": logp.astype(np.float16),
              "n_views": n_views, "crop_row": crop_row, "crop_part": crop_part, "gallery": gallery}
    record = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "tool": "scripts.review.appearance_evidence",
              "package": str(package), "run": str(run), "candidate": candidate, "match_mm": match_mm,
              "alignment_code_to_label": {f"id{c}": LABELS[mapping[c]] for c in range(3)}, "alignment": align_info,
              "package_tracks_matched_to_chain": round(float((slot_of_pid >= 0).mean()), 4),
              "package_tracks_named_by_candidate": round(float((cand_label >= 0).mean()), 4),
              "frames_with_appearance_evidence": round(float((n_views > 0).mean()), 4),
              "centroid_nearest_agreement": agreement,
              "temperature": {v: summary["calibration"][v]["tau"] for v in VIEWS},
              "crop_files": {f"{sub}/{v}.npz": str(run / sub / f"{v}.npz") for sub in ("clean", "clean_warning")
                             for v in VIEWS},
              "inputs": {"review_data": sha256(package / "review_data.npz"), "chain": sha256(chain_path),
                         f"identity_tracks_{candidate}": sha256(tracks_path), **hashes}}
    return arrays, record


def evidence_dir(package: Path, run: Path) -> Path:
    return package / "appearance" / run.name


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("package", type=Path, help="<review_root>/<exp>/<package>")
    ap.add_argument("--run", type=Path, required=True, help="appearance run folder (holds bundle/, clean/, evaluation/)")
    ap.add_argument("--candidate", default="S", choices=["S", "G", "N_carry"])
    ap.add_argument("--match-mm", type=float, default=1.0)
    args = ap.parse_args(argv)
    out = evidence_dir(args.package, args.run)
    if (out / "evidence.npz").exists():
        raise SystemExit(f"{out / 'evidence.npz'} exists; remove it first to rebuild")
    arrays, record = build(args.package, args.run, args.candidate, args.match_mm)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "evidence.npz", **arrays)
    record["output_sha256"] = sha256(out / "evidence.npz")
    (out / "evidence.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(json.dumps({k: record[k] for k in ("alignment_code_to_label", "package_tracks_matched_to_chain",
                                             "package_tracks_named_by_candidate", "frames_with_appearance_evidence",
                                             "centroid_nearest_agreement")}, indent=1))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
