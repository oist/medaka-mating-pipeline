from __future__ import annotations

"""
Multi-view annotation GUI (PyQt5) for the medaka mating pipeline.

Designed around the actual workflow rather than a generic image-annotation
tool: 3 camera views are tiled side by side, each with its **own** zoom +
pan, the user adds fish as **instances** (mouth → tail = one fish),
and the GUI **auto-suggests fish IDs** via cross-view calibration rather
than asking the user to remember which color is which fish.

Key concepts
------------

- **Per-view focus and zoom** (``_pane_state``): each pane keeps its own
  2D focus (image pixels) and zoom. The wheel zooms the pane under the
  cursor about the cursor, a drag on the background pans that pane, and a
  plain click does not move any view. ``=``/``-`` zoom every pane, ``0``
  fits each image, ``Ctrl+0`` fits each pane to its own fish. (Until
  2026-12-09 all three panes followed one calibration-projected
  ``focus_xyz``; see the change note below.)
- **Instance**: an N-keypoint object per view. ``Add instance`` mode is a
  state machine — the next click places the mouth, the click after that
  places the tail and commits. Repeat in each view to fully annotate one
  fish.
- **Auto ID**: when an instance is committed in a view, the GUI projects
  its centroid into the other views via the calibration's pairwise models
  and ranks any existing instances there by reprojection error. The top
  candidate's fish ID is suggested in a popup.

Frame navigation, save, and skeleton handling read the node list from the
seed package's own skeleton.

Skeleton generalisation (2026-08-04)
------------------------------------

This file used to hardcode a 2-node skeleton, ``mouth → tail``:
``NODE_NAMES`` was a 2-tuple, ``FishKeypoints`` carried four explicit dicts,
and every draw / drag / delete / save path named the two nodes literally. It
now works for **any** node list, which it reads from the seed at load time
(:func:`set_node_names`), so a 2-node seed behaves exactly as before and the
3-node ``mouth → pectoral → tail`` seed is editable.

Two nodes keep a privileged role because the geometry depends on them, not
because of the skeleton's length:

- ``MOUTH`` and ``TAIL`` are the **body axis**. The orientation arrow is
  drawn tail → mouth, the cross-view centroid used for ID matching is their
  midpoint, and ``Add instance`` collects those two clicks.
- Every other node is an **interior** node. On commit it is auto-seeded by
  linear interpolation along the axis at :data:`INTERIOR_SEED_T`, the same
  rule and the same fraction the seed package was built with, so a
  hand-added instance and a seeded one start from the same prior.

Interior nodes can be missing (the seed leaves one unplaced wherever the
mouth or the tail had no coordinates to interpolate from). Ctrl + right-click
any keypoint of that fish offers **Place <node> here** to add it back — the
2-click add flow cannot, since it only ever creates whole instances.

Contact-labelling fixes (2026-12-09)
------------------------------------

Found while labelling contact1 on the 2026-12-08 release:

- **Quick save could key every frame to the wrong experiment.** sleap-io
  0.7 writes each labelled frame's video number from the embedded dataset
  name it was read from (``"video15/video"`` -> 15) but writes the video list
  in ``labels.videos`` order, which here follows first use. Once every
  moment of one experiment had been visited the two numberings disagreed
  and the whole quick save landed on other experiments' videos (after 15
  edited moments, 450 of 450 frames). A non-embedded save now references
  each frame's source video (:func:`_reference_source_videos`); the full
  save is unchanged.
- **Views zoom and pan independently.** With one shared ``focus_xyz``,
  wheeling or dragging one view moved the other two (the same fish slid by
  a median 4 px and up to 149 px per wheel step), and near the surface or a
  corner the projection could not be solved at all. The frame label also
  has a fixed width now, so its changing text no longer resizes the panes.
- **A drag on or near a point moves that point.** The press used to be
  routed by the single topmost item under the cursor; the text labels lie
  above the points, so a press on a point could pan the view instead, or
  move the point and the view together (28 of 81 drags from a point's exact
  centre). :meth:`ViewPane._handle_press` now picks the nearest visible
  point within its radius on screen (at least :data:`GRAB_PX`), except while
  a new fish is being placed.
- **Display-only hiding.** Hold Space to hide every marker; ``1``-``9``
  hide / show the markers of ``ID_1``-``ID_9`` (a hidden fish cannot be
  clicked, so the fish under it can). The next moment shows every fish
  again. The annotation is never changed.

CLI
---
    python -m scripts.sleap.pyqt_multiview_annotator \\
        --in  C:/.../annotation_seed_round3.pkg.slp \\
        --out C:/.../annotation_seed_round3_v3.pkg.slp \\
        --paths-config configs/paths.local.toml
"""

import argparse
import copy
import shutil
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# (sys.path bootstrap not needed in the bundled layout)

from annotator_helpers import choose_path, load_local_paths
from annotator_helpers import Calibration


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VIEWS: Tuple[str, ...] = ("top_cam", "side1_cam", "side2_cam")
VIEW_INDEX = {v: i for i, v in enumerate(VIEWS)}

VIEW_TO_VIDEO = {
    "top_cam": "cam0_top.mp4",
    "side1_cam": "cam1_side.mp4",
    "side2_cam": "cam2_side.mp4",
}

# The two nodes that define the body axis. Everything else is interpolated
# between them on commit and dragged into place by the annotator.
MOUTH = "mouth"
TAIL = "tail"

# Default node list. Replaced at load time by the seed's own skeleton via
# ``set_node_names``, so this is only the fallback for a seed that carries no
# usable skeleton. Read it at call time, never captured at import time.
NODE_NAMES: Tuple[str, ...] = (MOUTH, "pectoral", TAIL)

# Where an interior node is seeded along mouth -> tail when the user commits a
# freshly added instance. Matches ``tools/s01_pectoral_seed.py --t``; change
# both together or a hand-added fish will start from a different prior than
# the seeded ones.
INTERIOR_SEED_T: float = 0.30

# Whether the text beside each keypoint is drawn. Toggled with ``L`` so a
# position can be judged against the pixels without text sitting on top of it.
# Interior nodes are seeded on the mouth -> tail line and land mid-body, which
# is exactly where their own label obscures the most.
#
# Only the *text* is suppressed, never a marker. Marker geometry already carries
# everything the text says except the ID number: mouth is filled when visible
# and unfilled when hidden, tail is the reverse, and interior nodes are smaller
# and half-filled. Visibility state therefore stays readable with labels off.
#
# Read at call time, never captured at import time — same rule as NODE_NAMES.
SHOW_POINT_LABELS: bool = True


def set_point_labels_visible(flag: bool) -> bool:
    """Show or hide the text drawn beside each keypoint. Returns the new state."""
    global SHOW_POINT_LABELS
    SHOW_POINT_LABELS = bool(flag)
    return SHOW_POINT_LABELS


def interior_nodes() -> Tuple[str, ...]:
    """Nodes that are neither mouth nor tail, in skeleton order."""
    return tuple(n for n in NODE_NAMES if n not in (MOUTH, TAIL))


def set_node_names(names) -> None:
    """Adopt the node list of the seed package.

    Called once, after the seed is loaded. ``mouth`` and ``tail`` must both be
    present — the calibration matching, the orientation arrow and the add-
    instance flow are all defined in terms of the body axis, and there is no
    sensible behaviour to fall back on without it.
    """
    global NODE_NAMES
    names = tuple(str(n) for n in names)
    if not names:
        return
    missing = [n for n in (MOUTH, TAIL) if n not in names]
    if missing:
        raise SystemExit(
            f"Seed skeleton {list(names)} is missing {missing}. This GUI defines the "
            f"body axis, the orientation arrow and cross-view ID matching in terms of "
            f"'{MOUTH}' and '{TAIL}'; it cannot annotate a skeleton without them."
        )
    NODE_NAMES = names


def seed_interior(
    mouth: Optional[Tuple[float, float]],
    tail: Optional[Tuple[float, float]],
    t: float = INTERIOR_SEED_T,
) -> Optional[Tuple[float, float]]:
    """Linear interpolation from mouth toward tail, or ``None`` if either end
    is absent. Same rule the seed package was built with."""
    if mouth is None or tail is None:
        return None
    return (
        float(mouth[0] + t * (tail[0] - mouth[0])),
        float(mouth[1] + t * (tail[1] - mouth[1])),
    )

# Per-fish RGB (matches Rerun viewer scheme). We don't pre-allocate IDs for
# more than three fish — extra instances simply get a grey palette.
FISH_COLORS: Dict[int, Tuple[int, int, int]] = {
    0: (31, 119, 180),    # ID_1 blue
    1: (255, 127, 14),    # ID_2 orange
    2: (44, 160, 44),     # ID_3 green
}
FALLBACK_COLOR = (170, 170, 170)

# Ctrl+Z steps kept per moment.
UNDO_DEPTH = 50

# Visual radius of the mouth/tail circles in image pixels. Keep Large at the
# historical 8 px so existing users see no change until they choose a smaller
# option from the toolbar.
KEYPOINT_SIZE_RADII_PX: Dict[str, float] = {
    "Small": 4.0,
    "Medium": 6.0,
    "Large": 8.0,
}
DEFAULT_KEYPOINT_SIZE = "Large"

# A left press this close to a point (screen px), or inside its circle when
# the circle is drawn larger than that, drags the nearest point.
GRAB_PX = 12.0
# Zoom limits, display pixels per image pixel.
ZOOM_MIN, ZOOM_MAX = 0.05, 8.0


def keypoint_radius(size_name: str) -> float:
    """Return the configured keypoint-circle radius in image pixels."""
    try:
        return KEYPOINT_SIZE_RADII_PX[size_name]
    except KeyError as exc:
        choices = ", ".join(KEYPOINT_SIZE_RADII_PX)
        raise ValueError(
            f"Unknown keypoint size {size_name!r}; choose one of: {choices}"
        ) from exc


def instance_fit_zoom(
    points_by_view: Dict[str, List[Tuple[float, float]]],
    focus_by_view: Dict[str, Tuple[float, float]],
    viewport_sizes: Dict[str, Tuple[int, int]],
    *,
    display_margin_px: float = 32.0,
    minimum_scene_span_px: float = 160.0,
) -> Optional[float]:
    """Return one zoom that fits every labeled point in its camera pane.

    The panes share a zoom, so the tightest horizontal or vertical constraint
    across all populated views wins. ``minimum_scene_span_px`` leaves useful
    image context when a frame contains only one point or a very small fish.
    """
    candidates: List[float] = []
    for view in VIEWS:
        raw_points = points_by_view.get(view, [])
        if not raw_points or view not in focus_by_view:
            continue
        points = np.asarray(raw_points, dtype=float).reshape(-1, 2)
        points = points[np.all(np.isfinite(points), axis=1)]
        focus = np.asarray(focus_by_view[view], dtype=float)
        if not len(points) or focus.shape != (2,) or not np.all(np.isfinite(focus)):
            continue

        viewport_w, viewport_h = viewport_sizes.get(view, (0, 0))
        usable_w = max(1.0, float(viewport_w) - 2.0 * display_margin_px)
        usable_h = max(1.0, float(viewport_h) - 2.0 * display_margin_px)
        max_dx = float(np.max(np.abs(points[:, 0] - focus[0])))
        max_dy = float(np.max(np.abs(points[:, 1] - focus[1])))
        scene_w = max(minimum_scene_span_px, 2.0 * max_dx)
        scene_h = max(minimum_scene_span_px, 2.0 * max_dy)
        candidates.extend((usable_w / scene_w, usable_h / scene_h))

    if not candidates:
        return None
    return float(np.clip(min(candidates), 0.05, 8.0))


def full_save_path(output_path: Path) -> Path:
    """Return the documented portable-save name for a quick-save path."""
    name = output_path.name
    if name.lower().endswith(".pkg.slp"):
        return output_path.with_name(name[: -len(".pkg.slp")] + "_full.pkg.slp")
    return output_path.with_name(output_path.stem + "_full" + output_path.suffix)


# ---------------------------------------------------------------------------
# Data model — kept small and reused by the napari prototype too.
# ---------------------------------------------------------------------------

@dataclass
class FishKeypoints:
    """One fish across all three views, for every node in the skeleton.

    For each (node, view) pair we keep a position (``None`` if not labeled
    in that view) and a visibility flag (``True`` if the keypoint is plainly
    visible at that position; ``False`` if the user marked it as occluded /
    hidden — the position is still useful for training but the model is
    told the keypoint isn't directly observable).

    ``pos`` and ``vis`` are keyed ``[node][view]``. The default factories read
    the *current* :data:`NODE_NAMES`, so instances created after
    :func:`set_node_names` carry the seed's skeleton.

    ``mouth`` / ``tail`` / ``mouth_visible`` / ``tail_visible`` remain as
    read-only views onto the same dicts. They return the underlying object,
    so the long-standing ``fk.mouth[view] = xy`` mutation still works; only
    whole-dict *rebinding* (``fk.mouth = {...}``) is gone, and the one place
    that did that — the ID swap — now swaps ``pos``/``vis`` instead, which is
    what it meant anyway and covers every node.
    """
    fish_id: Optional[int] = None
    pos: Dict[str, Dict[str, Optional[Tuple[float, float]]]] = field(
        default_factory=lambda: {n: {v: None for v in VIEWS} for n in NODE_NAMES}
    )
    vis: Dict[str, Dict[str, bool]] = field(
        default_factory=lambda: {n: {v: True for v in VIEWS} for n in NODE_NAMES}
    )

    def node(self, node: str) -> Dict[str, Optional[Tuple[float, float]]]:
        """Position dict for one node, created on demand.

        On demand matters: a seed saved with one skeleton can be resumed
        against another, and a KeyError deep in a paint handler is a far worse
        outcome than an empty node.
        """
        return self.pos.setdefault(node, {v: None for v in VIEWS})

    def node_visible(self, node: str) -> Dict[str, bool]:
        """Visibility dict for one node, created on demand."""
        return self.vis.setdefault(node, {v: True for v in VIEWS})

    @property
    def mouth(self) -> Dict[str, Optional[Tuple[float, float]]]:
        return self.node(MOUTH)

    @property
    def tail(self) -> Dict[str, Optional[Tuple[float, float]]]:
        return self.node(TAIL)

    @property
    def mouth_visible(self) -> Dict[str, bool]:
        return self.node_visible(MOUTH)

    @property
    def tail_visible(self) -> Dict[str, bool]:
        return self.node_visible(TAIL)

    def any_point_in_view(self, view: str) -> bool:
        """True if this fish has at least one placed keypoint in ``view``."""
        return any(self.node(n).get(view) is not None for n in NODE_NAMES)


@dataclass
class FrameGroup:
    experiment: str
    frame_idx: int
    images: Dict[str, np.ndarray] = field(default_factory=dict)
    fish: List[FishKeypoints] = field(default_factory=list)
    src_lfs: Dict[str, "sio.LabeledFrame"] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers shared with the napari prototype
# ---------------------------------------------------------------------------

def _video_source_path(video) -> str:
    """Walk the ``source_video`` chain on a sleap-io Video and return the
    deepest path that points at an actual on-disk video file (mp4 / avi /
    mov / mkv).

    sleap-io's ``save_slp`` with ``embed=…`` creates a chain at every
    save: ``new_pkg.source_video → previous_pkg → … → original.mp4``. We
    need the original path so :func:`classify_view` and
    :func:`experiment_from_video` can extract the (experiment, view)
    tags. Just reading ``video.filename`` or ``backend.source_filename``
    only gives the most recent step in the chain.
    """
    video_exts = (".mp4", ".avi", ".mov", ".mkv", ".webm")
    visited: set[int] = set()
    cur = video
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        backend = getattr(cur, "backend", None)
        if backend is not None:
            sf = getattr(backend, "source_filename", None)
            if sf and str(sf).lower().endswith(video_exts):
                return str(sf)
        fname = getattr(cur, "filename", None)
        if fname and str(fname).lower().endswith(video_exts):
            return str(fname)
        cur = getattr(cur, "source_video", None)
    # Fallback: return whatever the top-level filename / backend says, even
    # if it's another .slp — caller will likely fail to classify, which is
    # the right signal (this video doesn't trace back to a known mp4).
    fallback_backend = getattr(video, "backend", None)
    fb = getattr(fallback_backend, "source_filename", None) if fallback_backend else None
    if fb:
        return str(fb)
    return str(getattr(video, "filename", "")) or ""


def classify_view(fname: str) -> Optional[str]:
    s = str(fname).lower().replace("\\", "/")
    for tag in VIEWS:
        if f"/{tag}/" in s:
            return tag
    if "side1" in s:
        return "side1_cam"
    if "side2" in s:
        return "side2_cam"
    if "top_cam" in s or "cam0_top" in s:
        return "top_cam"
    return None


def experiment_from_video(fname: str) -> Optional[str]:
    parts = Path(str(fname).replace("\\", "/")).parts
    for i, p in enumerate(parts):
        if p in VIEWS and i > 0:
            return parts[i - 1]
    return None


def instance_nodes(inst) -> Dict[str, Tuple[Optional[Tuple[float, float]], bool]]:
    """Return ``{node_name: (xy_or_None, visible)}`` for one sleap-io Instance.

    Looked up **by node name**, never by position. The 2-node skeleton put the
    tail at index 1; the 3-node one puts ``pectoral`` there, so the positional
    reads this replaced would have silently returned the pectoral wherever the
    old code asked for the tail — the worst kind of failure, since every
    coordinate would still be a plausible point on the fish.

    Reads the structured ``inst.points`` array so the per-node ``visible`` flag
    is preserved (sleap-io keeps it on every Instance). A point with no finite
    coordinates reports ``(None, True)``: absent, and not "hidden at nowhere".
    """
    out: Dict[str, Tuple[Optional[Tuple[float, float]], bool]] = {
        name: (None, True) for name in NODE_NAMES
    }
    pts = getattr(inst, "points", None)
    if pts is None:
        return out
    try:
        names = [str(p["name"]) for p in pts]
    except (KeyError, IndexError, ValueError, TypeError):
        # Older/odd point arrays without a name field: fall back to the
        # skeleton's own node order, which is still name-based.
        skeleton = getattr(inst, "skeleton", None)
        names = [n.name for n in getattr(skeleton, "nodes", [])][: len(pts)]
    for index, name in enumerate(names):
        xy = pts[index]["xy"]
        if np.isfinite(xy).all():
            out[name] = ((float(xy[0]), float(xy[1])), bool(pts[index]["visible"]))
        else:
            out[name] = (None, True)
    return out


def instance_xy_pair(inst):
    """Return ``(mouth_xy, tail_xy)``. Kept for callers outside this file."""
    nodes = instance_nodes(inst)
    return nodes.get(MOUTH, (None, True))[0], nodes.get(TAIL, (None, True))[0]


def instance_xy_vis_pair(inst):
    """Return ``(mouth_xy, mouth_visible, tail_xy, tail_visible)``."""
    nodes = instance_nodes(inst)
    mouth, mouth_vis = nodes.get(MOUTH, (None, True))
    tail, tail_vis = nodes.get(TAIL, (None, True))
    return mouth, mouth_vis, tail, tail_vis


def _instance_centroid(mouth, tail) -> Optional[Tuple[float, float]]:
    pts = []
    if mouth is not None:
        pts.append(mouth)
    if tail is not None:
        pts.append(tail)
    if not pts:
        return None
    arr = np.array(pts, dtype=float)
    return (float(arr[:, 0].mean()), float(arr[:, 1].mean()))


# ---------------------------------------------------------------------------
# Calibration helpers
# ---------------------------------------------------------------------------

def predict_missing_view(
    cal: Calibration,
    pts_by_view: Dict[str, Optional[Tuple[float, float]]],
) -> Dict[str, Optional[Tuple[float, float]]]:
    """Project a missing view from the two observed views.

    This uses the public calibration API so it works for both the historical
    polynomial model (which completes the missing view with its helper model)
    and the fixed-interface refractive model (which intersects the two water
    rays directly). The returned point is editable annotation assistance, not
    a user-verified label.
    """
    out = dict(pts_by_view)
    have = [v for v in VIEWS if pts_by_view[v] is not None]
    if len(have) != 2:
        return out
    missing = [v for v in VIEWS if v not in have][0]
    triplet = np.full((3, 2), np.nan, dtype=float)
    for view in have:
        triplet[VIEW_INDEX[view]] = np.asarray(pts_by_view[view], dtype=float)
    try:
        xyz = np.asarray(cal.triangulate(triplet), dtype=float)
        if xyz.shape != (3,) or not np.all(np.isfinite(xyz)):
            return out
        projected = np.asarray(cal.project_world(xyz), dtype=float)
        arr = projected[VIEW_INDEX[missing]]
        if arr.shape != (2,) or not np.all(np.isfinite(arr)):
            # A fish at the water surface often triangulates a few mm above
            # it, and the refractive model cannot project a point that lies
            # on the camera side of that camera's port (z > 186 mm for the
            # top camera). Move it just inside the water and try once more.
            inside = move_into_water(cal, xyz, VIEW_INDEX[missing])
            if inside is None:
                return out
            arr = np.asarray(cal.project_world(inside), dtype=float)[VIEW_INDEX[missing]]
            if arr.shape != (2,) or not np.all(np.isfinite(arr)):
                return out
    except (RuntimeError, ValueError, np.linalg.LinAlgError):
        return out
    out[missing] = (float(arr[0]), float(arr[1]))
    return out


def move_into_water(
    cal: Calibration, xyz: np.ndarray, camera_index: int, margin_mm: float = 0.5
) -> Optional[np.ndarray]:
    """Return ``xyz`` moved to ``margin_mm`` inside the water as seen by one
    camera, or ``None`` when it is already inside or the calibration has no
    flat-port geometry (the polynomial backend).

    Only the component along that camera's interface normal changes, so for
    the top camera this lowers a point above the surface to just below it and
    leaves x and y alone.
    """
    cameras = getattr(getattr(cal, "_backend", None), "cameras", None)
    if not cameras or camera_index >= len(cameras):
        return None
    camera = cameras[camera_index]
    if getattr(camera, "layer_count", 0) == 0:
        return None
    normal = np.asarray(camera.interface_normal, dtype=float)
    normal = normal / np.linalg.norm(normal)
    center = np.asarray(camera.camera_center, dtype=float)
    point = np.asarray(camera.interface_point, dtype=float)
    glass = float(camera.glass_thickness_mm) if camera.layer_count == 2 else 0.0
    depth = float((np.asarray(xyz, dtype=float) - center) @ normal) - float(
        (point - center) @ normal
    ) - glass
    if not np.isfinite(depth) or depth >= 0.0:
        return None
    return np.asarray(xyz, dtype=float) + normal * (margin_mm - depth)


def triangulate_xyz(cal: Calibration, pts: Dict[str, Tuple[float, float]]) -> np.ndarray:
    """Triangulate populated views and return 3D coordinates in millimetres."""
    triplet = np.array([list(pts[v]) for v in VIEWS], dtype=float)
    return np.asarray(cal.triangulate(triplet), dtype=float)


def reproject_xyz(cal: Calibration, xyz: np.ndarray) -> Dict[str, Tuple[float, float]]:
    """Project a 3D point into each view through the selected backend."""
    out = np.asarray(cal.project_world(np.asarray(xyz, dtype=float)), dtype=float)
    if out.shape != (3, 2) or not np.all(np.isfinite(out)):
        raise RuntimeError("Calibration returned invalid three-view projections.")
    return {v: (float(out[VIEW_INDEX[v], 0]), float(out[VIEW_INDEX[v], 1])) for v in VIEWS}


def back_project_view_click(
    cal: Calibration,
    view: str,
    click_xy: Tuple[float, float],
    focus_xyz: np.ndarray,
) -> np.ndarray:
    """Take a 2D click in *view* and update ``focus_xyz`` so its projection
    in that view lands on ``click_xy``. The other coordinate(s) of
    ``focus_xyz`` are kept fixed.

    Approximation: solve a small 2D root-finding problem by Newton-stepping
    along the in-plane axes for that view (cam0=XY, cam1=XZ, cam2=YZ) until
    the projected point matches the click within a few pixels.
    """
    in_plane_axes = {
        "top_cam": (0, 1),
        "side1_cam": (0, 2),
        "side2_cam": (1, 2),
    }[view]

    target = np.asarray(click_xy, dtype=float)
    # Every early return hands back the *original* focus. A caller that gets a
    # non-finite focus will drive centerOn() with NaN and throw the pane to a
    # meaningless place; returning the previous focus merely means this one
    # gesture did nothing, which the user reads as "it didn't move".
    original = np.asarray(focus_xyz, dtype=float).copy()
    if not np.isfinite(target).all() or not np.isfinite(original).all():
        return original
    xyz = original.copy()

    for _ in range(8):
        proj = cal.compute_imCoords_from_XYZ(xyz.reshape(1, 3))[0]
        cur = proj[VIEW_INDEX[view]]
        if not np.isfinite(cur).all():
            return original
        err = target - cur
        if np.linalg.norm(err) < 0.5:
            break
        # Numerical Jacobian d(view 2D) / d(in-plane 3D axes), step 1mm.
        eps = 1.0
        J = np.zeros((2, 2))
        for col, ax in enumerate(in_plane_axes):
            xyz_p = xyz.copy()
            xyz_p[ax] += eps
            proj_p = cal.compute_imCoords_from_XYZ(xyz_p.reshape(1, 3))[0]
            J[:, col] = (proj_p[VIEW_INDEX[view]] - cur) / eps
        # A non-finite Jacobian slips past a determinant test: abs(nan) < 1e-6
        # is False, so the old code went on to solve() and propagated nan into
        # xyz, where np.clip preserves it. That is how a cursor over the grey
        # margin outside the image could poison focus_xyz.
        if not np.isfinite(J).all() or abs(np.linalg.det(J)) < 1e-6:
            break
        delta = np.linalg.solve(J, err)
        if not np.isfinite(delta).all():
            break
        for col, ax in enumerate(in_plane_axes):
            xyz[ax] += float(delta[col])
        # Clamp to a reasonable tank-extension cube to keep the polynomial
        # in its trained domain.
        # Loose clamp: well outside the calibrated tank cube so the user
        # can pan/zoom near the edges without the focus_xyz hitting a wall
        # and "snapping back" relative to the user's view.
        xyz = np.clip(xyz, -200.0, 400.0)
        if not np.isfinite(xyz).all():
            return original
    return xyz if np.isfinite(xyz).all() else original


# ---------------------------------------------------------------------------
# Cross-view matching (F)
# ---------------------------------------------------------------------------
#
# History: until 2026-12-08, F took the most recently edited view as an anchor,
# kept only the fish present there, and paired each other view to it on its own
# by the reprojection error of the mouth-tail midpoint. Two failures followed,
# both reported from contact1 batch 1 (moments 6 and 7):
#
# - Instances were deleted. A pair whose midpoint could not be projected into
#   the third view was scored "no match" and the Hungarian solver still
#   assigned it, after which the instance was skipped and lost. Fish at the
#   water surface triangulate a few mm above it, where the top camera cannot
#   project, so every surface fish was at risk. Fish absent from the anchor
#   view were dropped as well.
# - Close fish were paired differently depending on which view was edited
#   last, because each view was matched to the anchor without the third.
#
# Now all three views are matched jointly. A candidate fish (one instance or
# none from each view) is scored with the calibration's own hypothesis score —
# the mean squared distance from the triangulated point to each observed water
# ray, in mm^2 — summed over every node, so no projection is needed and the
# pectoral and the body direction help separate close fish. Every instance ends
# up in exactly one fish: F cannot delete anything.

MATCH_NODE_SCORE_CAP_MM2 = 2500.0   # 50 mm from a ray: plainly not this fish
# A fish lacking one view costs this much. High enough that a correct but
# loose three-view fish (surface fish score up to ~30 mm^2 a node) is never
# split into a two-view fish plus a stray single instance; low enough that
# wrong pairings (hundreds to thousands of mm^2 a node) lose to a gap.
MATCH_MISSING_VIEW_MM2 = 100.0
MATCH_KEEP_MARGIN_MM2 = 10.0        # keep the current pairing within this of the best
MATCH_AMBIGUOUS_MM2 = 30.0          # warn when another pairing is this close
MATCH_MAX_PER_VIEW = 6              # the seeds hold at most 4 per view-frame


@dataclass
class MatchResult:
    """Outcome of :func:`match_fish_across_views`.

    ``rows`` lists one ``{view: slot index or None}`` per fish, the slot
    indices pointing into the ``fish`` list that was matched. Costs are in
    mm^2 summed over fish and nodes; ``runner_up_cost`` is ``None`` when no
    other pairing exists.
    """

    rows: List[Dict[str, Optional[int]]]
    best_cost: float
    current_cost: float
    runner_up_cost: Optional[float]


def _row_observations(fish: List[FishKeypoints], row: Dict[str, Optional[int]]):
    """One ``(3, 2)`` observation per node seen in at least two of the row's views."""
    out = []
    for node in NODE_NAMES:
        obs = np.full((3, 2), np.nan, dtype=float)
        for view, slot in row.items():
            if slot is None:
                continue
            xy = fish[slot].node(node).get(view)
            if xy is not None:
                obs[VIEW_INDEX[view]] = xy
        if int(np.sum(np.all(np.isfinite(obs), axis=1))) >= 2:
            out.append(obs)
    return out


def _row_costs(cal: Calibration, fish: List[FishKeypoints], rows) -> np.ndarray:
    """Cost of each candidate fish in ``rows``, scored in one calibration call."""
    batches, owners = [], []
    for index, row in enumerate(rows):
        for obs in _row_observations(fish, row):
            batches.append(obs)
            owners.append(index)
    costs = np.zeros(len(rows), dtype=float)
    if batches:
        scores = np.asarray(cal.score_hypotheses(np.stack(batches)), dtype=float)
        scores = np.where(np.isfinite(scores), scores, MATCH_NODE_SCORE_CAP_MM2)
        scores = np.minimum(scores, MATCH_NODE_SCORE_CAP_MM2)
        np.add.at(costs, np.asarray(owners), scores)
    for index, row in enumerate(rows):
        n_views = sum(1 for slot in row.values() if slot is not None)
        if n_views:
            costs[index] += MATCH_MISSING_VIEW_MM2 * (len(VIEWS) - n_views)
    return costs


def match_fish_across_views(cal: Calibration, fish: List[FishKeypoints]) -> Optional[MatchResult]:
    """Pair every instance across the three views at once.

    Each view's instances are padded with empty places to the size of the
    largest view, and every combination of orderings is scored; the pairing
    with the lowest total wins. Returns ``None`` when no view has an instance.
    Raises ``ValueError`` when a view holds more than
    :data:`MATCH_MAX_PER_VIEW` instances (duplicates to delete first).
    """
    from itertools import permutations

    if getattr(cal, "score_unit", None) != "mm^2":
        raise ValueError(
            "F needs the refractive calibration (scores in mm^2); this session "
            f"uses {getattr(cal, 'backend_name', 'an unknown')} calibration."
        )
    slots = {v: [i for i, fk in enumerate(fish) if fk.any_point_in_view(v)] for v in VIEWS}
    size = max(len(s) for s in slots.values())
    if size == 0:
        return None
    if size > MATCH_MAX_PER_VIEW:
        busiest = max(VIEWS, key=lambda v: len(slots[v]))
        raise ValueError(
            f"{busiest} has {size} instances; delete duplicates so no view has "
            f"more than {MATCH_MAX_PER_VIEW}, then press F again."
        )
    # One spare place per view allows one more fish than the busiest view
    # shows: when each view misses a different fish (2 + 2 + 2 instances of
    # three animals), the right answer has three fish, not two. Kept to small
    # views, where (n!)^2 orderings stay cheap.
    if size <= 4:
        size += 1
    padded = {v: slots[v] + [None] * (size - len(slots[v])) for v in VIEWS}
    top, side1, side2 = VIEWS

    # Cost of every possible fish (a, b, c), one index into each padded view.
    triples = [(a, b, c) for a in range(size) for b in range(size) for c in range(size)]
    tensor = _row_costs(
        cal, fish,
        [{top: padded[top][a], side1: padded[side1][b], side2: padded[side2][c]}
         for a, b, c in triples],
    ).reshape(size, size, size)

    # Every ordering of side1 against every ordering of side2, top held fixed.
    perms = np.asarray(list(permutations(range(size))), dtype=int)
    rows_idx = np.arange(size)
    totals = tensor[rows_idx[None, None, :], perms[:, None, :], perms[None, :, :]].sum(axis=2)

    def partition(i, j):
        rows = []
        for k in range(size):
            row = {top: padded[top][k], side1: padded[side1][perms[i, k]],
                   side2: padded[side2][perms[j, k]]}
            if any(slot is not None for slot in row.values()):
                rows.append(row)
        return rows

    def key(rows):
        return frozenset(tuple(row[v] for v in VIEWS) for row in rows)

    order = np.argsort(totals, axis=None, kind="stable")
    best_i, best_j = np.unravel_index(order[0], totals.shape)
    best_rows = partition(best_i, best_j)
    best_key = key(best_rows)
    runner_up = None
    for flat in order[1:]:
        i, j = np.unravel_index(flat, totals.shape)
        if key(partition(i, j)) != best_key:
            runner_up = float(totals[i, j])
            break

    current_rows = [
        {v: (s if fk.any_point_in_view(v) else None) for v in VIEWS}
        for s, fk in enumerate(fish)
        if any(fk.any_point_in_view(v) for v in VIEWS)
    ]
    current_cost = float(_row_costs(cal, fish, current_rows).sum())
    return MatchResult(
        rows=best_rows,
        best_cost=float(totals[best_i, best_j]),
        current_cost=current_cost,
        runner_up_cost=runner_up,
    )


def rebuild_fish_from_rows(
    fish: List[FishKeypoints], rows: List[Dict[str, Optional[int]]]
) -> List[FishKeypoints]:
    """New fish list from matched rows, numbered to keep the user's IDs.

    Each row takes the existing ID it shares the most views with, so a fish
    whose instances were already together keeps its ID and colour, and only
    the instances that move between fish change colour.
    """
    from scipy.optimize import linear_sum_assignment

    overlap = np.zeros((len(rows), len(fish)), dtype=float)
    for r, row in enumerate(rows):
        for slot in row.values():
            if slot is not None:
                overlap[r, slot] += 1.0
    # Ties go to the lower ID, so an unchanged layout comes back unchanged.
    overlap -= 1e-3 * np.arange(len(fish))[None, :] / max(1, len(fish))
    row_ids, slot_ids = linear_sum_assignment(-overlap)
    target = dict(zip(row_ids.tolist(), slot_ids.tolist(), strict=True))
    ordered = sorted(range(len(rows)), key=lambda r: target.get(r, len(fish) + r))

    out: List[FishKeypoints] = []
    for new_id, r in enumerate(ordered):
        fk = FishKeypoints(fish_id=new_id)
        for view, slot in rows[r].items():
            if slot is None:
                continue
            for node in NODE_NAMES:
                fk.node(node)[view] = fish[slot].node(node).get(view)
                fk.node_visible(node)[view] = fish[slot].node_visible(node).get(view, True)
        out.append(fk)
    return out


def fill_from_other_views(cal: Calibration, fish: List[FishKeypoints]) -> int:
    """Propose every node a fish lacks in one view from its other two views.

    Proposed points are saved as visible, as before: they are a geometric
    guess to drag onto the animal, or to mark hidden when it cannot be seen.
    Returns the number of points placed.
    """
    n_filled = 0
    for fk in fish:
        for node in NODE_NAMES:
            predicted = predict_missing_view(cal, fk.node(node))
            for v in VIEWS:
                if fk.node(node)[v] is None and predicted[v] is not None:
                    fk.node(node)[v] = predicted[v]
                    fk.node_visible(node)[v] = True
                    n_filled += 1
        # An interior node the calibration could not reach still has a body
        # axis to fall back on wherever both ends are now present.
        for node in interior_nodes():
            for v in VIEWS:
                if fk.node(node)[v] is not None:
                    continue
                xy = seed_interior(fk.node(MOUTH)[v], fk.node(TAIL)[v])
                if xy is not None:
                    fk.node(node)[v] = xy
                    fk.node_visible(node)[v] = True
                    n_filled += 1
    return n_filled


def instances_per_view(fish: List[FishKeypoints]) -> Dict[str, int]:
    return {v: sum(1 for fk in fish if fk.any_point_in_view(v)) for v in VIEWS}


# ---------------------------------------------------------------------------
# Source data: groups
# ---------------------------------------------------------------------------

def build_groups(labels):
    groups: Dict[Tuple[str, int], Dict[str, "sio.LabeledFrame"]] = defaultdict(dict)
    for lf in labels.labeled_frames:
        fname = _video_source_path(lf.video)
        view = classify_view(fname)
        exp = experiment_from_video(fname)
        if view is None or exp is None:
            continue
        groups[(exp, int(lf.frame_idx))][view] = lf
    return dict(groups)


def filter_groups(groups, *, min_views: int = 1):
    keys = [k for k, gv in groups.items() if len(gv) >= min_views]
    keys.sort()
    return keys


def _merge_resume_labels(seed_labels, resume_labels):
    """Overlay annotations from ``resume_labels`` (a previous quick-save)
    onto ``seed_labels``.

    For every LF in resume keyed by ``(experiment, frame_idx, view)``, the
    matching seed LF's ``instances`` are replaced with the resume LF's.
    The seed's video object is retained so the GUI keeps reading frame
    data from the seed's embedded HDF5 (resume files are usually
    quick-saves that don't embed and would force network reads).

    Resume LFs that don't match any seed group are appended as-is — useful
    if the user added entirely new instances at indices the seed didn't
    cover.
    """
    import sleap_io as sio

    resume_index = {}
    for lf in resume_labels.labeled_frames:
        sp = _video_source_path(lf.video)
        view = classify_view(sp)
        exp = experiment_from_video(sp)
        if view is None or exp is None:
            continue
        resume_index[(exp, int(lf.frame_idx), view)] = lf

    new_lfs = []
    overlaid = 0
    seen = set()
    for lf in seed_labels.labeled_frames:
        sp = _video_source_path(lf.video)
        view = classify_view(sp)
        exp = experiment_from_video(sp)
        key = (
            (exp, int(lf.frame_idx), view) if view and exp else None
        )
        if key is not None and key in resume_index:
            r_lf = resume_index[key]
            new_lfs.append(sio.LabeledFrame(
                video=lf.video,           # keep seed's video for fast frame reads
                frame_idx=lf.frame_idx,
                instances=list(r_lf.instances),
            ))
            overlaid += 1
            seen.add(key)
        else:
            new_lfs.append(lf)

    # Carry over resume LFs that have no seed counterpart.
    appended = 0
    for key, r_lf in resume_index.items():
        if key in seen:
            continue
        new_lfs.append(r_lf)
        appended += 1

    print(f"  overlaid={overlaid} LF(s); appended={appended} new LF(s).")

    return sio.Labels(
        skeletons=seed_labels.skeletons,
        videos=list({id(lf.video): lf.video for lf in new_lfs}.values()),
        labeled_frames=new_lfs,
        suggestions=seed_labels.suggestions,
        provenance=seed_labels.provenance,
    )


def load_video_frame(video_path: Path, frame_idx: int) -> Optional[np.ndarray]:
    import cv2

    if not video_path.exists():
        return None
    cap = cv2.VideoCapture(str(video_path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            return None
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def load_image_for_view(
    lf,
    *,
    medaka_data_dir: Path,
    experiment: str,
    view: str,
    frame_idx: int,
) -> Optional[np.ndarray]:
    import cv2

    if lf is not None and lf.video is not None:
        try:
            frame = lf.video[int(lf.frame_idx)]
            if isinstance(frame, np.ndarray) and frame.size > 0:
                if frame.ndim == 3 and frame.shape[2] == 3:
                    return frame.copy()
                if frame.ndim == 2:
                    return cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
        except Exception:
            pass
    return load_video_frame(
        medaka_data_dir / experiment / view / VIEW_TO_VIDEO[view],
        int(frame_idx),
    )


def build_frame_group(key, src_lfs, *, medaka_data_dir, cal):
    exp, frame_idx = key
    grp = FrameGroup(experiment=exp, frame_idx=frame_idx, src_lfs=dict(src_lfs))
    for view in VIEWS:
        lf = src_lfs.get(view)
        img = load_image_for_view(
            lf,
            medaka_data_dir=medaka_data_dir,
            experiment=exp,
            view=view,
            frame_idx=frame_idx,
        )
        if img is None:
            img = np.full((1200, 1200, 3), 30, dtype=np.uint8)
        grp.images[view] = img

    # Up to NUM_FISH instances per view; align by detection-score order.
    n_fish = 0
    for view in VIEWS:
        lf = src_lfs.get(view)
        if lf is not None:
            n_fish = max(n_fish, len(lf.instances))
    n_fish = max(1, n_fish)
    grp.fish = [FishKeypoints(fish_id=i) for i in range(n_fish)]

    for view, lf in src_lfs.items():
        if lf is None:
            continue
        ranked = sorted(
            lf.instances,
            key=lambda inst: -(getattr(inst, "score", 0.0) or 0.0),
        )
        for i, inst in enumerate(ranked[:n_fish]):
            for node, (xy, visible) in instance_nodes(inst).items():
                grp.fish[i].node(node)[view] = xy
                grp.fish[i].node_visible(node)[view] = visible
    return grp


# ---------------------------------------------------------------------------
# Qt view pane
# ---------------------------------------------------------------------------

def _qt():
    from PyQt5 import QtCore, QtGui, QtWidgets
    return QtCore, QtGui, QtWidgets


class ViewPane:
    """One camera view: image + keypoint overlays + its own zoom/pan.

    Implemented over QGraphicsView so we can scale freely and overlay the
    keypoints as items.
    """

    def __init__(self, view_name: str, on_click, on_pan, on_wheel=None,
                 can_grab=None):
        QtCore, QtGui, QtWidgets = _qt()
        self.view_name = view_name
        self._on_click = on_click  # callable(view_name, x_image, y_image)
        self._on_pan = on_pan      # callable(view_name, dx_px, dy_px)
        self._on_wheel = on_wheel  # callable(view_name, x_image, y_image, delta_y)
        # callable() -> bool: may a press grab the nearest point right now?
        # (False while a new fish is being placed.)
        self._can_grab = can_grab
        self._press_pos = None     # for click-vs-drag detection
        self._press_in_drag = False
        # A point being dragged by _handle_press/_move/_release.
        self._grab_item = None
        self._grab_offset = None
        self._grab_moved = False

        self.scene = QtWidgets.QGraphicsScene()
        self.view = QtWidgets.QGraphicsView(self.scene)
        self.view.setRenderHint(QtGui.QPainter.Antialiasing, True)
        self.view.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, True)
        self.view.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.view.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.view.setTransformationAnchor(QtWidgets.QGraphicsView.AnchorViewCenter)
        self.view.setResizeAnchor(QtWidgets.QGraphicsView.AnchorViewCenter)
        self.view.setMouseTracking(True)

        # Capture mouse events on the view itself so our click handler runs
        # regardless of which scene item is under the cursor.
        self._event_filter = _make_event_filter(self)
        self.view.viewport().installEventFilter(self._event_filter)

        self.image_item: Optional[QtWidgets.QGraphicsPixmapItem] = None
        self.image_wh: Optional[Tuple[int, int]] = None
        self.keypoint_items: List[QtWidgets.QGraphicsItem] = []
        self.label_item: Optional[QtWidgets.QGraphicsTextItem] = None
        self._set_label(view_name)

        self.view.setMinimumSize(400, 400)

    # -------------------- Public API --------------------

    def set_image(self, img_rgb: np.ndarray) -> None:
        QtCore, QtGui, QtWidgets = _qt()
        h, w = img_rgb.shape[:2]
        if img_rgb.ndim == 2:
            img_rgb = np.stack([img_rgb] * 3, axis=2)
        # Ensure contiguous uint8 RGB array.
        if img_rgb.dtype != np.uint8:
            img_rgb = img_rgb.astype(np.uint8)
        if not img_rgb.flags["C_CONTIGUOUS"]:
            img_rgb = np.ascontiguousarray(img_rgb)
        bytes_per_line = 3 * w
        qimg = QtGui.QImage(
            img_rgb.tobytes(), w, h, bytes_per_line, QtGui.QImage.Format_RGB888
        )
        pix = QtGui.QPixmap.fromImage(qimg)

        if self.image_item is None:
            self.image_item = self.scene.addPixmap(pix)
            self.image_item.setZValue(0)
        else:
            self.image_item.setPixmap(pix)
        # Remembered so callers can tell "the cursor is on the fish tank" from
        # "the cursor is on the grey surround". set_focus widens the scene rect
        # well beyond the image, so sceneRect no longer answers that.
        self.image_wh = (int(w), int(h))
        self.scene.setSceneRect(0, 0, w, h)
        self._reposition_label()

    def set_focus(self, focus_xy: Tuple[float, float], pixels_per_image_px: float) -> None:
        """Scale the pane and put ``focus_xy`` (image coords) at its centre.

        The scene rect is widened first, and that is not incidental.
        ``centerOn`` can only scroll within the scene rect: the centre it can
        reach is limited to ``[left + halfViewport, right - halfViewport]``.
        ``set_image`` pins that rect to the 1200x1200 image, so as soon as the
        scaled image fits inside the pane - which is every ordinary working
        zoom, including the one ``fit_zoom`` picks - the range collapses to a
        point and **centerOn silently becomes a no-op**. The pane then shows
        the image centred no matter which focus it was handed.

        That was the zoom-to-cursor bug: the arithmetic in ``on_pane_wheel``
        was correct all along and the renderer discarded it. Measured before
        this fix: 55-64 px of drift below zoom ~1.0 and 0 px above it, the
        boundary being exactly where the scaled image stops fitting the
        viewport. Drag-to-pan was clamped the same way for the same reason.

        Giving the scene a full viewport of slack around the focus keeps the
        requested centre inside the scrollable range at any zoom. It is
        recomputed on every call because the slack needed scales with 1/zoom.
        """
        QtCore, QtGui, QtWidgets = _qt()
        zoom = float(pixels_per_image_px)
        self.view.resetTransform()
        self.view.scale(zoom, zoom)

        viewport = self.view.viewport()
        pad_x = viewport.width() / max(zoom, 1e-6)
        pad_y = viewport.height() / max(zoom, 1e-6)
        focus_x, focus_y = float(focus_xy[0]), float(focus_xy[1])
        rect = QtCore.QRectF(
            focus_x - pad_x, focus_y - pad_y, 2.0 * pad_x, 2.0 * pad_y
        )
        # Keep the image inside the scrollable area too. Uniting only ever
        # enlarges the rect, which only ever widens the reachable centre range.
        if self.image_item is not None:
            rect = rect.united(self.image_item.sceneBoundingRect())
        self.view.setSceneRect(rect)

        self.view.centerOn(QtCore.QPointF(focus_x, focus_y))
        self._reposition_label()

    def clear_keypoints(self) -> None:
        for item in self.keypoint_items:
            try:
                self.scene.removeItem(item)
            except Exception:
                pass
        self.keypoint_items.clear()

    def add_keypoint(
        self,
        x: float,
        y: float,
        *,
        color_rgb: Tuple[int, int, int],
        radius: float = 6.0,
        filled: bool = True,
        fill_alpha: int = 110,
        z: float = 1.0,
        label: Optional[str] = None,
    ) -> None:
        """Static (non-draggable) keypoint marker. Use ``add_draggable_keypoint``
        for editable mouth/tail markers."""
        QtCore, QtGui, QtWidgets = _qt()
        pen = QtGui.QPen(QtGui.QColor(*color_rgb))
        pen.setWidthF(2.0)
        pen.setCosmetic(True)
        if filled:
            brush = QtGui.QBrush(QtGui.QColor(*color_rgb, fill_alpha))
        else:
            brush = QtGui.QBrush(QtCore.Qt.NoBrush)
        ellipse = self.scene.addEllipse(
            x - radius, y - radius, 2 * radius, 2 * radius, pen, brush
        )
        ellipse.setZValue(z)
        self.keypoint_items.append(ellipse)
        if label and SHOW_POINT_LABELS:
            text = self.scene.addText(label)
            text.setDefaultTextColor(QtGui.QColor(*color_rgb))
            font = text.font()
            font.setBold(True)
            text.setFont(font)
            text.setPos(x + radius + 2, y - radius - 2)
            text.setZValue(z + 0.1)
            self.keypoint_items.append(text)

    def add_draggable_keypoint(
        self,
        x: float,
        y: float,
        *,
        color_rgb: Tuple[int, int, int],
        radius: float = 8.0,
        fill_alpha: int = 110,
        view_name: str,
        fish_idx: int,
        node: str,
        on_moved,
        on_release,
        on_delete,
        on_toggle_visible,
        on_request_swap,
        on_request_swap_view=None,
        on_place_node=None,
        missing_nodes=None,
        label: Optional[str] = None,
    ) -> None:
        QtCore, QtGui, QtWidgets = _qt()
        item = _make_keypoint_item(
            x, y, radius,
            view_name=view_name, fish_idx=fish_idx, node=node,
            color_rgb=color_rgb, fill_alpha=fill_alpha,
            on_moved=on_moved, on_release=on_release, on_delete=on_delete,
            on_toggle_visible=on_toggle_visible,
            on_request_swap=on_request_swap,
            on_request_swap_view=on_request_swap_view,
            on_place_node=on_place_node,
            missing_nodes=missing_nodes,
            z=2.0,
        )
        self.scene.addItem(item)
        self.keypoint_items.append(item)
        if label and SHOW_POINT_LABELS:
            text = self.scene.addText(label)
            text.setDefaultTextColor(QtGui.QColor(*color_rgb))
            font = text.font()
            font.setBold(True)
            text.setFont(font)
            text.setPos(x + radius + 2, y - radius - 2)
            text.setZValue(2.1)
            self.keypoint_items.append(text)

    def add_halo(
        self,
        x: float,
        y: float,
        *,
        color_rgb: Tuple[int, int, int],
        radius: float = 16.0,
        width: float = 2.5,
    ) -> None:
        """Hollow ring drawn behind a keypoint to convey reprojection error."""
        QtCore, QtGui, QtWidgets = _qt()
        pen = QtGui.QPen(QtGui.QColor(*color_rgb, 230))
        pen.setWidthF(width)
        pen.setCosmetic(True)
        ring = self.scene.addEllipse(
            x - radius, y - radius, 2 * radius, 2 * radius, pen,
            QtGui.QBrush(QtCore.Qt.NoBrush),
        )
        ring.setZValue(1.5)
        self.keypoint_items.append(ring)

    def add_line(self, p1, p2, color_rgb, width=1.5):
        QtCore, QtGui, QtWidgets = _qt()
        pen = QtGui.QPen(QtGui.QColor(*color_rgb))
        pen.setWidthF(width)
        pen.setCosmetic(True)
        line = self.scene.addLine(p1[0], p1[1], p2[0], p2[1], pen)
        line.setZValue(0.5)
        self.keypoint_items.append(line)

    def add_arrow(self, p_tail, p_mouth, color_rgb, width=1.5,
                  head_len=13.0, head_deg=26.0, tip_gap=10.0):
        """Body-axis edge drawn as an arrow pointing tail -> mouth.

        The arrowhead sits just short of the mouth marker (backed off by
        ``tip_gap`` so it clears the keypoint circle). Because the head marks
        the mouth end, a mouth<->tail flip reverses the arrow and is obvious at
        a glance -- the main thing an annotator is hunting for at crossings.
        Sizes are in scene (image-pixel) units so they scale with zoom like the
        keypoints; the pen is cosmetic so the stroke stays crisp.
        """
        import math
        QtCore, QtGui, QtWidgets = _qt()
        xt, yt = float(p_tail[0]), float(p_tail[1])
        xm, ym = float(p_mouth[0]), float(p_mouth[1])
        pen = QtGui.QPen(QtGui.QColor(*color_rgb))
        pen.setWidthF(width)
        pen.setCosmetic(True)
        dx, dy = xm - xt, ym - yt
        L = math.hypot(dx, dy)
        if L < 1e-6:
            return
        ux, uy = dx / L, dy / L
        # Shorten the head geometry for very short (curled-fish) edges so the
        # arrowhead never overshoots the tail.
        tg = min(tip_gap, 0.4 * L)
        hl = min(head_len, 0.5 * L)
        tipx, tipy = xm - ux * tg, ym - uy * tg          # arrowhead apex
        shaft = self.scene.addLine(xt, yt, tipx, tipy, pen)
        shaft.setZValue(0.5)
        self.keypoint_items.append(shaft)
        ang = math.atan2(uy, ux)
        ha = math.radians(head_deg)
        for s in (+1.0, -1.0):
            bx = tipx - hl * math.cos(ang + s * ha)
            by = tipy - hl * math.sin(ang + s * ha)
            barb = self.scene.addLine(tipx, tipy, bx, by, pen)
            barb.setZValue(0.5)
            self.keypoint_items.append(barb)

    # -------------------- internals --------------------

    def _set_label(self, name: str) -> None:
        QtCore, QtGui, QtWidgets = _qt()
        if self.label_item is None:
            self.label_item = self.scene.addText(name)
            font = self.label_item.font()
            font.setPointSize(14)
            font.setBold(True)
            self.label_item.setFont(font)
            self.label_item.setDefaultTextColor(QtGui.QColor(220, 220, 220))
            self.label_item.setZValue(2)
        self.label_item.setPlainText(name)
        self._reposition_label()

    def _reposition_label(self):
        if self.label_item is None:
            return
        self.label_item.setPos(8, 8)

    # -------------------- mouse events --------------------

    def _nearest_point(self, pos):
        """The visible draggable keypoint nearest to viewport position
        ``pos``, if it lies within its own on-screen radius (+4 px) or
        :data:`GRAB_PX`, whichever is larger; else None."""
        QtCore, QtGui, QtWidgets = _qt()
        movable = QtWidgets.QGraphicsItem.ItemIsMovable
        scale = self.view.transform().m11()
        best, best_d = None, None
        for item in self.keypoint_items:
            if not hasattr(item, "_fish_idx") or not item.isVisible():
                continue
            if not (item.flags() & movable):
                continue
            c = self.view.mapFromScene(item.scenePos())
            d = float(np.hypot(c.x() - pos.x(), c.y() - pos.y()))
            r_screen = item.boundingRect().width() / 2.0 * scale
            if d <= max(GRAB_PX, r_screen + 4.0) and (best_d is None or d < best_d):
                best, best_d = item, d
        return best

    def _handle_press(self, ev) -> bool:
        """Returns True when the press is consumed here (a point grab)."""
        QtCore, QtGui, QtWidgets = _qt()
        if ev.button() != QtCore.Qt.LeftButton:
            return False
        # A plain left press on or near a point drags that point and nothing
        # else. Deciding from the topmost item alone (below) let the text
        # labels, which lie above the points, turn a press on a point into a
        # pan -- or a pan plus Qt's own item drag at the same time.
        if (
            ev.modifiers() == QtCore.Qt.NoModifier
            and (self._can_grab is None or self._can_grab())
        ):
            item = self._nearest_point(ev.pos())
            if item is not None:
                self._grab_item = item
                self._grab_offset = item.scenePos() - self.view.mapToScene(ev.pos())
                self._grab_moved = False
                self._press_pos = None
                return True
        # If the click landed on a draggable keypoint, defer to Qt's
        # built-in item drag and don't track the press at the view level.
        scene_pt = self.view.mapToScene(ev.pos())
        item = self.scene.itemAt(scene_pt, self.view.transform())
        if (
            item is not None
            and item is not self.image_item
            and item is not self.label_item
            and (item.flags() & QtWidgets.QGraphicsItem.ItemIsMovable)
        ):
            self._press_pos = None
            return False
        self._press_pos = (ev.pos().x(), ev.pos().y())
        # Set to True the first time movement crosses the click→drag
        # threshold; subsequent moves emit pan events on every pixel
        # without re-checking. Reset on release.
        self._press_in_drag = False
        return False

    def _handle_move(self, ev) -> bool:
        QtCore, QtGui, QtWidgets = _qt()
        if self._grab_item is not None:
            if ev.buttons() & QtCore.Qt.LeftButton:
                # Same path as Qt's item drag: itemChange reports every move
                # through the item's on_moved callback (undo + status).
                self._grab_item._dragging = True
                self._grab_moved = True
                self._grab_item.setPos(self.view.mapToScene(ev.pos()) + self._grab_offset)
            return True
        if self._press_pos is None:
            return False
        if not (ev.buttons() & QtCore.Qt.LeftButton):
            return False
        dx = ev.pos().x() - self._press_pos[0]
        dy = ev.pos().y() - self._press_pos[1]
        if not self._press_in_drag:
            # Wait until the user has moved enough that this is clearly
            # a drag gesture, not a click. After that, emit every move.
            if abs(dx) <= 4 and abs(dy) <= 4:
                return False
            self._press_in_drag = True
        if dx == 0 and dy == 0:
            return False
        self._on_pan(self.view_name, dx, dy)
        self._press_pos = (ev.pos().x(), ev.pos().y())
        return False

    def _handle_release(self, ev) -> bool:
        QtCore, QtGui, QtWidgets = _qt()
        if self._grab_item is not None and ev.button() == QtCore.Qt.LeftButton:
            item, self._grab_item = self._grab_item, None
            if self._grab_moved:
                item._dragging = False
                item._on_release(item._view_name, item._fish_idx, item._node)
            return True
        if ev.button() == QtCore.Qt.LeftButton and self._press_pos is not None:
            # If the user never crossed the drag threshold, treat the press
            # as a plain click (add-instance / place node).
            if not self._press_in_drag:
                scene_pt = self.view.mapToScene(ev.pos())
                self._on_click(self.view_name, float(scene_pt.x()), float(scene_pt.y()))
            self._press_pos = None
            self._press_in_drag = False
        return False

    def _handle_wheel(self, ev):
        if self._on_wheel is None:
            return False
        scene_pt = self.view.mapToScene(ev.pos())
        delta_y = ev.angleDelta().y()
        self._on_wheel(self.view_name, float(scene_pt.x()), float(scene_pt.y()), delta_y)
        return True


def _make_keypoint_item(
    x: float,
    y: float,
    radius: float,
    *,
    view_name: str,
    fish_idx: int,
    node: str,
    color_rgb: Tuple[int, int, int],
    fill_alpha: int = 110,
    on_moved,
    on_release,
    on_delete,
    on_toggle_visible,
    on_request_swap,
    on_request_swap_view=None,
    on_place_node=None,
    missing_nodes=None,
    z: float = 1.0,
):
    """Create a movable :class:`QGraphicsEllipseItem` that streams its
    position back via callbacks. Right-click pops up a delete menu.

    ``missing_nodes`` is a zero-argument callable returning the nodes this
    fish lacks in this view, evaluated when the menu opens rather than when
    the item is built — the set changes as the user works, and a list captured
    at construction time would go stale between redraws.
    """
    QtCore, QtGui, QtWidgets = _qt()

    class _KeypointItem(QtWidgets.QGraphicsEllipseItem):
        def __init__(self):
            super().__init__(-radius, -radius, 2 * radius, 2 * radius)
            self.setFlag(self.ItemIsMovable, True)
            self.setFlag(self.ItemIsSelectable, True)
            self.setFlag(self.ItemSendsScenePositionChanges, True)
            self.setAcceptedMouseButtons(
                QtCore.Qt.LeftButton | QtCore.Qt.RightButton
            )
            pen = QtGui.QPen(QtGui.QColor(*color_rgb))
            pen.setWidthF(2.0)
            pen.setCosmetic(True)
            self.setPen(pen)
            self.setBrush(QtGui.QBrush(QtGui.QColor(*color_rgb, fill_alpha)))
            self.setPos(x, y)
            self.setZValue(z)
            # Tag with metadata for the drag/delete handlers.
            self._view_name = view_name
            self._fish_idx = fish_idx
            self._node = node
            self._on_moved = on_moved
            self._on_release = on_release
            self._on_delete = on_delete
            self._on_toggle_visible = on_toggle_visible
            self._on_request_swap = on_request_swap
            self._on_request_swap_view = on_request_swap_view
            self._on_place_node = on_place_node
            self._missing_nodes = missing_nodes
            self._dragging = False

        def itemChange(self, change, value):
            if change == self.ItemScenePositionHasChanged and self._dragging:
                pos = self.pos()
                self._on_moved(
                    self._view_name, self._fish_idx, self._node,
                    float(pos.x()), float(pos.y()),
                )
            return super().itemChange(change, value)

        def mousePressEvent(self, ev):
            if ev.button() == QtCore.Qt.RightButton:
                ctrl = bool(ev.modifiers() & QtCore.Qt.ControlModifier)
                if not ctrl:
                    # Plain right-click = toggle hidden/visible (most common
                    # operation, no menu).
                    self._on_toggle_visible(
                        self._view_name, self._fish_idx, self._node,
                    )
                    ev.accept()
                    return
                # Ctrl + right-click = destructive / structural menu.
                menu = QtWidgets.QMenu()
                act_swap_view = (
                    menu.addAction(
                        f"Swap ID_{self._fish_idx + 1} in {self._view_name} "
                        f"only…"
                    )
                    if self._on_request_swap_view else None
                )
                act_swap = menu.addAction(
                    f"Swap ID_{self._fish_idx + 1} ↔ another (across all views)…"
                )
                # Offer to place any node this fish is missing in this view.
                # The two-click add flow only ever builds a whole new fish, so
                # without this a seeded instance whose pectoral was left
                # unplaced (no mouth or no tail to interpolate from) could
                # never be completed.
                place_actions = {}
                missing = (
                    self._missing_nodes(self._view_name, self._fish_idx)
                    if self._missing_nodes and self._on_place_node else []
                )
                if missing:
                    menu.addSeparator()
                    for node in missing:
                        place_actions[menu.addAction(
                            f"Place {node} here (ID_{self._fish_idx + 1}, "
                            f"{self._view_name})"
                        )] = node
                menu.addSeparator()
                act_kp = menu.addAction(
                    f"Delete this {self._node} (ID_{self._fish_idx + 1}, "
                    f"{self._view_name})"
                )
                act_inst = menu.addAction(
                    f"Delete instance (ID_{self._fish_idx + 1}, all nodes "
                    f"in {self._view_name})"
                )
                menu.addSeparator()
                act_fish = menu.addAction(
                    f"Delete ID_{self._fish_idx + 1} from ALL views"
                )
                chosen = menu.exec_(ev.screenPos())
                if chosen is None:
                    ev.accept()
                    return
                if chosen in place_actions:
                    self._on_place_node(
                        self._view_name, self._fish_idx, place_actions[chosen],
                    )
                elif act_swap_view is not None and chosen is act_swap_view:
                    self._on_request_swap_view(
                        self._view_name, self._fish_idx,
                    )
                elif chosen is act_swap:
                    self._on_request_swap(
                        self._view_name, self._fish_idx,
                    )
                elif chosen is act_kp:
                    self._on_delete(self._view_name, self._fish_idx, self._node, "keypoint")
                elif chosen is act_inst:
                    self._on_delete(self._view_name, self._fish_idx, None, "instance")
                elif chosen is act_fish:
                    self._on_delete(self._view_name, self._fish_idx, None, "fish")
                ev.accept()
                return
            self._dragging = True
            super().mousePressEvent(ev)

        def mouseReleaseEvent(self, ev):
            super().mouseReleaseEvent(ev)
            if self._dragging:
                self._dragging = False
                self._on_release(
                    self._view_name, self._fish_idx, self._node,
                )

    return _KeypointItem()


def _error_color(err_px: float) -> Tuple[int, int, int]:
    """Map per-view reprojection error to RGB: green→yellow→red."""
    if not np.isfinite(err_px):
        return (160, 160, 160)
    if err_px < 3.0:
        return (60, 200, 80)
    if err_px < 8.0:
        return (220, 200, 30)
    return (230, 60, 50)


def _make_event_filter(pane: ViewPane):
    """Create a QObject subclass that forwards viewport mouse events to the
    owning :class:`ViewPane`. Done via a closure so we can defer the import
    of Qt classes until call time.
    """
    QtCore, QtGui, QtWidgets = _qt()

    class _Filter(QtCore.QObject):
        def eventFilter(self, _obj, ev):
            et = ev.type()
            # The mouse handlers return True only while they drag a point
            # themselves; the event is then consumed so Qt does not also
            # start its own item drag.
            if et == QtCore.QEvent.MouseButtonPress:
                return pane._handle_press(ev)
            elif et == QtCore.QEvent.MouseMove:
                return pane._handle_move(ev)
            elif et == QtCore.QEvent.MouseButtonRelease:
                return pane._handle_release(ev)
            elif et == QtCore.QEvent.Wheel:
                # Consume the event so QGraphicsView doesn't also try to
                # scroll vertically when the user wheels for zoom.
                if pane._handle_wheel(ev):
                    return True
            return False

    return _Filter()


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------

class MultiviewWindow:
    """Top-level annotation window."""

    def __init__(
        self,
        *,
        labels,
        cal: Calibration,
        group_keys: List[Tuple[str, int]],
        groups_src,
        medaka_data_dir: Path,
        out_path: Path,
    ):
        QtCore, QtGui, QtWidgets = _qt()
        self.labels = labels
        self.cal = cal
        self.group_keys = group_keys
        self.groups_src = groups_src
        self.medaka_data_dir = medaka_data_dir
        self.out_path = out_path

        self.cur_idx: int = 0
        self.cur_group: Optional[FrameGroup] = None
        # Per-pane [focus_x, focus_y, zoom] in image pixels / display pixels
        # per image pixel. Filled on first display (image centre, self.zoom).
        self._pane_state: Dict[str, List[float]] = {}
        self.zoom: float = 0.5  # initial zoom; afterwards the last one used
        # Display-only hiding: Space held hides every marker, 1-9 hide the
        # markers of single fish on the current moment (indices, 0-based).
        self._space_peek: bool = False
        self._display_off: set = set()
        self._display_moment: Optional[int] = None
        self.keypoint_size: str = DEFAULT_KEYPOINT_SIZE
        # State machine for instance entry: None | "place_mouth" | "place_tail"
        # | "place_node". The first two build a whole new fish from two clicks
        # on the body axis; "place_node" is the one-shot mode that drops a
        # single missing keypoint into a fish that already exists (see
        # ``_begin_place_node``), which the two-click flow cannot express.
        self.add_mode: Optional[str] = None
        self.pending_view: Optional[str] = None
        self.pending_mouth: Optional[Tuple[float, float]] = None
        self.pending_fish_idx: Optional[int] = None
        # Target of a pending "place_node": (fish_idx, view, node).
        self.pending_node: Optional[Tuple[int, str, str]] = None
        # Per-group edit cache so navigating away doesn't drop the user's
        # changes. Keyed by ``(experiment, frame_idx)``. Built on demand;
        # rebuilt from the source LFs only when first visited.
        self._edited_groups: Dict[Tuple[str, int], FrameGroup] = {}
        # Per-group undo history for Ctrl+Z: (what was done, the fish list
        # before it). Kept for the session only; not saved.
        self._undo: Dict[Tuple[str, int], List[Tuple[str, List[FishKeypoints]]]] = {}
        self._drag_undo_taken = False

        # Build window.
        self.window = QtWidgets.QMainWindow()
        self.window.setWindowTitle("Medaka multi-view annotator (PyQt)")
        self.window.resize(1500, 900)

        central = QtWidgets.QWidget()
        self.window.setCentralWidget(central)
        root_layout = QtWidgets.QVBoxLayout(central)

        # Toolbar.
        self.toolbar = QtWidgets.QHBoxLayout()
        self._build_toolbar(self.toolbar)
        root_layout.addLayout(self.toolbar)

        # Three view panes.
        self.panes: Dict[str, ViewPane] = {}
        view_row = QtWidgets.QHBoxLayout()
        for view in VIEWS:
            pane = ViewPane(
                view, self.on_pane_click, self.on_pane_pan, self.on_pane_wheel,
                can_grab=lambda: self.add_mode not in (
                    "place_mouth", "place_tail", "place_node"),
            )
            self.panes[view] = pane
            view_row.addWidget(pane.view)
        root_layout.addLayout(view_row, stretch=1)

        # Status bar.
        self.status = self.window.statusBar()
        self.status.showMessage("Ready.")

        # Right-side help panel.
        self._add_help_dock()

        # Belt-and-braces: an application-level key filter that catches the
        # most-used shortcuts regardless of widget focus. QShortcut doesn't
        # always win against QGraphicsView's keyboard handling.
        self._install_global_key_filter()

        # Initial render.
        self._render_current()

        # Safety net: the annotator otherwise only persists on Ctrl+S (no
        # auto-save), so closing the window silently discards edits. Add a
        # periodic quiet autosave plus a save when the app is about to quit;
        # both write the same quick-save file that auto-resume reloads next
        # open, so forgetting Ctrl+S no longer loses work.
        QtCore, QtGui, QtWidgets = _qt()
        self._autosave_timer = QtCore.QTimer(self.window)
        self._autosave_timer.setInterval(120_000)  # 2 minutes
        self._autosave_timer.timeout.connect(self._autosave_quiet)
        self._autosave_timer.start()
        _app = QtWidgets.QApplication.instance()
        if _app is not None:
            _app.aboutToQuit.connect(self._autosave_quiet)

    def _autosave_quiet(self):
        """Autosave (periodic + on app exit) so edits survive even if the user
        never presses Ctrl+S. Silent on success; failures are surfaced/logged
        by :meth:`_safe_save`. Writes the quick-save file auto-resume reloads.
        """
        if self.cur_group is None and not self._edited_groups:
            return
        self._safe_save("autosave", self.out_path, embed=False)

    def _install_global_key_filter(self):
        QtCore, QtGui, QtWidgets = _qt()
        win = self  # closure capture

        digits = {getattr(QtCore.Qt, f"Key_{d}"): d - 1 for d in range(1, 10)}
        text_inputs = (QtWidgets.QLineEdit, QtWidgets.QAbstractSpinBox,
                       QtWidgets.QTextEdit)

        class _KeyFilter(QtCore.QObject):
            def eventFilter(self, obj, ev):
                et = ev.type()
                if et not in (QtCore.QEvent.KeyPress, QtCore.QEvent.KeyRelease):
                    return False
                key = ev.key()
                mods = ev.modifiers()
                # Display-only hiding. Space acts on press *and* release (hold
                # to hide); 1-9 toggle one fish. Not inside a text field, and
                # only for this window.
                if key == QtCore.Qt.Key_Space or key in digits:
                    if (isinstance(QtWidgets.QApplication.focusWidget(), text_inputs)
                            or not win.window.isActiveWindow()):
                        return False
                    if key == QtCore.Qt.Key_Space and mods == QtCore.Qt.NoModifier:
                        if not ev.isAutoRepeat():
                            win.set_space_peek(et == QtCore.QEvent.KeyPress)
                        return True
                    if key in digits and mods in (QtCore.Qt.NoModifier,
                                                  QtCore.Qt.KeypadModifier):
                        if et == QtCore.QEvent.KeyPress and not ev.isAutoRepeat():
                            win.toggle_fish_display(digits[key])
                        return True
                    return False
                if et != QtCore.QEvent.KeyPress:
                    return False
                # Only handle "no modifier" presses so Ctrl+S etc. still work
                # via QShortcut.
                no_mods = mods == QtCore.Qt.NoModifier
                if no_mods and key == QtCore.Qt.Key_F:
                    win.fill_missing_views()
                    return True
                if no_mods and key == QtCore.Qt.Key_I:
                    win.add_btn.toggle()
                    return True
                if no_mods and key == QtCore.Qt.Key_L:
                    win.toggle_point_labels()
                    return True
                if no_mods and key == QtCore.Qt.Key_Left:
                    win.prev_frame()
                    return True
                if no_mods and key == QtCore.Qt.Key_Right:
                    win.next_frame()
                    return True
                if no_mods and key == QtCore.Qt.Key_Escape:
                    win.cancel_add()
                    return True
                if no_mods and key == QtCore.Qt.Key_Equal:
                    win.bump_zoom(1.25)
                    return True
                if no_mods and key == QtCore.Qt.Key_Minus:
                    win.bump_zoom(0.8)
                    return True
                if no_mods and key == QtCore.Qt.Key_0:
                    win.fit_zoom()
                    return True
                return False

        self._global_key_filter = _KeyFilter()
        QtWidgets.QApplication.instance().installEventFilter(self._global_key_filter)

    # -------------------- toolbar --------------------

    def _build_toolbar(self, layout):
        QtCore, QtGui, QtWidgets = _qt()

        prev_btn = QtWidgets.QToolButton()
        prev_btn.setText("◀ Prev (Left)")
        prev_btn.clicked.connect(self.prev_frame)
        layout.addWidget(prev_btn)

        next_btn = QtWidgets.QToolButton()
        next_btn.setText("Next (Right) ▶")
        next_btn.clicked.connect(self.next_frame)
        layout.addWidget(next_btn)

        layout.addSpacing(20)

        self.add_btn = QtWidgets.QToolButton()
        self.add_btn.setText("Add instance (I)")
        self.add_btn.setCheckable(True)
        self.add_btn.toggled.connect(self.toggle_add_mode)
        layout.addWidget(self.add_btn)

        zoom_in_btn = QtWidgets.QToolButton()
        zoom_in_btn.setText("Zoom + (=)")
        zoom_in_btn.clicked.connect(lambda: self.bump_zoom(1.25))
        layout.addWidget(zoom_in_btn)

        zoom_out_btn = QtWidgets.QToolButton()
        zoom_out_btn.setText("Zoom − (-)")
        zoom_out_btn.clicked.connect(lambda: self.bump_zoom(0.8))
        layout.addWidget(zoom_out_btn)

        zoom_fit_btn = QtWidgets.QToolButton()
        zoom_fit_btn.setText("Fit view (0)")
        zoom_fit_btn.clicked.connect(self.fit_zoom)
        layout.addWidget(zoom_fit_btn)

        fit_instances_btn = QtWidgets.QToolButton()
        fit_instances_btn.setText("Fit instances (Ctrl+0)")
        fit_instances_btn.setToolTip(
            "Center and zoom all three views to the current frame's fish."
        )
        fit_instances_btn.clicked.connect(self.fit_instances)
        layout.addWidget(fit_instances_btn)

        keypoint_size_label = QtWidgets.QLabel("Keypoints:")
        layout.addWidget(keypoint_size_label)

        self.keypoint_size_combo = QtWidgets.QComboBox()
        self.keypoint_size_combo.addItems(list(KEYPOINT_SIZE_RADII_PX))
        self.keypoint_size_combo.setCurrentText(self.keypoint_size)
        self.keypoint_size_combo.setToolTip(
            "Change the mouth/tail circle size in all three views."
        )
        self.keypoint_size_combo.currentTextChanged.connect(
            self.set_keypoint_size
        )
        layout.addWidget(self.keypoint_size_combo)

        layout.addStretch(1)

        self.frame_label = QtWidgets.QLabel("")
        # Fixed width: its text length changes every moment, and as a normal
        # label that changed the toolbar's minimum width, so the window, the
        # panes and every image shifted when moving between moments.
        self.frame_label.setSizePolicy(
            QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Preferred
        )
        self.frame_label.setFixedWidth(
            self.frame_label.fontMetrics().horizontalAdvance(
                "[9999/9999] 20251231_XX_9_9_FCMC @ frame 9999999"
            ) + 8
        )
        layout.addWidget(self.frame_label)

        save_btn = QtWidgets.QToolButton()
        save_btn.setText("Save (Ctrl+S)")
        save_btn.setToolTip(
            "Quick save — references the seed's videos. Fast (~seconds). "
            "Use this for working iterations."
        )
        save_btn.clicked.connect(self.save)
        layout.addWidget(save_btn)

        save_full_btn = QtWidgets.QToolButton()
        save_full_btn.setText("Save full (Ctrl+Shift+S)")
        save_full_btn.setToolTip(
            "Full self-contained save (writes <out>_full.pkg.slp). "
            "Re-embeds every user-labeled frame so the file is portable "
            "across machines. Slower."
        )
        save_full_btn.clicked.connect(self.save_full)
        layout.addWidget(save_full_btn)

        # Keyboard shortcuts on the main window.
        self._make_shortcut("Left", self.prev_frame)
        self._make_shortcut("Right", self.next_frame)
        self._make_shortcut("I", lambda: self.add_btn.toggle())
        self._make_shortcut("=", lambda: self.bump_zoom(1.25))
        self._make_shortcut("+", lambda: self.bump_zoom(1.25))
        self._make_shortcut("-", lambda: self.bump_zoom(0.8))
        self._make_shortcut("0", self.fit_zoom)
        self._make_shortcut("Ctrl+0", self.fit_instances)
        self._make_shortcut("Ctrl+S", self.save)
        self._make_shortcut("Ctrl+Shift+S", self.save_full)
        self._make_shortcut("Escape", self.cancel_add)
        self._make_shortcut("F", self.fill_missing_views)
        self._make_shortcut("L", self.toggle_point_labels)
        self._make_shortcut("Ctrl+Z", self.undo)

    def set_keypoint_size(self, size_name: str) -> None:
        """Apply a toolbar-selected marker size without altering labels."""
        keypoint_radius(size_name)  # Validate before changing GUI state.
        self.keypoint_size = size_name
        self._draw_keypoints()
        self.status.showMessage(f"Keypoint circles: {size_name}.", 2500)

    def toggle_point_labels(self) -> None:
        """Show/hide the text beside each keypoint (``L``).

        Markers are never affected — only the text. Nothing about the
        annotation changes, so this is safe to leave off while working: the
        saved package is identical either way.
        """
        shown = set_point_labels_visible(not SHOW_POINT_LABELS)
        self._draw_keypoints()
        self.status.showMessage(
            "Point labels ON." if shown
            else "Point labels OFF — markers unchanged, press L to restore.",
            2500,
        )

    def _make_shortcut(self, key, handler):
        QtCore, QtGui, QtWidgets = _qt()
        sc = QtWidgets.QShortcut(QtGui.QKeySequence(key), self.window)
        # ApplicationShortcut so the shortcut fires even when focus is on a
        # child widget (the QGraphicsView panes capture keyboard input
        # otherwise).
        sc.setContext(QtCore.Qt.ApplicationShortcut)
        sc.activated.connect(handler)

    def _add_help_dock(self):
        QtCore, QtGui, QtWidgets = _qt()
        text = (
            "<h3>Multi-view annotator</h3>"
            "<b>Views</b>: each view zooms and pans on its own. Wheel = zoom "
            "the view under the cursor, about the cursor. Drag the background "
            "= pan that view. A plain click does not move any view.<br>"
            "<b>Drag a point</b>: press on a point, or within a few pixels of "
            "it, and drag: the nearest point moves, the view does not (also "
            "under a text label). Not while placing a new fish.<br>"
            "<b>Hide markers</b> (display only): hold <kbd>Space</kbd> to hide "
            "every marker; <kbd>1</kbd>&ndash;<kbd>9</kbd> hide / show fish "
            "ID_1&ndash;ID_9 in all views. A hidden fish cannot be clicked, so "
            "the fish under it can. The next moment shows every fish again."
            "<br><br>"
            "<b>Add instance (I)</b>: enter add mode. Next click = mouth; "
            "click after that = tail. The two clicks must be in the same "
            "view. After committing, candidate IDs are computed via "
            "calibration and one is shown in a popup. Any interior node "
            "(e.g. <b>pectoral</b>) is placed automatically on the "
            "mouth&rarr;tail line and must then be dragged onto the "
            "animal.<br><br>"
            "<b>Interior nodes</b>: drawn as a smaller, half-filled circle "
            "so they read differently from the solid mouth and the hollow "
            "tail. They start on the body axis, which is a <i>guess</i>, "
            "not a measurement &mdash; every one needs looking at.<br>"
            "<b>A missing node</b> (the seed leaves one unplaced wherever "
            "the mouth or tail had no position to interpolate from): "
            "Ctrl + right-click any keypoint of that fish and choose "
            "<b>Place &lt;node&gt; here</b>, then click the spot. Do not "
            "use Add instance for this &mdash; it would create a duplicate "
            "fish.<br><br>"
            "<b>F</b>: pair every instance across the three views at once "
            "(calibration, all nodes), then propose the points a fish still "
            "lacks in one view from its other two. F never deletes an "
            "instance and keeps your pairing unless the calibration clearly "
            "prefers another. When two pairings fit almost equally well it "
            "says <i>CHECK THE IDs</i>.<br>"
            "<b>Ctrl+Z</b>: undo the last edit on this moment (F, swaps, "
            "deletes, adds, drags, hidden/visible).<br>"
            "<b>Right-click a keypoint</b>: toggle hidden ↔ visible "
            "immediately. Hidden keypoints are drawn with the alternate "
            "fill and saved with <code>visible=False</code>.<br>"
            "<b>Ctrl + right-click a keypoint</b>: menu with <b>Swap ID in "
            "this view only</b> (fixes one view without touching the other "
            "two), Swap ID across all views, Place &lt;missing node&gt; here, "
            "delete-this-keypoint, delete-this-instance, "
            "delete-fish-across-all-views.<br>"
            "IDs only link the views while you work: the saved file keeps "
            "each view's instances, not which fish they are.<br><br>"
            "<b>Frame nav</b>: <kbd>←</kbd> prev, <kbd>→</kbd> next.<br>"
            "<b>Zoom</b>: <kbd>=</kbd>/<kbd>-</kbd> zoom every view; "
            "<kbd>0</kbd> fits each image and <kbd>Ctrl+0</kbd> fits each "
            "view to its own instances.<br>"
            "<b>Keypoints</b>: choose Small, Medium, or Large in the toolbar "
            "to change the mouth/tail circle size in all three views.<br>"
            "<b>Labels</b>: <kbd>L</kbd> hides/shows the text beside each "
            "keypoint, so a position can be judged against the pixels with "
            "nothing written over them. Markers are untouched &mdash; a hidden "
            "node still reads from its fill, and the annotation is identical "
            "either way.<br>"
            "<b>Save</b>: <kbd>Ctrl+S</kbd> = quick save (references each "
            "frame's source video). "
            "<kbd>Ctrl+Shift+S</kbd> = full save with embedded frames "
            "(<code>&lt;out&gt;_full.pkg.slp</code>) — for sharing.<br>"
            "<b>Auto-resume</b>: when you re-open the GUI it loads the seed, "
            "then overlays annotations from the previous quick-save "
            "(<code>--out</code>) if it exists. Pass <code>--no-resume</code> "
            "to start fresh from the seed."
        )
        label = QtWidgets.QLabel(text)
        label.setWordWrap(True)
        label.setMinimumWidth(280)
        # The text is longer than a laptop screen is tall: let it scroll.
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        scroll.setWidget(label)
        scroll.setMinimumWidth(
            label.minimumWidth() + scroll.verticalScrollBar().sizeHint().width() + 4
        )
        dock = QtWidgets.QDockWidget("Help", self.window)
        dock.setWidget(scroll)
        self.window.addDockWidget(QtCore.Qt.RightDockWidgetArea, dock)

    # -------------------- frame nav --------------------

    def _render_current(self):
        if not self.group_keys:
            self.status.showMessage("No groups in this seed.")
            return
        # Fish hidden with 1-9 are shown again on every other moment, so a
        # hidden fish is never carried over unnoticed.
        if self._display_moment != self.cur_idx:
            self._display_off = set()
            self._display_moment = self.cur_idx
        # Stash the current group's edits before swapping it out.
        self._stash_current_group()
        key = self.group_keys[self.cur_idx]
        if key in self._edited_groups:
            self.cur_group = self._edited_groups[key]
            # Images were dropped to save RAM when the group was last
            # stashed; reload from sources. Keypoints are preserved.
            self._reload_images_into_group(self.cur_group)
        else:
            self.cur_group = build_frame_group(
                key,
                self.groups_src[key],
                medaka_data_dir=self.medaka_data_dir,
                cal=self.cal,
            )
        for view, pane in self.panes.items():
            pane.set_image(self.cur_group.images[view])
        self._sync_views()
        self._draw_keypoints()
        self.frame_label.setText(
            f"[{self.cur_idx + 1}/{len(self.group_keys)}] "
            f"{key[0]} @ frame {key[1]}"
        )
        self._update_status()

    def _stash_current_group(self) -> None:
        """Cache the current group (without its image data) so the user's
        edits survive navigating to other frames."""
        if self.cur_group is None:
            return
        key = (self.cur_group.experiment, self.cur_group.frame_idx)
        # Drop the images to keep memory bounded — they'll be reloaded if
        # the user comes back.
        self.cur_group.images = {}
        self._edited_groups[key] = self.cur_group

    def _reload_images_into_group(self, grp: FrameGroup) -> None:
        for view in VIEWS:
            lf = grp.src_lfs.get(view)
            img = load_image_for_view(
                lf,
                medaka_data_dir=self.medaka_data_dir,
                experiment=grp.experiment,
                view=view,
                frame_idx=grp.frame_idx,
            )
            if img is None:
                img = np.full((1200, 1200, 3), 30, dtype=np.uint8)
            grp.images[view] = img

    def next_frame(self):
        self.cur_idx = min(self.cur_idx + 1, len(self.group_keys) - 1)
        self.cancel_add()
        self._render_current()

    def prev_frame(self):
        self.cur_idx = max(self.cur_idx - 1, 0)
        self.cancel_add()
        self._render_current()

    # -------------------- focus / zoom (per view) --------------------
    #
    # Each pane keeps its own [focus_x, focus_y, zoom] in self._pane_state:
    # focus in that view's image pixels, zoom in display pixels per image
    # pixel. Nothing here goes through the calibration, so a view can be
    # zoomed or panned anywhere -- also near the surface or a corner, where
    # the old shared focus_xyz could not be solved -- without moving the
    # other two.

    def _pane_view_state(self, view: str) -> List[float]:
        """[focus_x, focus_y, zoom] of one pane; image centre on first use."""
        st = self._pane_state.get(view)
        if st is None:
            wh = self.panes[view].image_wh or (1200, 1200)
            st = [wh[0] / 2.0, wh[1] / 2.0, float(self.zoom)]
            self._pane_state[view] = st
        return st

    def _show_pane(self, view: str) -> None:
        fx, fy, z = self._pane_view_state(view)
        wh = self.panes[view].image_wh or (1200, 1200)
        # Keep the focus within one image of the frame so the picture cannot
        # be thrown off screen.
        fx = float(np.clip(fx, -0.5 * wh[0], 1.5 * wh[0]))
        fy = float(np.clip(fy, -0.5 * wh[1], 1.5 * wh[1]))
        self._pane_state[view][:2] = [fx, fy]
        self.panes[view].set_focus((fx, fy), z)

    def _fit_pane(self, view: str, points: List[Tuple[float, float]],
                  margin: float = 1.25) -> None:
        """Zoom ``view`` so ``points`` (or, if empty, the whole image) fit."""
        pane = self.panes[view]
        vp = pane.view.viewport()
        wh = pane.image_wh or (1200, 1200)
        if points:
            arr = np.asarray(points, dtype=float)
            lo, hi = arr.min(axis=0), arr.max(axis=0)
            span = np.maximum(hi - lo, 60.0) * margin
            centre = (lo + hi) / 2.0
        else:
            span = np.asarray(wh, dtype=float) * 1.03
            centre = np.asarray(wh, dtype=float) / 2.0
        z = min(vp.width() / span[0], vp.height() / span[1])
        self._pane_state[view] = [float(centre[0]), float(centre[1]),
                                  float(np.clip(z, ZOOM_MIN, ZOOM_MAX))]
        self._show_pane(view)

    def _sync_views(self):
        for view in self.panes:
            self._show_pane(view)

    def bump_zoom(self, factor):
        """=/-: zoom every pane about its own centre."""
        for view in self.panes:
            st = self._pane_view_state(view)
            st[2] = float(np.clip(st[2] * factor, ZOOM_MIN, ZOOM_MAX))
            self._show_pane(view)
        self._update_status()

    def fit_zoom(self):
        """0: fit each pane to its whole image."""
        for view in self.panes:
            self._fit_pane(view, [])
        self._update_status()

    def fit_instances(self):
        """Ctrl+0: fit each pane to its own instances."""
        if self.cur_group is None or not self.panes:
            return
        any_points = False
        for view in self.panes:
            points: List[Tuple[float, float]] = []
            for fk in self.cur_group.fish:
                for node in NODE_NAMES:
                    point = fk.node(node).get(view)
                    if point is None:
                        continue
                    xy = np.asarray(point, dtype=float)
                    if xy.shape == (2,) and np.all(np.isfinite(xy)):
                        points.append((float(xy[0]), float(xy[1])))
            any_points = any_points or bool(points)
            self._fit_pane(view, points)
        if not any_points:
            self.status.showMessage("No instances on this frame to fit.", 3000)
        self._update_status()

    # -------------------- click + pan handlers --------------------

    def on_pane_click(self, view: str, x_img: float, y_img: float):
        # A plain click outside the add / place modes does nothing: it used
        # to re-centre all three views on the click.
        if self.add_mode == "place_mouth":
            self._place_mouth(view, x_img, y_img)
        elif self.add_mode == "place_tail":
            self._place_tail(view, x_img, y_img)
        elif self.add_mode == "place_node":
            self._place_single_node(view, x_img, y_img)

    def on_pane_wheel(self, view: str, x_cursor: float, y_cursor: float, delta_y: int):
        """Mouse-wheel zoom of one pane, centred on the cursor: the image
        point under the cursor stays under it (new_focus is the weighted
        point between the old focus and the cursor)."""
        if delta_y == 0:
            return
        factor = 1.0 + 0.0015 * abs(delta_y)
        if delta_y < 0:
            factor = 1.0 / factor
        fx, fy, z = self._pane_view_state(view)
        new_z = float(np.clip(z * factor, ZOOM_MIN, ZOOM_MAX))
        if abs(new_z - z) < 1e-9:
            return
        r = z / new_z
        self._pane_state[view] = [r * fx + (1.0 - r) * x_cursor,
                                  r * fy + (1.0 - r) * y_cursor, new_z]
        self.zoom = new_z
        self._show_pane(view)
        self._update_status()

    def on_pane_pan(self, view: str, dx_px: float, dy_px: float):
        """Pan one pane so it tracks the drag exactly."""
        if abs(dx_px) < 0.01 and abs(dy_px) < 0.01:
            return
        fx, fy, z = self._pane_view_state(view)
        self._pane_state[view] = [fx - dx_px / z, fy - dy_px / z, z]
        self._show_pane(view)

    # -------------------- display-only hiding --------------------

    def _apply_marker_visibility(self) -> None:
        """Hide every drawn marker while Space is held; show them otherwise.
        (Fish switched off with 1-9 are not drawn at all.)"""
        for pane in self.panes.values():
            for item in pane.keypoint_items:
                item.setVisible(not self._space_peek)

    def set_space_peek(self, on: bool) -> None:
        self._space_peek = bool(on)
        self._apply_marker_visibility()

    def toggle_fish_display(self, fish_idx: int) -> None:
        """1-9: hide / show one fish's markers in all views (display only)."""
        if self.cur_group is None or fish_idx >= len(self.cur_group.fish):
            self.status.showMessage(f"No ID_{fish_idx + 1} on this moment.", 2500)
            return
        self._display_off ^= {fish_idx}
        self._draw_keypoints()
        hidden = ", ".join(f"ID_{i + 1}" for i in sorted(self._display_off))
        self.status.showMessage(
            f"Hidden (display only): {hidden}. Press the number again to show."
            if hidden else "All fish shown.",
            4000,
        )

    # -------------------- instance add --------------------

    def toggle_add_mode(self, on: bool):
        if on:
            self.add_mode = "place_mouth"
            self.pending_view = None
            self.pending_mouth = None
            self.pending_fish_idx = None
            self.status.showMessage(
                "ADD INSTANCE: click on a view to place MOUTH.", 0
            )
        else:
            self.cancel_add()

    def cancel_add(self):
        self.add_mode = None
        self.pending_view = None
        self.pending_mouth = None
        self.pending_fish_idx = None
        self.pending_node = None
        if self.add_btn.isChecked():
            self.add_btn.blockSignals(True)
            self.add_btn.setChecked(False)
            self.add_btn.blockSignals(False)
        self._update_status()

    def _missing_nodes_for(self, view: str, fish_idx: int) -> List[str]:
        """Nodes this fish has no position for in this view, in skeleton order."""
        if self.cur_group is None or fish_idx >= len(self.cur_group.fish):
            return []
        fk = self.cur_group.fish[fish_idx]
        return [n for n in NODE_NAMES if fk.node(n).get(view) is None]

    def _begin_place_node(self, view: str, fish_idx: int, node: str):
        """Arm a one-shot placement of a single keypoint.

        The seed leaves an interior node unplaced wherever it had no mouth or
        no tail to interpolate between — 112 of the 1,251 instances in the
        pectoral seed. Those fish already exist and already have a keypoint,
        so the two-click add flow is the wrong tool: it would create a second,
        duplicate fish. This mode instead writes into the fish the user
        right-clicked.
        """
        self.pending_node = (int(fish_idx), view, node)
        self.add_mode = "place_node"
        self.pending_view = view
        self.status.showMessage(
            f"PLACE {node.upper()}: click in {view} to position it for "
            f"ID_{fish_idx + 1} (Esc to cancel).",
            0,
        )

    def _place_single_node(self, view: str, x: float, y: float):
        if self.cur_group is None or self.pending_node is None:
            self.cancel_add()
            return
        fish_idx, target_view, node = self.pending_node
        if view != target_view:
            self.status.showMessage(
                f"{node} must go in {target_view} — that is the view it is "
                f"missing from. Click there, or Esc to cancel.",
                4000,
            )
            return
        if fish_idx >= len(self.cur_group.fish):
            self.cancel_add()
            return
        self._push_undo(f"place {node}")
        fk = self.cur_group.fish[fish_idx]
        fk.node(node)[view] = (float(x), float(y))
        fk.node_visible(node)[view] = True
        self.pending_node = None
        self.add_mode = None
        self.pending_view = None
        self._draw_keypoints()
        self._update_status()
        self.status.showMessage(
            f"Placed {node} for ID_{fish_idx + 1} in {view}.", 4000
        )

    def _place_mouth(self, view: str, x: float, y: float):
        self.pending_view = view
        self.pending_mouth = (x, y)
        self.add_mode = "place_tail"
        self.status.showMessage(
            f"Mouth placed in {view}. Click in the SAME view to place TAIL "
            f"(or Esc to cancel).",
            0,
        )
        self._draw_keypoints()  # show the in-progress mouth marker

    def _place_tail(self, view: str, x: float, y: float):
        if view != self.pending_view:
            self.status.showMessage(
                f"Tail must be in the same view as mouth ({self.pending_view}). "
                "Click again or Esc to cancel.",
                4000,
            )
            return
        mouth = self.pending_mouth
        tail = (x, y)

        # Candidates = fish that have annotations in some other view AND
        # don't yet have an annotation in `view`. Already-claimed IDs in
        # this view are filtered out so we never offer a duplicate match.
        candidates = self._unassigned_fish_for_view(view)

        fish_idx: Optional[int] = None
        decision_msg: str = ""

        if len(candidates) == 1:
            # Definitive: there's only one fish this could plausibly be.
            fish_idx = candidates[0][0]
            decision_msg = f"auto-assigned ID_{fish_idx + 1} (only candidate left)"
        elif len(candidates) >= 2:
            # Try calibration auto-match restricted to the unassigned set.
            candidate_idxs = [c[0] for c in candidates]
            cal_match = self._suggest_fish_id(
                view, mouth, tail, restrict_to=candidate_idxs
            )
            if cal_match is not None:
                fish_idx = cal_match
                decision_msg = f"auto-assigned ID_{fish_idx + 1} (calibration match)"
            else:
                picked = self._ask_user_for_id(candidates, view)
                if picked == "cancel":
                    self.add_mode = "place_mouth"
                    self.pending_view = None
                    self.pending_mouth = None
                    self._draw_keypoints()
                    self.status.showMessage("Cancelled — pending mouth dropped.", 3000)
                    return
                fish_idx = picked  # int or None (None = new fish)
                decision_msg = (
                    f"user picked ID_{fish_idx + 1}"
                    if fish_idx is not None else "user picked New fish"
                )
        # candidates is empty -> first instance for this view in this group;
        # we'll fall through to "new fish" below.

        self._push_undo(f"add instance in {view}")
        if fish_idx is None:
            fish_idx = len(self.cur_group.fish)
            self.cur_group.fish.append(FishKeypoints(fish_id=fish_idx))
            decision_msg = decision_msg or f"new fish ID_{fish_idx + 1}"
        else:
            while fish_idx >= len(self.cur_group.fish):
                self.cur_group.fish.append(
                    FishKeypoints(fish_id=len(self.cur_group.fish))
                )

        fk = self.cur_group.fish[fish_idx]
        fk.node(MOUTH)[view] = mouth
        fk.node_visible(MOUTH)[view] = True
        fk.node(TAIL)[view] = tail
        fk.node_visible(TAIL)[view] = True
        # Seed every interior node along the axis just committed, by the same
        # rule the seed package used. The annotator then drags them; starting
        # from the same prior as the seeded instances keeps a hand-added fish
        # from being distinguishable in the training data by its origin.
        seeded = []
        for node in interior_nodes():
            xy = seed_interior(mouth, tail)
            if xy is None:
                continue
            fk.node(node)[view] = xy
            fk.node_visible(node)[view] = True
            seeded.append(node)
        suffix = (
            f" {'/'.join(seeded)} seeded at t={INTERIOR_SEED_T} — drag to correct."
            if seeded else ""
        )
        self.status.showMessage(
            f"Instance placed in {view}: {decision_msg}.{suffix}", 6000
        )
        # Reset state machine but stay in add mode for next instance.
        self.add_mode = "place_mouth"
        self.pending_view = None
        self.pending_mouth = None
        self._draw_keypoints()
        self._update_status()

    def _unassigned_fish_for_view(self, view: str) -> List[Tuple[int, str]]:
        """Return ``(fish_idx, hint_text)`` for each fish that:
        - has at least one keypoint in some view other than ``view``, AND
        - does NOT yet have any keypoint in ``view``.

        These are the IDs the next instance in ``view`` could plausibly
        merge with. Already-claimed IDs in ``view`` are excluded so we never
        offer a duplicate.
        """
        out: List[Tuple[int, str]] = []
        for fish_idx, fk in enumerate(self.cur_group.fish):
            if fk.any_point_in_view(view):
                continue
            other_view_bits: List[str] = []
            for v in VIEWS:
                if v == view:
                    continue
                if fk.any_point_in_view(v):
                    other_view_bits.append(v.split("_")[0])
            if other_view_bits:
                out.append((fish_idx, "+".join(other_view_bits)))
        return out

    def _ask_user_for_id(
        self, candidates: List[Tuple[int, str]], view: str
    ):
        """Show a dialog with one button per existing fish + a "New" button +
        Cancel. Returns the selected fish_idx (int), ``None`` for new, or the
        sentinel string ``"cancel"`` if dismissed.
        """
        QtCore, QtGui, QtWidgets = _qt()
        dlg = QtWidgets.QDialog(self.window)
        dlg.setWindowTitle(f"Assign ID for new {view} instance")
        layout = QtWidgets.QVBoxLayout(dlg)
        layout.addWidget(QtWidgets.QLabel(
            "Calibration could not decide which fish this new instance is.\n"
            "Pick one. If unsure, any choice is fine: F re-pairs all three "
            "views afterwards."
        ))
        result: Dict[str, object] = {"value": "cancel"}
        for fish_idx, hint in candidates:
            color = self._color_for(fish_idx)
            btn = QtWidgets.QPushButton(f"ID_{fish_idx + 1}   (already has {hint})")
            btn.setStyleSheet(
                f"QPushButton {{ background-color: rgb({color[0]},{color[1]},{color[2]}); "
                f"color: white; font-weight: bold; padding: 6px 12px; }}"
            )
            def _pick(_checked=False, idx=fish_idx, r=result, d=dlg):
                r["value"] = idx
                d.accept()
            btn.clicked.connect(_pick)
            layout.addWidget(btn)
        new_btn = QtWidgets.QPushButton("New fish (next available ID)")
        def _new(_checked=False, r=result, d=dlg):
            r["value"] = None
            d.accept()
        new_btn.clicked.connect(_new)
        layout.addWidget(new_btn)
        cancel_btn = QtWidgets.QPushButton("Cancel — drop the pending instance")
        def _cancel(_checked=False, d=dlg):
            d.reject()
        cancel_btn.clicked.connect(_cancel)
        layout.addWidget(cancel_btn)
        if dlg.exec_() == QtWidgets.QDialog.Rejected:
            return "cancel"
        return result["value"]

    def _suggest_fish_id(
        self,
        view: str,
        mouth: Tuple[float, float],
        tail: Tuple[float, float],
        *,
        restrict_to: Optional[List[int]] = None,
    ) -> Optional[int]:
        """Rank existing fish for the new instance in ``view``. Uses
        whichever calibration scoring is available:

        - 2 other views populated -> predict our view via pairwise model and
          score by pixel distance (most reliable).
        - 1 other view populated  -> hypothesize new annotation belongs to
          this fish, predict the unobserved 3rd view via pairwise model,
          triangulate the full triplet, reproject through XYZ_to_imCoords,
          score by reprojection error on the 2 *observed* views.

        Threshold for accepting an auto-match is per-mode: 80 px for the
        2-view case, 60 px (sum of two views) for the 1-view case.
        """
        new_centroid = (
            (mouth[0] + tail[0]) / 2.0,
            (mouth[1] + tail[1]) / 2.0,
        )
        best_idx: Optional[int] = None
        best_err = float("inf")
        best_mode: Optional[str] = None
        candidate_iter = (
            restrict_to if restrict_to is not None
            else range(len(self.cur_group.fish))
        )
        for fish_idx in candidate_iter:
            if fish_idx >= len(self.cur_group.fish):
                continue
            fk = self.cur_group.fish[fish_idx]
            cents: Dict[str, Optional[Tuple[float, float]]] = {}
            for v in VIEWS:
                if v == view:
                    cents[v] = None
                else:
                    cents[v] = _instance_centroid(fk.mouth[v], fk.tail[v])
            other_views = [v for v in VIEWS if v != view and cents[v] is not None]

            if len(other_views) >= 2:
                # 2-other-views path.
                pred = predict_missing_view(self.cal, cents)
                pred_xy = pred[view]
                if pred_xy is None:
                    continue
                d = float(np.hypot(
                    pred_xy[0] - new_centroid[0], pred_xy[1] - new_centroid[1]
                ))
                mode = "calibration2"
            elif len(other_views) == 1:
                # 1-other-view path: synthesise the 3rd view, triangulate,
                # reproject, score by error on the 2 observed views.
                other = other_views[0]
                third = [v for v in VIEWS if v != view and v != other][0]
                hypo = {view: new_centroid, other: cents[other], third: None}
                pred = predict_missing_view(self.cal, hypo)
                third_xy = pred[third]
                if third_xy is None:
                    continue
                triplet = np.array(
                    [
                        list(new_centroid) if v == view
                        else (list(cents[other]) if v == other else list(third_xy))
                        for v in VIEWS
                    ],
                    dtype=float,
                )
                try:
                    xyz = self.cal.compute_XYZ_from_imageCoord_triplet(triplet)
                except Exception:
                    continue
                if (
                    not np.all(np.isfinite(xyz))
                    or np.any(xyz < -30) or np.any(xyz > 230)
                ):
                    continue
                try:
                    reproj = reproject_xyz(self.cal, xyz)
                except RuntimeError:
                    continue
                err_v = float(np.hypot(
                    new_centroid[0] - reproj[view][0],
                    new_centroid[1] - reproj[view][1],
                ))
                err_w = float(np.hypot(
                    cents[other][0] - reproj[other][0],
                    cents[other][1] - reproj[other][1],
                ))
                d = err_v + err_w
                mode = "calibration1"
            else:
                continue

            if d < best_err:
                best_err = d
                best_idx = fish_idx
                best_mode = mode

        if best_idx is None:
            return None
        threshold = 80.0 if best_mode == "calibration2" else 60.0
        if best_err <= threshold:
            return best_idx
        return None

    # -------------------- drawing --------------------

    def _color_for(self, fish_id: int):
        return FISH_COLORS.get(fish_id, FALLBACK_COLOR)

    def _draw_keypoints(self):
        for pane in self.panes.values():
            pane.clear_keypoints()
        if self.cur_group is None:
            return

        marker_radius = keypoint_radius(self.keypoint_size)
        halo_radius = marker_radius + 6.0

        # Pre-compute reprojection errors per fish/node for halo coloring.
        # Only when all 3 views are populated.
        errors_by_fnv: Dict[Tuple[int, str, str], float] = {}
        for fish_idx, fk in enumerate(self.cur_group.fish):
            for node in NODE_NAMES:
                kp_dict = fk.node(node)
                if not all(kp_dict[v] is not None for v in VIEWS):
                    continue
                pts = {v: kp_dict[v] for v in VIEWS}
                xyz = triangulate_xyz(self.cal, pts)
                if not np.all(np.isfinite(xyz)):
                    continue
                try:
                    reproj = reproject_xyz(self.cal, xyz)
                except RuntimeError:
                    continue
                for v in VIEWS:
                    err = float(np.hypot(
                        pts[v][0] - reproj[v][0], pts[v][1] - reproj[v][1]
                    ))
                    errors_by_fnv[(fish_idx, node, v)] = err

        for view, pane in self.panes.items():
            for fish_idx, fk in enumerate(self.cur_group.fish):
                if fish_idx in self._display_off:
                    # Switched off with 1-9 (display only): not drawn, so it
                    # cannot be clicked and the fish under it can.
                    continue
                color = self._color_for(fish_idx)
                m = fk.node(MOUTH).get(view)
                t = fk.node(TAIL).get(view)

                # Halos go behind the keypoints (lower z).
                for node in NODE_NAMES:
                    xy = fk.node(node).get(view)
                    err = errors_by_fnv.get((fish_idx, node, view))
                    if err is not None and xy is not None:
                        pane.add_halo(
                            xy[0], xy[1],
                            color_rgb=_error_color(err),
                            radius=halo_radius,
                        )

                if m is not None and t is not None:
                    # Arrow tail -> mouth: a mouth/tail flip reverses it, so
                    # swaps jump out at close-contact crossings. Drawn before
                    # the markers so it never covers one.
                    pane.add_arrow(t, m, color_rgb=color, width=1.5)

                for node in NODE_NAMES:
                    xy = fk.node(node).get(view)
                    if xy is None:
                        continue
                    visible = fk.node_visible(node).get(view, True)
                    # Marker vocabulary, chosen so the three nodes stay
                    # distinguishable at a glance and the hidden/visible state
                    # never collides between them:
                    #   mouth    solid  -> hollow when hidden (as before)
                    #   tail     hollow -> solid  when hidden (as before)
                    #   interior small, half-filled; hidden drops the fill
                    # The mouth/tail conventions are deliberately unchanged so
                    # existing muscle memory still reads correctly.
                    if node == MOUTH:
                        radius, alpha = marker_radius, (110 if visible else 0)
                        label = f"ID_{fish_idx + 1}" + ("" if visible else " (hidden)")
                    elif node == TAIL:
                        radius, alpha = marker_radius, (0 if visible else 110)
                        label = None if visible else "(hidden)"
                    else:
                        radius = max(3.0, marker_radius * 0.7)
                        alpha = 60 if visible else 0
                        label = node if visible else f"{node} (hidden)"
                    pane.add_draggable_keypoint(
                        xy[0], xy[1],
                        color_rgb=color, radius=radius,
                        fill_alpha=alpha,
                        view_name=view, fish_idx=fish_idx, node=node,
                        on_moved=self._on_keypoint_moved,
                        on_release=self._on_keypoint_drag_release,
                        on_delete=self._on_keypoint_delete,
                        on_toggle_visible=self._on_keypoint_toggle_visible,
                        on_request_swap=self._on_keypoint_request_swap,
                        on_request_swap_view=self._on_keypoint_request_swap_view,
                        on_place_node=self._begin_place_node,
                        missing_nodes=self._missing_nodes_for,
                        label=label,
                    )
            # Pending mouth marker if mid-add.
            if (
                self.add_mode == "place_tail"
                and self.pending_view == view
                and self.pending_mouth is not None
            ):
                pane.add_keypoint(
                    self.pending_mouth[0], self.pending_mouth[1],
                    color_rgb=(255, 255, 255),
                    radius=marker_radius + 2.0,
                    filled=False,
                    label="(pending)",
                )
        if self._space_peek:
            self._apply_marker_visibility()

    def _on_keypoint_moved(self, view: str, fish_idx: int, node: str, x: float, y: float):
        """Called continuously while the user drags an existing keypoint.
        We only update the FrameGroup's data + status bar; we do NOT redraw
        (re-creating the items would break the in-flight drag).
        """
        if self.cur_group is None or fish_idx >= len(self.cur_group.fish):
            return
        if not self._drag_undo_taken:
            # The first move of a drag still sees the old position.
            self._push_undo(f"move {node}")
            self._drag_undo_taken = True
        fk = self.cur_group.fish[fish_idx]
        fk.node(node)[view] = (float(x), float(y))
        self._update_status()

    def _on_keypoint_drag_release(self, view: str, fish_idx: int, node: str):
        """Called once after a drag ends. Full redraw so error halos refresh."""
        self._drag_undo_taken = False
        self._draw_keypoints()

    # -------------------- undo --------------------

    def _push_undo(self, what: str) -> None:
        """Record the current group's fish before an edit, for Ctrl+Z."""
        if self.cur_group is None:
            return
        key = (self.cur_group.experiment, self.cur_group.frame_idx)
        stack = self._undo.setdefault(key, [])
        stack.append((what, copy.deepcopy(self.cur_group.fish)))
        del stack[:-UNDO_DEPTH]

    def undo(self) -> None:
        """Ctrl+Z: restore this moment as it was before its last edit."""
        if self.cur_group is None:
            return
        self.cancel_add()
        key = (self.cur_group.experiment, self.cur_group.frame_idx)
        stack = self._undo.get(key)
        if not stack:
            self.status.showMessage("Nothing to undo on this moment.", 3000)
            return
        what, fish = stack.pop()
        self.cur_group.fish = fish
        self._draw_keypoints()
        self._update_status()
        self.status.showMessage(
            f"Undid: {what}. ({len(stack)} more step(s) on this moment.)", 5000
        )

    # -------------------- ID swaps --------------------

    def _ask_which_fish(self, title: str, prompt: str, candidates, *, new_label=None):
        """Dialog with one coloured button per ``(fish_idx, hint)``, an
        optional "new ID" button, and Cancel. Returns the chosen index, the
        string ``"new"``, or ``None`` when cancelled."""
        QtCore, QtGui, QtWidgets = _qt()
        dlg = QtWidgets.QDialog(self.window)
        dlg.setWindowTitle(title)
        layout = QtWidgets.QVBoxLayout(dlg)
        layout.addWidget(QtWidgets.QLabel(prompt))
        result: Dict[str, object] = {"value": None}
        for other_idx, hint in candidates:
            color = self._color_for(other_idx)
            btn = QtWidgets.QPushButton(f"ID_{other_idx + 1}  {hint}")
            btn.setStyleSheet(
                f"QPushButton {{ background-color: rgb({color[0]},{color[1]},{color[2]}); "
                f"color: white; font-weight: bold; padding: 6px 12px; }}"
            )
            def _pick(_checked=False, idx=other_idx, r=result, d=dlg):
                r["value"] = idx
                d.accept()
            btn.clicked.connect(_pick)
            layout.addWidget(btn)
        if new_label:
            new_btn = QtWidgets.QPushButton(new_label)
            def _new(_checked=False, r=result, d=dlg):
                r["value"] = "new"
                d.accept()
            new_btn.clicked.connect(_new)
            layout.addWidget(new_btn)
        cancel = QtWidgets.QPushButton("Cancel")
        cancel.clicked.connect(dlg.reject)
        layout.addWidget(cancel)
        if dlg.exec_() != QtWidgets.QDialog.Accepted:
            return None
        return result["value"]

    def _on_keypoint_request_swap(self, view: str, fish_idx: int):
        """Swap two fish IDs in all three views."""
        if self.cur_group is None:
            return
        candidates = []
        for i, fk in enumerate(self.cur_group.fish):
            if i == fish_idx:
                continue
            n_views = sum(1 for v in VIEWS if fk.any_point_in_view(v))
            candidates.append((i, f"({n_views}/3 views)" if n_views else "(empty slot)"))
        if not candidates:
            self.status.showMessage("No other fish to swap with.", 3000)
            return
        candidates.sort(key=lambda c: (c[1] == "(empty slot)", c[0]))
        other = self._ask_which_fish(
            f"Swap ID_{fish_idx + 1} with…",
            f"Swap <b>ID_{fish_idx + 1}</b> ↔ which fish? (applies to all 3 views)",
            candidates,
        )
        if other is None:
            return
        self._push_undo(f"swap ID_{fish_idx + 1} and ID_{other + 1} in all views")
        a = self.cur_group.fish[fish_idx]
        b = self.cur_group.fish[other]
        # Swapping the whole per-node stores covers every node at once.
        a.pos, b.pos = b.pos, a.pos
        a.vis, b.vis = b.vis, a.vis
        self._draw_keypoints()
        self._update_status()
        self.status.showMessage(
            f"Swapped ID_{fish_idx + 1} ↔ ID_{other + 1} across all views.",
            5000,
        )

    def _on_keypoint_request_swap_view(self, view: str, fish_idx: int):
        """Swap two fish IDs in one view only, leaving the other views alone.

        This is the fix for a single view that F (or the seed) paired with the
        wrong fish. Swapping with a fish that has no instance in this view
        moves this instance to it; "New ID" moves it to a fish of its own.
        """
        if self.cur_group is None or fish_idx >= len(self.cur_group.fish):
            return
        candidates = []
        for i, fk in enumerate(self.cur_group.fish):
            if i == fish_idx:
                continue
            here = fk.any_point_in_view(view)
            elsewhere = [v.split("_")[0] for v in VIEWS if v != view and fk.any_point_in_view(v)]
            hint = ("has an instance here" if here else "no instance here: moves it") + (
                f"; also in {'+'.join(elsewhere)}" if elsewhere else ""
            )
            candidates.append((i, f"({hint})"))
        other = self._ask_which_fish(
            f"Swap ID_{fish_idx + 1} in {view} only",
            f"In <b>{view}</b> only, swap <b>ID_{fish_idx + 1}</b> ↔ which fish?<br>"
            "The other two views keep their IDs.",
            candidates,
            new_label="New ID (give this instance a fish of its own)",
        )
        if other is None:
            return
        self._push_undo(f"swap ID_{fish_idx + 1} in {view}")
        if other == "new":
            other = len(self.cur_group.fish)
            self.cur_group.fish.append(FishKeypoints(fish_id=other))
        a = self.cur_group.fish[fish_idx]
        b = self.cur_group.fish[other]
        for node in set(a.pos) | set(b.pos) | set(NODE_NAMES):
            pa, pb = a.node(node), b.node(node)
            pa[view], pb[view] = pb.get(view), pa.get(view)
            va, vb = a.node_visible(node), b.node_visible(node)
            va[view], vb[view] = vb.get(view, True), va.get(view, True)
        self._draw_keypoints()
        self._update_status()
        self.status.showMessage(
            f"Swapped ID_{fish_idx + 1} ↔ ID_{other + 1} in {view} only.", 5000
        )

    def _on_keypoint_toggle_visible(self, view: str, fish_idx: int, node: str):
        """Flip the visibility flag for a single (fish, view, node)."""
        if self.cur_group is None or fish_idx >= len(self.cur_group.fish):
            return
        self._push_undo(f"hidden/visible on {node}")
        fk = self.cur_group.fish[fish_idx]
        vis_dict = fk.node_visible(node)
        vis_dict[view] = not vis_dict.get(view, True)
        new_state = "hidden" if not vis_dict[view] else "visible"
        self._draw_keypoints()
        self.status.showMessage(
            f"ID_{fish_idx + 1} {node} in {view} marked as {new_state}.", 4000
        )

    def _on_keypoint_delete(self, view: str, fish_idx: int, node: Optional[str], scope: str):
        """Right-click delete from a keypoint context menu.

        scope:
            "keypoint" - drop only this view's ``node``.
            "instance" - drop every node in this view.
            "fish"     - drop the fish entirely (all 3 views).
        """
        if self.cur_group is None or fish_idx >= len(self.cur_group.fish):
            return
        if scope not in ("keypoint", "instance", "fish") or (
            scope == "keypoint" and node not in NODE_NAMES
        ):
            return
        self._push_undo(f"delete ({scope})")
        fk = self.cur_group.fish[fish_idx]
        if scope == "keypoint":
            fk.node(node)[view] = None
            msg = f"Deleted ID_{fish_idx + 1} {node} in {view}."
        elif scope == "instance":
            for n in NODE_NAMES:
                fk.node(n)[view] = None
            msg = f"Deleted ID_{fish_idx + 1} instance in {view}."
        else:
            for n in NODE_NAMES:
                for v in VIEWS:
                    fk.node(n)[v] = None
            msg = f"Deleted ID_{fish_idx + 1} from all views."
        self._draw_keypoints()
        self._update_status()
        self.status.showMessage(msg + "  (Ctrl+Z undoes it.)", 4000)

    # -------------------- fill / errors --------------------

    def fill_missing_views(self):
        """F: pair every instance across the three views, then propose the
        views each fish still lacks.

        The pairing is joint over all three views (see
        :func:`match_fish_across_views`). The current pairing is kept when the
        calibration does not clearly prefer another, so a pairing fixed by
        hand survives a later F; F only ever moves instances between fish and
        adds proposed points, never removes one. ``Ctrl+Z`` undoes it.
        """
        if self.cur_group is None:
            self.status.showMessage("F: no group loaded.", 3000)
            return
        fish = self.cur_group.fish
        before = instances_per_view(fish)
        if not any(before.values()):
            self.status.showMessage("F: no annotations yet.", 3000)
            return
        try:
            result = match_fish_across_views(self.cal, fish)
        except ValueError as exc:
            self.status.showMessage(f"F: {exc}", 8000)
            return

        keep = result.current_cost <= result.best_cost + MATCH_KEEP_MARGIN_MM2
        if keep:
            new_fish = [copy.deepcopy(fk) for fk in fish]
        else:
            new_fish = rebuild_fish_from_rows(fish, result.rows)
        if instances_per_view(new_fish) != before:
            # Cannot happen by construction; refuse rather than lose a label.
            self.status.showMessage(
                "F: refused - the re-pairing would change the number of "
                f"instances per view ({before} -> {instances_per_view(new_fish)}). "
                "Nothing was changed; please report this moment.",
                0,
            )
            return
        n_filled = fill_from_other_views(self.cal, new_fish)
        if keep and n_filled == 0:
            pairing = "pairing unchanged"
        else:
            self._push_undo("F")
            pairing = "kept the current pairing" if keep else "re-paired the fish"
            self.cur_group.fish = new_fish
        # Only a moment where every fish has all three views is worth a
        # warning: in a partial one, a fish seen once can join several others
        # about equally well, which is true about half the raw seeds and would
        # train the labeller to ignore the message.
        complete = all(
            all(slot is not None for slot in row.values()) for row in result.rows
        )
        ambiguous = (
            complete
            and result.runner_up_cost is not None
            and result.runner_up_cost - result.best_cost < MATCH_AMBIGUOUS_MM2
        )
        self._draw_keypoints()
        self._update_status()
        n_fish = sum(1 for fk in new_fish if any(fk.any_point_in_view(v) for v in VIEWS))
        msg = (
            f"F: {pairing} ({n_fish} fish; fit {result.best_cost:.0f} mm^2"
            + (f", next best {result.runner_up_cost:.0f}" if result.runner_up_cost is not None else "")
            + f"); proposed {n_filled} point(s)."
        )
        if ambiguous:
            msg += (
                "  CHECK THE IDs: another pairing fits almost as well. If one "
                "view is wrong, Ctrl + right-click -> Swap ID in this view only."
            )
        self.status.showMessage(msg, 15000 if ambiguous else 7000)

    def _update_status(self):
        if self.cur_group is None:
            return
        bits = []
        bits.append("zoom=" + "/".join(
            f"{self._pane_view_state(v)[2]:.2f}" for v in VIEWS if v in self.panes
        ) + "x")
        if self._display_off:
            bits.append("hidden: " + ",".join(
                f"ID_{i + 1}" for i in sorted(self._display_off)))
        for fish_idx, fk in enumerate(self.cur_group.fish):
            for node in NODE_NAMES:
                kp = fk.node(node)
                full = [v for v in VIEWS if kp[v] is not None]
                if len(full) == 3:
                    pts = {v: kp[v] for v in VIEWS}
                    xyz = triangulate_xyz(self.cal, pts)
                    if np.all(np.isfinite(xyz)):
                        try:
                            reproj = reproject_xyz(self.cal, xyz)
                            errs = {
                                v: float(np.hypot(
                                    pts[v][0] - reproj[v][0],
                                    pts[v][1] - reproj[v][1],
                                )) for v in VIEWS
                            }
                            err_str = "/".join(f"{errs[v]:.1f}" for v in VIEWS)
                            bits.append(
                                f"f{fish_idx + 1}.{node} err={err_str}px"
                            )
                        except RuntimeError:
                            pass
        if self.add_mode == "place_mouth":
            bits.append("[ADD: click MOUTH]")
        elif self.add_mode == "place_tail":
            bits.append(f"[ADD: click TAIL in {self.pending_view}]")
        elif self.add_mode == "place_node" and self.pending_node is not None:
            fish_idx, target_view, node = self.pending_node
            bits.append(
                f"[PLACE {node.upper()} for ID_{fish_idx + 1} in {target_view}]"
            )
        self.status.showMessage("  |  ".join(bits))

    # -------------------- save --------------------

    def save(self):
        """Quick save — references the seed's existing embedded frames.

        Finishes in seconds. The saved pkg.slp is *not* portable on its
        own: it references video objects from the seed pkg.slp, so a
        colleague would still need that seed file (and matching frames)
        to open it. Use :meth:`save_full` to write a self-contained copy.
        """
        self._safe_save("quick", self.out_path, embed=False)

    def save_full(self):
        """Full save — re-embed every user-labeled frame so the file is
        portable on its own. Slower (re-reads frames from sources) but the
        output can be copied to another machine without depending on the
        seed pkg.slp or the original video files.

        Output path is the quick-save path with ``_full`` appended, so the
        quick-save file isn't clobbered.
        """
        full_path = full_save_path(self.out_path)
        # ``embed="user"`` only embeds frames of LFs that have at least
        # one Instance; with the expanded seed many of our LFs are
        # placeholder-empty for missing-view slots the user hasn't
        # touched yet, and "user" leaves them unembedded — that breaks
        # portability. ``embed="all"`` embeds every LF's frame so the
        # output is fully self-contained.
        self._safe_save("full", full_path, embed="all")

    def _safe_save(self, label: str, out_path: Path, *, embed):
        """Run :meth:`_do_save` with a try/except that:
        - Surfaces a short error in the status bar.
        - Writes the full traceback to ``<out_path.parent>/save_error.log``
          so the user can paste it back when something goes wrong.
        """
        try:
            self._do_save(out_path=out_path, embed=embed)
        except Exception as exc:  # noqa: BLE001
            import traceback
            tb = traceback.format_exc()
            print(tb)
            log_path = out_path.parent / "save_error.log"
            try:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                with log_path.open("w", encoding="utf-8") as fh:
                    fh.write(f"Save ({label}) failed for {out_path}\n\n")
                    fh.write(tb)
            except Exception:
                log_path = None
            extra = f"  See {log_path}" if log_path else ""
            self.status.showMessage(
                f"Save ({label}) FAILED: {exc!s}.{extra}", 30000
            )

    def _do_save(self, *, out_path: Path, embed):
        import sleap_io as sio

        # Make sure the in-memory current group is in the edit cache too.
        if self.cur_group is not None:
            key = (self.cur_group.experiment, self.cur_group.frame_idx)
            self._edited_groups[key] = self.cur_group

        skel = self.labels.skeletons[0]

        # Map source-video path -> Video object so we can dedupe and reuse
        # video objects across LFs. Use the *source* path (the Z:\ video
        # behind the embedded frames), since the embedded-package path is
        # identical for all 75 videos in the seed.
        video_by_src: Dict[str, "sio.Video"] = {}
        for v in self.labels.videos:
            src = _video_source_path(v) or str(v.filename)
            video_by_src.setdefault(src, v)

        def _resolve_video(view: str, exp: str, src_lf):
            """Return a Video object for (exp, view), reusing existing ones."""
            if src_lf is not None and src_lf.video is not None:
                src = _video_source_path(src_lf.video)
                if src:
                    return video_by_src.setdefault(src, src_lf.video)
                return src_lf.video
            # No source LF: fall back to medaka_data_dir's video file.
            on_disk = (
                self.medaka_data_dir / exp / view / VIEW_TO_VIDEO[view]
            )
            cached = video_by_src.get(str(on_disk))
            if cached is not None:
                return cached
            try:
                vid = sio.load_video(str(on_disk))
                video_by_src[str(on_disk)] = vid
                return vid
            except Exception:
                return None

        # Index original LFs so we can drop only the ones the user actually
        # touched and keep everything else as-is.
        lf_index: Dict[Tuple[str, int, str], "sio.LabeledFrame"] = {}
        for lf in self.labels.labeled_frames:
            src_path = _video_source_path(lf.video)
            view = classify_view(src_path)
            exp = experiment_from_video(src_path)
            if view is None or exp is None:
                continue
            lf_index[(exp, int(lf.frame_idx), view)] = lf

        replaced_keys: set[Tuple[str, int, str]] = set()
        new_lfs: List["sio.LabeledFrame"] = []

        # Iterate *all* edited groups, not just the current one.
        for (exp, frame_idx), grp in self._edited_groups.items():
            for view in VIEWS:
                src_lf = grp.src_lfs.get(view)
                target_video = _resolve_video(view, exp, src_lf)
                if target_video is None:
                    continue
                instances = []
                # Rows must follow the *skeleton's* node order, not
                # NODE_NAMES', in case a resumed session adopted a different
                # order: from_numpy assigns by position, so a mismatch here
                # would relabel every point without any error being raised.
                skeleton_nodes = [n.name for n in skel.nodes]
                for fk in grp.fish:
                    if not fk.any_point_in_view(view):
                        continue
                    rows = []
                    for node in skeleton_nodes:
                        xy = fk.node(node).get(view)
                        visible = (
                            bool(fk.node_visible(node).get(view, True))
                            if xy is not None else False
                        )
                        rows.append([
                            xy[0] if xy is not None else np.nan,
                            xy[1] if xy is not None else np.nan,
                            1.0 if visible else 0.0,
                        ])
                    pts = np.array(rows, dtype=float)
                    instances.append(
                        sio.Instance.from_numpy(points_data=pts, skeleton=skel)
                    )
                if not instances:
                    # User removed every fish from this view of this group;
                    # mark it replaced (with no LF) so the original is dropped.
                    replaced_keys.add((exp, frame_idx, view))
                    continue
                new_lfs.append(
                    sio.LabeledFrame(
                        video=target_video,
                        frame_idx=frame_idx,
                        instances=instances,
                    )
                )
                replaced_keys.add((exp, frame_idx, view))

        kept_lfs = [
            lf for k, lf in lf_index.items() if k not in replaced_keys
        ]
        merged_lfs = kept_lfs + new_lfs
        suggestions = [
            sio.SuggestionFrame(video=lf.video, frame_idx=int(lf.frame_idx))
            for lf in merged_lfs
        ]
        # Collect *every* video object actually referenced by an LF in the
        # merged set. The earlier dedupe-by-source-path logic could drop a
        # second Video object that an LF still pointed at, leaving the
        # saved file with stale video indices that crash on reload.
        merged_videos = list(
            {id(lf.video): lf.video for lf in merged_lfs}.values()
        )
        merged = sio.Labels(
            skeletons=[skel],
            videos=merged_videos,
            labeled_frames=merged_lfs,
            suggestions=suggestions,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        QtWidgets_app = _qt()[2].QApplication.instance()
        kind = "full (embedded)" if embed else "quick (no embed)"
        self.status.showMessage(
            f"Saving {kind} -> {out_path} …", 0
        )
        if QtWidgets_app is not None:
            QtWidgets_app.processEvents()
        # The quick-save file is what auto-resume reads next launch, so an
        # overwrite here is unrecoverable if the new state is worse than the
        # old. Keep one generation. 1.7 MB against a review session is not a
        # trade worth thinking about: on 2026-08-10 a 543-moment quick save
        # was overwritten with seed-only content by the autosave, two minutes
        # after a failed resume.
        if not embed and out_path.exists():
            backup = out_path.with_suffix(out_path.suffix + '.prev')
            try:
                shutil.copy2(out_path, backup)
            except OSError as exc:  # noqa: BLE001
                print(f'  WARNING: could not back up {out_path} -> {backup}: {exc}')
        # A quick save references each frame's source video instead of the
        # seed's embedded copy: sleap-io 0.7 would otherwise renumber the
        # embedded videos and key frames to the wrong experiment.
        sio.save_slp(
            merged if embed else _reference_source_videos(merged),
            str(out_path), embed=embed,
        )
        self.status.showMessage(
            f"Saved {kind}: {len(merged_lfs)} LFs "
            f"({len(self._edited_groups)} edited groups) -> {out_path}",
            10000,
        )


def _reference_source_videos(labels):
    """The same labels, with every embedded seed video replaced by its
    source video, for a non-embedded (quick) save.

    sleap-io 0.7 writes each labelled frame's video number from the embedded
    dataset name it was read from (``"video15/video"`` -> 15) but writes the
    video list in the order of ``labels.videos``. The quick save orders that
    list by first use, and visited moments go last, so once every moment of
    one experiment has been visited the two numberings disagree and every
    frame is saved under another experiment's video (resume then shows the
    seed again plus moments with grey images). Referencing the source videos
    -- what a non-embedded save stores anyway -- leaves sleap-io nothing to
    renumber. The instances themselves are untouched.
    """
    import sleap_io as sio

    swap = {}
    for v in labels.videos:
        src = getattr(v, "source_video", None)
        swap[id(v)] = src if src is not None else v

    def vid(v):
        return swap.get(id(v), v)

    lfs = [
        sio.LabeledFrame(video=vid(lf.video), frame_idx=lf.frame_idx,
                         instances=list(lf.instances))
        for lf in labels.labeled_frames
    ]
    sugg = [sio.SuggestionFrame(video=vid(s.video), frame_idx=s.frame_idx)
            for s in labels.suggestions]
    used = {id(lf.video) for lf in lfs} | {id(s.video) for s in sugg}
    videos = [
        v for v in {id(v): v for v in [vid(v) for v in labels.videos]
                    + [lf.video for lf in lfs]}.values()
        if id(v) in used
    ]
    return sio.Labels(skeletons=labels.skeletons, videos=videos,
                      labeled_frames=lfs, suggestions=sugg,
                      tracks=labels.tracks, provenance=dict(labels.provenance))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="input", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--paths-config", default=None)
    ap.add_argument("--medaka-data-dir", default=None)
    ap.add_argument("--calibration-model-dir", default=None)
    ap.add_argument(
        "--calibration-backend",
        choices=("auto", "refractive", "polynomial"),
        default="auto",
        help=(
            "Calibration geometry. 'auto' prefers a complete refractive JSON "
            "bundle and otherwise uses the historical polynomial joblibs."
        ),
    )
    ap.add_argument("--min-views", type=int, default=1)
    ap.add_argument(
        "--resume", type=Path, default=None,
        help=(
            "pkg.slp to merge on top of the seed at startup so you "
            "continue from a previous session. Defaults to ``--out`` "
            "when that file already exists. Pass ``--no-resume`` to "
            "ignore an existing --out file."
        ),
    )
    ap.add_argument(
        "--no-resume", action="store_true",
        help="Don't auto-resume from --out even if it exists.",
    )
    args = ap.parse_args(argv)

    local = load_local_paths(args.paths_config)
    medaka_data_dir = choose_path(
        args.medaka_data_dir, local.medaka_data_dir if local else None
    )
    calib_dir = choose_path(
        args.calibration_model_dir, local.calibration_model_dir if local else None
    )
    if medaka_data_dir is None:
        ap.error("medaka_data_dir is required.")
    if calib_dir is None:
        ap.error("calibration_model_dir is required.")

    import sleap_io as sio

    print(f"Loading {args.input} ...")
    labels = sio.load_slp(str(args.input))
    print(f"  {len(labels.labeled_frames)} LFs, {len(labels.videos)} videos.")

    # Adopt the seed's skeleton before anything builds a FishKeypoints. The
    # node list drives the data model, the drawing, the add flow and the save
    # path, so it has to be settled first — and it is read from the file
    # rather than assumed, so a 2-node seed still opens exactly as before.
    if labels.skeletons:
        set_node_names([n.name for n in labels.skeletons[0].nodes])
    print(f"  skeleton: {' -> '.join(NODE_NAMES)}"
          + (f"   (interior, auto-seeded at t={INTERIOR_SEED_T}: "
             f"{', '.join(interior_nodes())})" if interior_nodes() else ""))

    # Auto-resume: if --out already exists (from a previous quick save),
    # overlay its LFs onto the seed so the user picks up where they left off.
    resume_path: Optional[Path] = args.resume
    if resume_path is None and not args.no_resume and args.out.exists():
        resume_path = args.out
    if resume_path is not None and resume_path.exists():
        print(f"Resuming from {resume_path} (overlaying onto seed)...")
        try:
            resume = sio.load_slp(str(resume_path))
            labels = _merge_resume_labels(labels, resume)
            print(f"  merged: {len(labels.labeled_frames)} LFs after overlay.")
        except Exception as exc:  # noqa: BLE001
            # Do NOT continue with the seed. The autosave timer writes this
            # same path every two minutes, so carrying on would overwrite the
            # file that just failed to load — destroying whatever it held.
            # Losing a session to a warning printed on a console nobody reads
            # is exactly the failure this project keeps meeting.
            ap.error(
                f"failed to load the resume file:\n    {resume_path}\n"
                f"    {exc!s}\n\n"
                "Refusing to start. Continuing with the seed alone would let the\n"
                "periodic autosave overwrite this file with seed-only content\n"
                "within two minutes, and whatever it holds would be gone.\n\n"
                "Either point at a good save:   --resume <path>\n"
                "or start fresh, keeping this file:  move it aside, then --no-resume"
            )

    cal = Calibration(str(calib_dir), backend=args.calibration_backend)
    if not cal.capabilities.get("projection", False):
        ap.error("calibration must support 3D-to-2D projection for synced views.")
    if not cal.capabilities.get("two_view_triangulation", False):
        ap.error("calibration must support two-view triangulation for missing-view assistance.")
    print(
        f"  calibration: {cal.backend_name} backend; "
        f"score unit={cal.score_unit}; model={cal.model_folder}"
    )

    groups = build_groups(labels)
    keys = filter_groups(groups, min_views=args.min_views)
    print(f"  {len(keys)} groups (min_views={args.min_views}).")

    # Launch Qt.
    QtCore, QtGui, QtWidgets = _qt()
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)

    win = MultiviewWindow(
        labels=labels,
        cal=cal,
        group_keys=keys,
        groups_src=groups,
        medaka_data_dir=Path(medaka_data_dir),
        out_path=args.out,
    )
    win.window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
