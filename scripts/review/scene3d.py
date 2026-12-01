"""A small software 3D renderer for review GUIs: fish skeletons in the tank box, drawn with OpenCV.

``render_scene`` draws into a BGR image and returns the screen position of every fish, so a GUI can
pick a fish by clicking near it. ``Orbit`` holds the camera (azimuth, elevation, zoom) and turns mouse
drags and wheel steps into camera changes; it knows nothing about Qt.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

START_VIEW = (20.0, 40.0)        # azimuth, elevation (degrees)


@dataclass
class Orbit:
    az: float = START_VIEW[0]
    el: float = START_VIEW[1]
    zoom: float = 1.0
    _drag: tuple | None = field(default=None, repr=False)

    def press(self, x: float, y: float) -> None:
        self._drag = (x, y, self.az, self.el, False)

    def move(self, x: float, y: float) -> bool:
        """Rotate while dragging; ``True`` when the view changed."""
        if self._drag is None:
            return False
        x0, y0, az, el, moved = self._drag
        moved = moved or abs(x - x0) + abs(y - y0) > 4
        self._drag = (x0, y0, az, el, moved)
        self.az = az - (x - x0) * 0.4
        self.el = float(np.clip(el + (y - y0) * 0.4, -89, 89))
        return True

    def release(self) -> bool:
        """``True`` when the press was a click (no drag)."""
        moved = self._drag is not None and self._drag[4]
        self._drag = None
        return not moved

    def wheel(self, steps: float) -> None:
        self.zoom = float(np.clip(self.zoom * 1.15 ** steps, 1.0, 15.0))

    def reset(self) -> None:
        self.az, self.el = START_VIEW
        self.zoom = 1.0


def bounds(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Box drawn as the tank: 0.5-99.5 percentile of every finite position."""
    pts = np.asarray(xyz, float).reshape(-1, 3)
    ok = np.isfinite(pts).all(axis=1)
    if not ok.any():
        return np.zeros(3), np.full(3, 200.0)
    lo, hi = np.percentile(pts[ok], [0.5, 99.5], axis=0)
    return lo, hi


def project(pts: np.ndarray, centre: np.ndarray, scale: float, w: int, h: int, az: float, el: float) -> np.ndarray:
    a, e = np.radians(az), np.radians(el)
    d = np.asarray(pts, float) - centre
    x1 = d[..., 0] * np.cos(a) - d[..., 1] * np.sin(a)
    y1 = d[..., 0] * np.sin(a) + d[..., 1] * np.cos(a)
    return np.stack([w / 2 + scale * x1, h / 2 - scale * (d[..., 2] * np.cos(e) + y1 * np.sin(e))], axis=-1)


def _pt(q) -> tuple[int, int]:
    return int(round(float(q[0]))), int(round(float(q[1])))


def render_scene(w: int, h: int, orbit: Orbit, lo: np.ndarray, hi: np.ndarray, fish: list[dict],
                 links: list[tuple[int, int]] = (), footer: str = "") -> tuple[np.ndarray, list[tuple[int, np.ndarray]]]:
    """BGR image of the tank and the fish; returns it with ``[(fish index, screen xy)]``.

    Each ``fish`` dict: ``nodes`` (N, 3) mm (NaN = missing), ``edges``, ``head``, ``color`` (BGR),
    ``name``, optional ``trail`` (M, 3), ``ring`` (bool), ``dashed`` (bool: drawn thin, e.g. identity
    not verified there). ``links`` joins the centres of two fish with a line labelled by their distance.
    """
    w, h = max(1, int(w)), max(1, int(h))
    img = np.full((h, w, 3), 18, np.uint8)
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    centre0 = (lo + hi) / 2
    fit = np.ptp(project(corners, centre0, 1.0, 0, 0, orbit.az, orbit.el), axis=0)
    scale = 0.94 * orbit.zoom * min(w / max(1.0, fit[0]), h / max(1.0, fit[1]))
    centre = centre0
    here = [np.nanmean(f["nodes"], axis=0) for f in fish if np.isfinite(f["nodes"]).any()]
    if orbit.zoom > 1.0 and here:
        follow = min(1.0, orbit.zoom - 1.0)
        centre = (1 - follow) * centre0 + follow * np.nanmean(np.stack(here), axis=0)

    def proj(q):
        return project(q, centre, scale, w, h, orbit.az, orbit.el)

    for x in np.arange(np.ceil(lo[0] / 20) * 20, hi[0], 20):
        q = proj(np.array([[x, lo[1], lo[2]], [x, hi[1], lo[2]]]))
        cv2.line(img, _pt(q[0]), _pt(q[1]), (42, 42, 42), 1, cv2.LINE_AA)
    for y in np.arange(np.ceil(lo[1] / 20) * 20, hi[1], 20):
        q = proj(np.array([[lo[0], y, lo[2]], [hi[0], y, lo[2]]]))
        cv2.line(img, _pt(q[0]), _pt(q[1]), (42, 42, 42), 1, cv2.LINE_AA)
    q = proj(corners)
    for i in range(8):
        for j in range(i + 1, 8):
            if bin(i ^ j).count("1") == 1:
                cv2.line(img, _pt(q[i]), _pt(q[j]), (95, 95, 95), 1, cv2.LINE_AA)
    points: list[tuple[int, np.ndarray]] = []
    centres: dict[int, np.ndarray] = {}
    for k, f in enumerate(fish):
        color = tuple(int(c) for c in f["color"])
        dim = tuple(int(c * 0.55) for c in color)
        trail = f.get("trail")
        if trail is not None:
            ok = np.isfinite(trail).all(axis=1)
            if ok.sum() > 1:
                cv2.polylines(img, [proj(trail[ok]).round().astype(np.int32).reshape(-1, 1, 2)], False, dim, 1,
                              cv2.LINE_AA)
        nodes = np.asarray(f["nodes"], float)
        ok = np.isfinite(nodes).all(axis=1)
        if not ok.any():
            continue
        c3 = nodes[ok].mean(axis=0)
        centres[k] = c3
        drop = proj(np.array([c3, [c3[0], c3[1], lo[2]]]))
        cv2.line(img, _pt(drop[0]), _pt(drop[1]), (75, 75, 75), 1, cv2.LINE_AA)
        cv2.circle(img, _pt(drop[1]), 3, (100, 100, 100), -1, cv2.LINE_AA)
        qn = proj(nodes)
        width = 1 if f.get("dashed") else 3
        for a, b in f["edges"]:
            if ok[a] and ok[b]:
                cv2.line(img, _pt(qn[a]), _pt(qn[b]), color, width, cv2.LINE_AA)
        head = int(f["head"])
        for n in np.flatnonzero(ok):
            cv2.circle(img, _pt(qn[n]), 7 if n == head else 4, color, -1 if not f.get("dashed") else 1, cv2.LINE_AA)
        mid = qn[ok].mean(axis=0)
        points.append((k, mid))
        if f.get("ring"):
            cv2.circle(img, _pt(mid), 30, (0, 230, 255), 2, cv2.LINE_AA)
        anchor = qn[head] if ok[head] else qn[ok][0]
        org = (int(anchor[0]) + 10, int(anchor[1]) - 10)
        cv2.putText(img, f["name"], org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, f["name"], org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    for a, b in links:
        if a in centres and b in centres:
            qa, qb = proj(np.stack([centres[a], centres[b]]))
            cv2.line(img, _pt(qa), _pt(qb), (0, 230, 255), 1, cv2.LINE_AA)
            mid = (qa + qb) / 2
            text = f"{np.linalg.norm(centres[a] - centres[b]):.0f} mm"
            cv2.putText(img, text, _pt(mid), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, text, _pt(mid), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 230, 255), 1, cv2.LINE_AA)
    if footer:
        cv2.putText(img, footer, (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (130, 130, 130), 1, cv2.LINE_AA)
    return img, points
