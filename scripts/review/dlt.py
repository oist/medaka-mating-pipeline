"""Linear camera models fitted to a review package's own data, for drawing and for hand-placed nodes.

Each camera is a 3x4 projection (DLT) fitted by least squares to the package's 3D fish centroids
(``xyz``) and their projections into that camera (``proj2d``), in source-video pixels. On P_1_2 the
fit reproduces the projections with a median error of about 1 px (95th percentile about 3.5 px).

``triangulate`` turns clicks on one node in two or more cameras into a 3D point (linear least squares)
and reports the reprojection error of the result in each camera.
"""

from __future__ import annotations

import numpy as np

SAMPLE = 20000


def fit(xyz: np.ndarray, uv: np.ndarray, n: int = SAMPLE) -> np.ndarray:
    """3x4 projection fitted to 3D points ``xyz`` (..., 3) and their image points ``uv`` (..., 2)."""
    X, U = xyz.reshape(-1, 3), uv.reshape(-1, 2)
    ok = np.flatnonzero(np.isfinite(X).all(axis=1) & np.isfinite(U).all(axis=1))
    if len(ok) < 6:
        raise ValueError("too few points to fit a camera")
    idx = ok[np.linspace(0, len(ok) - 1, min(n, len(ok))).astype(int)]
    X, U = X[idx], U[idx]
    Xh = np.hstack([X, np.ones((len(X), 1))])
    zero = np.zeros_like(Xh)
    A = np.vstack([np.hstack([Xh, zero, -U[:, :1] * Xh]), np.hstack([zero, Xh, -U[:, 1:] * Xh])])
    return np.linalg.svd(A, full_matrices=False)[2][-1].reshape(3, 4)


def project(P: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Image points ``(n, 2)`` of 3D points ``(n, 3)``."""
    pts = np.atleast_2d(pts)
    h = np.hstack([pts, np.ones((len(pts), 1))]) @ P.T
    return h[:, :2] / h[:, 2:]


def triangulate(cams: list[np.ndarray], uv: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """3D point seen at ``uv[i]`` by camera ``cams[i]`` (at least two), and its reprojection error
    (pixels) in each of them."""
    keep = [i for i, q in enumerate(uv) if np.isfinite(np.asarray(q, float)).all()]
    cams, uv = [cams[i] for i in keep], [uv[i] for i in keep]
    if len(cams) < 2:
        raise ValueError("a point needs two cameras")
    rows = []
    for P, (u, v) in zip(cams, uv):
        rows += [u * P[2] - P[0], v * P[2] - P[1]]
    h = np.linalg.svd(np.asarray(rows))[2][-1]
    X = h[:3] / h[3]
    err = np.array([float(np.linalg.norm(project(P, X)[0] - np.asarray(q))) for P, q in zip(cams, uv)])
    return X, err
