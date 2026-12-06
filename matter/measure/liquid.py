"""Liquid fill level q = h / H inside a container (plan §4.1).

Inside the container mask: remove the stream mask and the region above the rim, take the upper
boundary of the liquid region per column, and use the median column height as surface height h.
The level is read as quantity only if the container is unchanged, tilt < tau_tilt, no immersed
object, roughly constant density; otherwise U^Q = 0.

`edge_surface_candidate` is the fallback *candidate* (horizontal edge inside the container) to be
validated on development videos if liquid segmentation fails (plan §4.6). It is not trusted by default.
"""
from __future__ import annotations
import numpy as np


def container_geometry(container: np.ndarray):
    """Top (rim) row, bottom row and principal-axis tilt (deg from vertical) of a container mask."""
    ys, xs = np.nonzero(container)
    if len(ys) < 20:
        return None
    top, bottom = ys.min(), ys.max()
    c = np.cov(np.stack([xs, ys]).astype(float))
    w, v = np.linalg.eigh(c)
    # tilt = angle from vertical of the principal axis that is closer to vertical, so that a wide upright
    # bowl (vertical minor axis) and a tall upright glass (vertical major axis) both read 0 deg.
    ang = [float(np.degrees(np.arctan2(abs(v[0, i]), abs(v[1, i])))) for i in range(2)]
    aniso = float(w.max() / max(w.min(), 1e-9))
    reliable = aniso >= 1.15          # near-isotropic masks have no well-defined axis
    tilt = min(ang) if reliable else 0.0
    return dict(top=int(top), bottom=int(bottom), height=int(bottom - top + 1), tilt=tilt,
                tilt_reliable=reliable, aniso=aniso)


def fill_level(container: np.ndarray, liquid: np.ndarray, stream: np.ndarray | None = None,
               tilt_max: float = 15.0, min_cols: int = 5):
    """Return dict(q, h, H, col_frac, valid, reason)."""
    g = container_geometry(container)
    if g is None:
        return dict(q=np.nan, h=np.nan, H=np.nan, col_frac=0.0, valid=False, reason="no_container")
    if g["tilt"] > tilt_max:
        return dict(q=np.nan, h=np.nan, H=g["height"], col_frac=0.0, valid=False, reason="tilted")
    liq = liquid & container
    if stream is not None:
        liq &= ~stream
    liq[: g["top"]] = False
    cols = np.where(container.any(0))[0]
    surf = []
    for x in cols:
        y = np.nonzero(liq[:, x])[0]
        if len(y):
            surf.append(y.min())
    col_frac = len(surf) / max(len(cols), 1)
    if len(surf) < min_cols:
        # empty container is a valid level of 0 if the container is clearly visible
        if liq.sum() == 0:
            return dict(q=0.0, h=0.0, H=g["height"], col_frac=0.0, valid=True, reason="empty")
        return dict(q=np.nan, h=np.nan, H=g["height"], col_frac=col_frac, valid=False, reason="few_columns")
    h = g["bottom"] - float(np.median(surf))
    return dict(q=float(np.clip(h / g["height"], 0, 1)), h=h, H=g["height"], col_frac=col_frac,
                valid=True, reason="ok")


def edge_surface_candidate(gray: np.ndarray, container: np.ndarray, min_strength: float = 10.0):
    """Fallback candidate: strongest horizontal intensity edge row inside the container (unvalidated)."""
    g = container_geometry(container)
    if g is None:
        return dict(q=np.nan, valid=False)
    gy = np.abs(np.diff(gray.astype(float), axis=0))
    gy = np.where(container[1:], gy, 0)
    rows = gy.sum(1) / np.maximum(container[1:].sum(1), 1)
    rows[: g["top"] + 2] = 0
    r = int(np.argmax(rows))
    if rows[r] < min_strength:
        return dict(q=np.nan, valid=False)
    return dict(q=float(np.clip((g["bottom"] - r) / g["height"], 0, 1)), valid=True, row=r, strength=float(rows[r]))


def liquid_surface_row(container: np.ndarray, liquid: np.ndarray, stream: np.ndarray | None = None,
                       top: int | None = None, min_cols: int = 5):
    """Median top row of the liquid inside the container (per column), or None if fewer than min_cols columns.
    Returns (row, column fraction)."""
    liq = liquid & container
    if stream is not None:
        liq &= ~stream
    if top is not None:
        liq[:top] = False
    cols = np.where(container.any(0))[0]
    surf = [np.nonzero(liq[:, x])[0].min() for x in cols if liq[:, x].any()]
    if len(surf) < min_cols:
        return None
    return float(np.median(surf)), len(surf) / max(len(cols), 1)
