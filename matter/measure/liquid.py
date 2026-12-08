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


def row_hull(mask: np.ndarray) -> np.ndarray:
    """Fill each row of a mask between its leftmost and rightmost pixel (a glass mask often holes at the contents)."""
    out = np.zeros_like(mask, dtype=bool)
    for y in np.nonzero(mask.any(1))[0]:
        xs = np.nonzero(mask[y])[0]
        out[y, xs.min():xs.max() + 1] = True
    return out


def _segment_fraction(phi: np.ndarray) -> np.ndarray:
    """Area fraction of a disc below a chord that cuts its diameter at relative position phi (0..1)."""
    phi = np.clip(phi, 0.0, 1.0)
    th = 2.0 * np.arccos(1.0 - 2.0 * phi)
    return (th - np.sin(th)) / (2.0 * np.pi)


def volume_fraction(container: np.ndarray, liquid: np.ndarray, stream: np.ndarray | None = None,
                    top: int | None = None, slice_px: float = 2.0, min_slices: int = 8):
    """Liquid volume / container volume by slicing (구분구적법), robust to container tilt and shape.

    The container axis is the principal axis of its mask that is closer to vertical (as in container_geometry),
    oriented from the bottom (larger image y) to the opening. The mask is cut into slices perpendicular to the
    axis; each slice is a disc of diameter w (its width across the axis), volume ∝ w². The liquid fills a
    fraction phi of the slice's width (liquid pixels / container pixels in the slice); since the surface is a
    plane through the disc, the filled share of the disc is the circular-segment fraction of phi. An upright
    cylinder gives h/H exactly. Returns dict(q, n_slices, valid, reason)."""
    ys, xs = np.nonzero(container)
    if len(ys) < 20:
        return dict(q=np.nan, n_slices=0, valid=False, reason="no_container")
    liq = liquid & container
    if stream is not None:
        liq = liq & ~stream
    if top is not None:
        liq = liq.copy()
        liq[:top] = False
    P = np.stack([xs, ys]).astype(float)
    mu = P.mean(1, keepdims=True)
    w, v = np.linalg.eigh(np.cov(P))
    ang = [abs(np.degrees(np.arctan2(abs(v[0, i]), abs(v[1, i])))) for i in range(2)]
    aniso = float(w.max() / max(w.min(), 1e-9))
    ax = v[:, int(np.argmin(ang))] if aniso >= 1.15 else np.array([0.0, 1.0])
    if ax[1] < 0:                                   # point from the opening (top) to the bottom
        ax = -ax
    s = ax @ (P - mu)                                # larger s = nearer the bottom
    s_bot, s_top = s.max(), s.min()
    L = s_bot - s_top
    if L < min_slices * slice_px:
        return dict(q=np.nan, n_slices=0, valid=False, reason="short")
    nb = max(min_slices, int(np.ceil(L / slice_px)))
    b = np.clip(((s_bot - s) / L * nb).astype(int), 0, nb - 1)   # bin 0 = bottom slice
    width = np.bincount(b, minlength=nb).astype(float)            # container pixels per slice ∝ width × thickness
    lm = liq[ys, xs]
    filled = np.bincount(b, weights=lm.astype(float), minlength=nb)
    ok = width > 0
    if ok.sum() < min_slices:
        return dict(q=np.nan, n_slices=int(ok.sum()), valid=False, reason="few_slices")
    phi = np.where(ok, filled / np.maximum(width, 1e-9), 0.0)
    vol = width ** 2                                               # disc volume ∝ diameter²
    q = float(np.sum(vol * _segment_fraction(phi)) / np.sum(vol))
    return dict(q=q, n_slices=int(ok.sum()), valid=True, reason="ok")
