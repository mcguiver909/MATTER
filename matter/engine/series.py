"""Per-object material-aware state series x_i(t) = [M, E, N, q, U] (plan §4.1)."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np

PROXY_OF = {"rigid": "size", "liquid": "level", "liquid_surface": "area"}   # other materials: existence (and 2D area for R-agn)


@dataclass
class Rel:
    kind: str          # pour | wipe | cut
    sign: int          # +1 expected increase, -1 expected decrease, 0 cut object
    t_s: float
    t_e: float
    c: float


@dataclass
class Disc:
    kind: str          # vanish | appear | count_up | count_down
    t: float           # representative time (s)
    t_confirm: float   # evidence-complete time (s)
    verified: bool
    transient: bool
    c_meas: float
    explained: bool = False


@dataclass
class ObjSeries:
    video_id: str
    obj: str
    material: str                      # rigid | liquid | deformable | plume | granular | unknown
    t: np.ndarray                      # sample times (s)
    q: np.ndarray                      # material proxy (NaN where U^Q = 0)
    area: np.ndarray                   # 2D mask area fraction (0 if absent) — used by R-agn
    present: np.ndarray                # mask present
    c_trk: np.ndarray                  # tracking confidence per sample (0..1)
    c_meas: np.ndarray                 # measurement confidence per sample (0..1)
    disc: list[Disc] = field(default_factory=list)
    rels: list[Rel] = field(default_factory=list)
    unknown_context: list[tuple[float, float]] = field(default_factory=list)   # eat/heat/melt/mix spans

    @property
    def proxy(self) -> str:
        return PROXY_OF.get(self.material, "exist")

    @property
    def Uq(self) -> np.ndarray:
        return np.isfinite(self.q)

    def active_rels(self, a: float, b: float) -> list[Rel]:
        return [r for r in self.rels if r.t_s < b and r.t_e > a]

    def in_unknown_context(self, a: float, b: float) -> bool:
        return any(s < b and e > a for s, e in self.unknown_context)
