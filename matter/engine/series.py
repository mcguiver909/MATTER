"""Per-object material-aware state series x_i(t) = [M, E, N, q, U] (plan §4.1)."""
from __future__ import annotations
from dataclasses import MISSING, dataclass, field, fields
import numpy as np

PROXY_OF = {"rigid": "size", "liquid": "level", "liquid_surface": "area3d"}   # other materials: existence (and 2D area for R-agn)


@dataclass
class Rel:
    kind: str          # pour | wipe | cut | insert | pour_ctx | melt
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
    reason: str = ""          # 12/11: verification outcome ("ok" or the hold reason, incl. "|geo:..." tags)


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
    alt: dict = field(default_factory=dict)          # alternative q series for ablations, e.g. {"nocam": q}
    chan: np.ndarray | None = None                   # M4 (12/07): level channel per sample ("abs" | "rel" | "area" | "");
                                                     # None = one channel (all non-level series, and the switch off)
    ctx: dict = field(default_factory=dict)          # v2 (12/08): video context, e.g. {"caption_pour": True}

    def __setstate__(self, state: dict):
        """Series pickled before a field was added (e.g. ctx, 12/08) get that field's default, so that
        dataclasses.replace and the engine keep working on the existing work/series files."""
        self.__dict__.update(state)
        for f in fields(self):
            if f.name not in self.__dict__:
                if f.default is not MISSING:
                    self.__dict__[f.name] = f.default
                elif f.default_factory is not MISSING:
                    self.__dict__[f.name] = f.default_factory()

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


def apply_min_area(objs: list, thr: float) -> list:
    """Analysis-time minimum object area (fraction of the frame, plan §4.1: 0.1%). Extraction keeps masks down to
    0.05% so that the {0.05, 0.1, 0.5}% sensitivity analysis needs no re-extraction; samples below `thr` are
    treated as absent (U = 0) and objects never above it are dropped."""
    from dataclasses import replace
    out = []
    for o in objs:
        low = o.area < thr
        if low.all():
            continue
        if low.any():
            o = replace(o, present=o.present & ~low, q=np.where(low, np.nan, o.q).astype(np.float32))
        out.append(o)
    return out
