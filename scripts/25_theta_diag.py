"""θ diagnostics on CN-train (pre-registration §7.3), read-only: changes no threshold file.

  python scripts/25_theta_diag.py                       # series folder "series", endpoint median ±0.25 s (one 4 fps sample each side)
  python scripts/25_theta_diag.py --series series_m1m4 --end-med 0.25 --top 30

1. Top residual windows per θ key (material, proxy, W): start / end value, the reference amount for relative
   proxies, track, level channels at both ends, valid samples in the window and whether an end looks like a
   one-sample spike (the end differs from the median of its ±h neighbours by more than half of |Δ̃|).
2. θ recomputed exactly as calibrate() does (reference-stability check on), checked against calibrate(), and
   leave-one-scene-out θ (min / max / SD over scenes).
3. Endpoint-median option (§7.3 step 2): θ with medians over ±h at both ends, and whether real changes survive:
   |Δ| over relation intervals (pour / cut / wipe) with and without it, and the share of P-train and HN-train
   windows above θ under each variant. Adopt only if both 0.5 s and 1.5 s suppress normal spikes and keep real
   changes (decided by people from these tables; this script only reports).

Outputs  work/theta_diag/{top_windows.csv, theta_summary.csv, real_changes.csv, exceed_rates.csv}
"""
from __future__ import annotations
from collections import defaultdict
import numpy as np
import pandas as pd
from _common import parser, setup, videos, load_all_series, wd
from matter.engine.calibrate import calibrate
from matter.engine.core import windows, norm_delta, q_ref, _src, RELATIVE, EXEMPT

CONT = ("size", "level", "area", "area3d")


def collect(series, scene_of, th, cfg, h: float, ref_stable=True):
    """Every θ window (no relation within 1 s, not in an unknown context) with Δ̃ and diagnostics."""
    E = cfg["engine"]
    Ws, Wg = E["windows"]["short"], E["windows"]["long"]
    rows = []
    for s in series:
        if s.material in EXEMPT or s.proxy not in CONT:
            continue
        m, proxy = th.key_mat(s.material), s.proxy
        src = _src(s, proxy)
        slope_thr = th.slope.get((m, proxy)) if ref_stable else None
        for W in (Ws, Wg):
            for a in windows(s, W):
                if s.in_unknown_context(a, a + W) or s.active_rels(a - 1.0, a + W + 1.0):
                    continue
                d = norm_delta(s, a, a + W, W, slope_thr, proxy)
                if not np.isfinite(d):
                    continue
                d_em = norm_delta(s, a, a + W, W, slope_thr, proxy, end_med=h) if h > 0 else np.nan
                ia, ib = int(np.argmin(abs(s.t - a))), int(np.argmin(abs(s.t - a - W)))
                ref = np.nan
                if proxy in RELATIVE and proxy != "area":
                    dd = src[ib] - src[ia]
                    ref = q_ref(s, a, W, slope_thr, proxy, "before") if dd <= 0 else \
                        q_ref(s, a + W, W, slope_thr, proxy, "after")

                def spike(i):
                    nb = (abs(s.t - s.t[i]) <= max(h, 1e-6) + 1e-9) & np.isfinite(src)
                    nb[i] = False
                    return bool(nb.sum() >= 1 and abs(src[i] - np.median(src[nb])) > 0.5 * abs(d))
                mm = (s.t >= a - 1e-9) & (s.t <= a + W + 1e-9)
                ch = getattr(s, "chan", None)
                rows.append(dict(mat=m, proxy=proxy, W=W, video_id=s.video_id, scene=scene_of[s.video_id],
                                 obj=s.obj, t_a=round(float(s.t[ia]), 3), t_b=round(float(s.t[ib]), 3),
                                 q_a=float(src[ia]), q_b=float(src[ib]), ref=ref, d=float(d), d_endmed=d_em,
                                 n_valid=int(np.isfinite(src[mm]).sum()), n_samples=int(mm.sum()),
                                 chan_a=None if ch is None else ch[ia], chan_b=None if ch is None else ch[ib],
                                 spike_a=spike(ia), spike_b=spike(ib)))
    return pd.DataFrame(rows)


def theta_table(df: pd.DataFrame, alpha: float, min_sc: int, min_win: int, th) -> pd.DataFrame:
    out = []
    for (m, proxy, W), g in df.groupby(["mat", "proxy", "W"]):
        ok = g.scene.nunique() >= min_sc and len(g) >= min_win
        q = (lambda v: float(np.quantile(np.abs(v), 1 - alpha)) if len(v) and ok else np.nan)
        base = q(g.d.values)
        loso = [q(g[g.scene != sc].d.values) for sc in g.scene.unique()]
        loso = [x for x in loso if np.isfinite(x)]
        top = g[g.d.abs() >= base] if np.isfinite(base) else g.iloc[:0]
        em = g.d_endmed.dropna()
        out.append(dict(mat=m, proxy=proxy, W=W, scenes=g.scene.nunique(), windows=len(g), theta=base,
                        theta_calibrate=th.theta.get((m, proxy, W), np.nan),
                        theta_loso_min=min(loso) if loso else np.nan, theta_loso_max=max(loso) if loso else np.nan,
                        theta_loso_sd=float(np.std(loso)) if loso else np.nan,
                        theta_gt1=bool(base > 1) if np.isfinite(base) else False,
                        top_share_spike=float((top.spike_a | top.spike_b).mean()) if len(top) else np.nan,
                        top_share_chan_mix=float((top.chan_a != top.chan_b).mean())
                        if len(top) and top.chan_a.notna().any() else np.nan,
                        theta_endmed=q(em.values), windows_endmed=len(em)))
    return pd.DataFrame(out)


def real_changes(series, cfg, h: float) -> pd.DataFrame:
    from matter.engine.core import rel_delta
    rows = []
    for s in series:
        if s.proxy not in CONT:
            continue
        for r in s.rels:
            D = r.t_e - r.t_s
            if D <= 0 or r.kind in ("pour_ctx", "insert"):
                continue
            d = rel_delta(s, r, cfg, s.proxy)
            d_em = norm_delta(s, r.t_s, r.t_e, D, None, s.proxy, end_med=h) if h > 0 else np.nan
            d_pt = norm_delta(s, r.t_s, r.t_e, D, None, s.proxy)
            if np.isfinite(d_pt) or np.isfinite(d_em):
                rows.append(dict(video_id=s.video_id, obj=s.obj, material=s.material, proxy=s.proxy, kind=r.kind,
                                 sign=r.sign, D=D, d_rel=d, d_point=d_pt, d_endmed=d_em))
    return pd.DataFrame(rows)


def main():
    ap = parser(__doc__)
    ap.add_argument("--series", default="series")
    ap.add_argument("--end-med", type=float, default=0.25, help="± seconds around each end (0 = off); 4 fps -> 0.25 = 3 samples")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--out", default="theta_diag")
    a, cfg = setup(ap)
    E = cfg["engine"]
    V = videos(cfg)
    scene_of = dict(zip(V.video_id, V.scene))
    ids = lambda sub: V[(V.subset == sub) & (V.split == "train")].video_id
    cn = [o for d in load_all_series(cfg, ids("CN"), folder=a.series).values() for o in d["objs"]]
    th = calibrate(cn, scene_of, cfg, n_boot=0)
    df = collect(cn, scene_of, th, cfg, a.end_med)
    T = theta_table(df, E["alpha"], E["min_scenes_theta"], E.get("min_windows_theta", 0), th)

    top = (df.assign(absd=df.d.abs()).sort_values("absd", ascending=False).groupby(["mat", "proxy", "W"])
             .head(a.top).drop(columns="absd"))
    RC = real_changes(cn + [o for sub in ("P", "HN") for d in load_all_series(cfg, ids(sub), folder=a.series)
                            .values() for o in d["objs"]], cfg, a.end_med)

    ex = []
    for sub in ("CN", "P", "HN"):
        ser = cn if sub == "CN" else [o for d in load_all_series(cfg, ids(sub), folder=a.series).values()
                                      for o in d["objs"]]
        g = df if sub == "CN" else collect(ser, scene_of, th, cfg, a.end_med)
        for _, t in T.iterrows():
            k = g[(g.mat == t.mat) & (g.proxy == t.proxy) & (g.W == t.W)]
            ex.append(dict(subset=sub, mat=t.mat, proxy=t.proxy, W=t.W, windows=len(k),
                           over_theta=float((k.d.abs() > t.theta).mean()) if len(k) and np.isfinite(t.theta)
                           else np.nan,
                           over_theta_endmed=float((k.d_endmed.abs() > t.theta_endmed).mean())
                           if k.d_endmed.notna().any() and np.isfinite(t.theta_endmed) else np.nan))
    out = wd(cfg, a.out)
    out.mkdir(parents=True, exist_ok=True)
    top.to_csv(out / "top_windows.csv", index=False)
    T.to_csv(out / "theta_summary.csv", index=False)
    RC.to_csv(out / "real_changes.csv", index=False)
    pd.DataFrame(ex).to_csv(out / "exceed_rates.csv", index=False)
    pd.set_option("display.width", 220)
    print(T.round(4).to_string(index=False))
    bad = T[np.isfinite(T.theta) & np.isfinite(T.theta_calibrate) & ((T.theta - T.theta_calibrate).abs() > 1e-9)]
    if len(bad):
        print("WARNING: θ here differs from calibrate() for", bad[["mat", "proxy", "W"]].values.tolist())
    if len(RC):
        r = RC.dropna(subset=["d_point", "d_endmed"])
        print("real changes kept (|Δ endmed| / |Δ point|, median by kind):",
              r.assign(k=(r.d_endmed.abs() / r.d_point.abs().clip(lower=1e-6))).groupby("kind").k.median()
               .round(3).to_dict())
    print(f"-> {out}")


if __name__ == "__main__":
    main()
