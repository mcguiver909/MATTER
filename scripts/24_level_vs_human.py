"""Code level measurement vs human marks on the CN-train windows of 22_level_windows.py (pre-registration §7.1).

  python scripts/24_level_vs_human.py --marks work/level_windows/level_marks_Hyejin_Kang.csv \
      --key work/level_windows/windows_key.csv \
      --variant v3=series --variant m1m4=series_m1m4

Variants
  key        always included: the values the code had when the windows were drawn (windows_key.csv, channels mixed)
  NAME=DIR   a series folder re-measured with other switches (05_remeasure.py --out DIR); Δ is recomputed with the
             current engine (norm_delta, so a window across two level channels is Unknown when the series has them)

Metrics per variant (numerator / denominator always printed)
  ① recall        human readable windows where the code gave a Δ
  ② false output  human unreadable windows where the code gave a Δ
  ③ median |Δ(h/H) code − Δ(h/H) human| on windows both measured (+ number of windows)
Adoption (§7.1): ② goes down, ① does not drop by more than 5 percentage points, ③ does not go up.

Marks cleaning (decided 12/07 with the marker, before any code values were seen)
  excluded      windows whose 'top' was marked as the object's length, not the container rim (h/H >> 1) and
                windows with points left half done: --exclude
  zero          'no water in the glass' windows: readable, h/H = 0 at both ends: --zero
  clip          h/H > 1 -> 1 (surface marked a little above the rim click)
  unmarked      windows the marker did not reach are left out (not counted as readable or unreadable)

Outputs  work/level_vs_human/{summary.csv, windows.csv, per_video.csv}
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from _common import parser, setup, work_dir, wd
from matter.pipeline import load
from matter.engine.core import norm_delta

EXCLUDE = "W007,W037,W049,W050,W018,W028,W051"
ZERO = "W046,W048"


def clean_marks(m: pd.DataFrame, exclude: set, zero: set) -> pd.DataFrame:
    m = m.copy()
    m["wid"] = m["wid"].astype(str)
    m = m[~m["wid"].isin(exclude)]
    z = m["wid"].isin(zero)
    m.loc[z, ["readable", "hH_a", "hH_b"]] = ["Y", 0.0, 0.0]
    m = m[m["readable"].isin(["Y", "N"])].copy()
    for c in ("hH_a", "hH_b"):
        m[c] = pd.to_numeric(m[c], errors="coerce").clip(upper=1.0)
    m["d_human"] = m["hH_b"] - m["hH_a"]
    # a 'readable' window without both ends marked cannot be compared: keep it readable, no Δ
    return m


def combine_markers(frames: list[pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per window: readable if any marker read it (both must agree for agreement stats); Δ = mean."""
    allm = pd.concat(frames, ignore_index=True)
    agree = []
    for wid, g in allm.groupby("wid"):
        if g["who"].nunique() >= 2:
            ds = g["d_human"].dropna()
            agree.append(dict(wid=wid, n=g["who"].nunique(), same_readable=g["readable"].nunique() == 1,
                              d_spread=float(ds.max() - ds.min()) if len(ds) >= 2 else np.nan))
    one = allm.groupby("wid").agg(readable=("readable", lambda s: "Y" if (s == "Y").any() else "N"),
                                  d_human=("d_human", "mean"), hH_a=("hH_a", "mean"), hH_b=("hH_b", "mean"),
                                  markers=("who", lambda s: ",".join(sorted(set(map(str, s)))))).reset_index()
    return one, pd.DataFrame(agree)


def code_delta_key(k: pd.Series) -> float:
    qa, qb = k.get("q_a"), k.get("q_b")
    return float(qb - qa) if np.isfinite(qa) and np.isfinite(qb) else np.nan


def code_delta_series(k: pd.Series, ser_dir: Path, cache: dict) -> tuple[float, str]:
    vid = str(k["video_id"])
    if vid not in cache:
        f = next((g for g in (ser_dir / f"{vid}.pkl", ser_dir / f"{vid}.pkl.gz") if g.exists()), None)
        cache[vid] = None if f is None else {o.obj: o for o in load(f)["objs"]}
    objs = cache[vid]
    if objs is None:
        return np.nan, "no_series"
    o = objs.get(str(k["obj"]))
    if o is None or o.proxy != "level":
        return np.nan, "not_level"                    # e.g. the noun table no longer calls it a liquid
    W = max(float(k["t_b"]) - float(k["t_a"]), 1e-3)
    d = norm_delta(o, float(k["t_a"]), float(k["t_b"]), W, None, "level")
    if not np.isfinite(d) and getattr(o, "chan", None) is not None:
        ia, ib = (int(np.argmin(abs(o.t - float(k[c])))) for c in ("t_a", "t_b"))
        if np.isfinite(o.q[ia]) and np.isfinite(o.q[ib]) and o.chan[ia] != o.chan[ib]:
            return np.nan, "channel_mix"
    return float(d), "ok" if np.isfinite(d) else "unknown"


def metrics(df: pd.DataFrame) -> dict:
    Y, N = df[df.readable == "Y"], df[df.readable == "N"]
    yo, no = int(np.isfinite(Y.d_code).sum()), int(np.isfinite(N.d_code).sum())
    both = df[np.isfinite(df.d_code) & np.isfinite(df.d_human)]
    err = (both.d_code - both.d_human).abs()
    return dict(recall=yo / len(Y) if len(Y) else np.nan, recall_n=f"{yo}/{len(Y)}",
                false_out=no / len(N) if len(N) else np.nan, false_out_n=f"{no}/{len(N)}",
                med_abs_err=float(err.median()) if len(err) else np.nan, n_both=len(both),
                sign_agree=float((np.sign(both.d_code.round(3)) == np.sign(both.d_human.round(3))).mean())
                if len(both) else np.nan)


def adoption(base: dict, new: dict) -> str:
    ok = (new["false_out"] < base["false_out"] or (base["false_out"] == 0 and new["false_out"] == 0)) \
        and new["recall"] >= base["recall"] - 0.05 \
        and not (new["med_abs_err"] > base["med_abs_err"])
    return "adopt" if ok else "keep_base"


def main():
    ap = parser(__doc__)
    ap.add_argument("--marks", nargs="+", required=True)
    ap.add_argument("--key", default="level_windows/windows_key.csv")
    ap.add_argument("--variant", action="append", default=[], help="NAME=series_dir (relative to work dir)")
    ap.add_argument("--base", default="key", help="variant the others are judged against")
    ap.add_argument("--exclude", default=EXCLUDE)
    ap.add_argument("--zero", default=ZERO)
    ap.add_argument("--out", default="level_vs_human")
    a, cfg = setup(ap)
    kf = Path(a.key) if Path(a.key).is_absolute() or Path(a.key).exists() else wd(cfg, a.key)
    key = pd.read_csv(kf)
    ex = {w for w in a.exclude.split(",") if w}
    zr = {w for w in a.zero.split(",") if w}
    marks, agree = combine_markers([clean_marks(pd.read_csv(f, encoding="utf-8-sig"), ex, zr) for f in a.marks])
    df0 = marks.merge(key, on="wid", how="left", validate="one_to_one")
    if df0["video_id"].isna().any():
        raise SystemExit(f"marks not in the key: {df0[df0.video_id.isna()].wid.tolist()} (wrong windows_key.csv?)")

    rows, summ = [], []
    variants = [("key", None)] + [tuple(v.split("=", 1)) for v in a.variant]
    for name, d in variants:
        df = df0.copy()
        if d is None:
            df["d_code"] = df.apply(code_delta_key, axis=1)
            df["why_code"] = np.where(np.isfinite(df.d_code), "ok", "unknown")
        else:
            cache, ser = {}, work_dir(cfg, d)
            r = [code_delta_series(k, ser, cache) for _, k in df.iterrows()]
            df["d_code"], df["why_code"] = [x[0] for x in r], [x[1] for x in r]
        df["variant"] = name
        rows.append(df)
        m = metrics(df)
        m["variant"] = name
        m["why_unknown"] = "; ".join(f"{k}:{v}" for k, v in df[~np.isfinite(df.d_code)].why_code.value_counts().items())
        summ.append(m)
    S = pd.DataFrame(summ).set_index("variant")
    if a.base in S.index:
        S["vs_base"] = [adoption(S.loc[a.base].to_dict(), S.loc[v].to_dict()) if v != a.base else "-" for v in S.index]
    W = pd.concat(rows, ignore_index=True)
    pv = (W.groupby(["variant", "video"])
            .apply(lambda g: pd.Series(metrics(g)), include_groups=False).reset_index())

    out = wd(cfg, a.out)
    out.mkdir(parents=True, exist_ok=True)
    S.to_csv(out / "summary.csv")
    cols = ["variant", "wid", "video", "obj", "t_a", "t_b", "readable", "hH_a", "hH_b", "d_human", "d_code",
            "why_code", "channel_a", "channel_b", "category", "markers"]
    W[[c for c in cols if c in W]].to_csv(out / "windows.csv", index=False)
    pv.to_csv(out / "per_video.csv", index=False)
    if len(agree):
        agree.to_csv(out / "marker_agreement.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"windows compared: {len(df0)} (readable {int((df0.readable == 'Y').sum())}, "
          f"unreadable {int((df0.readable == 'N').sum())}); excluded {sorted(ex)}; zero {sorted(zr)}")
    print(S.drop(columns=["recall", "false_out"]).to_string())
    print(f"-> {out}")


if __name__ == "__main__":
    main()
