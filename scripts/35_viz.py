"""How MATTER looks at videos, beyond hit / miss (12/09, exploratory; prereg §16).

  A  score_shift_<split>.png   each video's rank under M0 (VideoMAE) and under M4 (+MATTER): do label-violation
                               videos (P) move up, and with which MATTER verdict? (ranks are percentiles within
                               the split, so the two models are comparable)
  B  closeness_<split>.png     how close each video came to MATTER's line, even when no event fired:
                               rho = change / allowed bound on the same side (rho >= 1: outside the admissible
                               set), the largest rho per video over windows MATTER trusts (C >= tau_C), per group;
                               and every event's rarity Z against its evidence confidence C
  C  cards/<group>_<file>.png  one card per selected P video: frames with every object's mask, each object's q(t)
                               with interactions, rho(t) against the line 1, MATTER's events (trusted red, untrusted
                               grey), the expert's stated time (blue dashed; grading only, never an input), the
                               verdict and the M0 / M4 scores
     viz_videos_<split>.csv    the numbers behind A and B, one row per video

Cards: the human-checked Y videos (if --human is given; the key stays on the server) and, among the split's P
videos, the --per-group videos whose M4 rank rose most, fell most and changed least.

  python scripts/35_viz.py $S --human work/results/label_check_200_jayeon.csv          # val
  python scripts/35_viz.py $S --split test ...                                         # only after the freeze
Outputs in work/results/viz/. Expert sentences are never written; only their first time stamp is drawn."""
from __future__ import annotations
import importlib.util
import pickle
import re
from dataclasses import replace
import numpy as np
import pandas as pd
from _common import parser, setup, videos, wd, work_dir, load_all_series, ROOT, EVAL_SUBSETS
from matter.engine.core import (EXEMPT, admissible, norm_delta, q1_filter, windows, _conf, rel_conf,
                                _max_step_time, _onset_time, trusted, configure)

TS = re.compile(r"(\d+(?:\.\d+)?)\s*(?:s\b|sec|seconds?)")           # same rule as 17_build_gt_events
VERDICT_COL = {"violation": "#d62728", "consistent": "#2ca02c", "unobserved": "#ff7f0e", "no_theta": "#9467bd",
               "untracked": "#7f7f7f"}
GROUP_COL = {"P": "#d62728", "HN": "#1f77b4", "CN": "#7f7f7f"}
CONT = ("size", "level", "area", "area3d")


def closeness(s, th, cfg) -> list[dict]:
    """rho for every window the detector would test (same filtering as detect): change / bound on its side."""
    configure(cfg)
    proxy = s.proxy
    if s.material in EXEMPT or proxy not in CONT:
        return []
    Ws, Wg = cfg["engine"]["windows"]["short"], cfg["engine"]["windows"]["long"]
    m = th.key_mat(s.material)
    s, _, _ = q1_filter(s, th, cfg, proxy, True)
    slope_thr, eps = th.slope.get((m, proxy)), th.eps_m.get((m, proxy))
    step = max(np.median(np.diff(s.t)) if len(s.t) > 1 else Ws, 1e-3)
    step = max(step, Ws / 4)
    out = []
    for W in (Ws, Wg):
        for a in windows(s, W, step):
            if s.in_unknown_context(a, a + W):
                continue
            d = norm_delta(s, a, a + W, W, slope_thr, proxy, eps)
            t_ch = _max_step_time(s, a, a + W, proxy) if W == Ws else _onset_time(s, a, a + W, proxy)
            lu = admissible(th, s, a, W, True, proxy, t_ch)
            if lu is None or not np.isfinite(d):
                continue
            l, u = lu
            rho = d / u if (d > 0 and u > 0) else (d / l if (d < 0 and l < 0) else 0.0)
            out.append(dict(obj=s.obj, material=s.material, W=W, t=a, rho=float(rho), delta=float(d),
                            C=float(_conf(s, a, a + W, rel_conf(s, a, a + W), proxy))))
    return out


def ranks(x: pd.Series) -> pd.Series:
    return x.rank(pct=True)


def expert_times(cfg, ids) -> dict:
    """First time stamp of each conservation statement of a P video (display only)."""
    f = work_dir(cfg) / "statements_llm.pkl"
    if not f.exists():
        return {}
    S = pd.read_pickle(f)
    if "llm_conservation" in S:
        S = S[(S.llm_conservation == "yes") & S.llm_material.isin(["rigid", "liquid"])]
    S = S[S.video_id.isin(set(ids))]
    out = {}
    for r in S.itertuples():
        ts = [float(x) for x in TS.findall(str(r.statement)) if float(x) < 30]
        if ts:
            out.setdefault(r.video_id, []).append(ts[0])
    return out


def plot_shift(D: pd.DataFrame, path, plt):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw=dict(width_ratios=[1.1, 1]))
    o = D[D.subset != "P"]
    ax[0].scatter(o.r_M0, o.r_M4, s=8, c=[GROUP_COL[x] for x in o.subset], alpha=.25, lw=0, label="HN / CN")
    p = D[D.subset == "P"]
    for v, g in p.groupby("verdict"):
        ax[0].scatter(g.r_M0, g.r_M4, s=18, c=VERDICT_COL.get(v, "k"), label=f"P: MATTER {v} ({len(g)})", lw=0)
    ax[0].plot([0, 1], [0, 1], color="k", lw=.6)
    ax[0].set(xlabel="rank under M0 (VideoMAE)", ylabel="rank under M4 (+MATTER)",
              title="Does MATTER move label-violation videos up? (above diagonal = up)")
    ax[0].legend(fontsize=7, loc="lower right")
    groups = [("P · " + v, D[(D.subset == "P") & (D.verdict == v)].d_rank) for v in VERDICT_COL]
    groups += [("HN", D[D.subset == "HN"].d_rank), ("CN", D[D.subset == "CN"].d_rank)]
    groups = [(n, g.dropna()) for n, g in groups if g.notna().sum()]
    ax[1].boxplot([g for _, g in groups], vert=False, showfliers=False)
    for i, (_, g) in enumerate(groups, 1):
        ax[1].scatter(g, np.random.default_rng(i).normal(i, .06, len(g)), s=6, alpha=.5, color="k", lw=0)
    ax[1].set_yticks(range(1, len(groups) + 1), [f"{n} (n={len(g)}, mean {g.mean():+.3f})" for n, g in groups],
                     fontsize=7)
    ax[1].axvline(0, color="k", lw=.6)
    ax[1].set(xlabel="rank change M4 − M0", title="Rank change by group and MATTER verdict")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_close(D: pd.DataFrame, E: pd.DataFrame, tau_c: float, path, plt):
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    for g in ("P", "HN", "CN"):
        x = np.sort(D[(D.subset == g)].rho_trusted.dropna().clip(upper=5))
        if len(x):
            ax[0].plot(x, 1 - np.arange(len(x)) / len(x), color=GROUP_COL[g], label=f"{g} (n={len(x)})")
    ax[0].axvline(1, color="k", ls="--", lw=.8)
    ax[0].set(xlabel="largest rho in a trusted window (clipped at 5)", ylabel="share of videos with at least this",
              title="How close videos come to the line (1 = line)")
    ax[0].legend(fontsize=8)
    for g in ("P", "CN"):
        x = D[(D.subset == g)].rho_trusted.dropna().clip(upper=5)
        ax[1].hist(x, bins=np.linspace(0, 5, 26), alpha=.5, color=GROUP_COL[g], label=g, density=True)
    ax[1].axvline(1, color="k", ls="--", lw=.8)
    ax[1].set(xlabel="largest rho (trusted windows)", ylabel="density", title="P vs CN: near-misses below 1?")
    ax[1].legend(fontsize=8)
    for g in ("CN", "HN", "P"):
        e = E[E.subset == g]
        ax[2].scatter(e.C, e.Z.clip(upper=5), s=8, alpha=.4, color=GROUP_COL[g], lw=0, label=f"{g} events ({len(e)})")
    ax[2].axvline(tau_c, color="k", ls="--", lw=.8)
    ax[2].set(xlabel="evidence confidence C (right of the line = trusted)", ylabel="rarity Z (clipped at 5)",
              title="Every event: rare enough? trusted enough?")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def card(vid, row, d, P, close, evs, tau_c, t_exp, scores, path, plt, max_obj=5):
    import cv2
    objs = [s for s in d["objs"] if s.material not in EXEMPT]
    rho_max = {o: max([c["rho"] for c in close if c["obj"] == o] or [np.nan]) for o in {s.obj for s in objs}}
    ev_obj = {e.obj for e in evs}
    objs = sorted(objs, key=lambda s: (s.obj not in ev_obj, -np.nan_to_num(rho_max.get(s.obj, np.nan), nan=-1)))[:max_obj]
    n = max(len(objs), 1)
    fig = plt.figure(figsize=(11, 2.6 + 1.9 * n))
    gs = fig.add_gridspec(1 + 2 * n, 4, height_ratios=[2.2] + [1, .6] * n)
    cols = plt.cm.tab10.colors
    col_of = {s.obj: cols[i % 10] for i, s in enumerate(objs)}
    tr_ev = trusted(evs, tau_c)
    if P is not None:
        T, fps = P["n_native"], P["fps"]
        want = sorted({e.t for e in tr_ev})[:4] or list(np.linspace(0, (T - 1) / fps, 4))
        want = (want + list(np.linspace(0, (T - 1) / fps, 4)))[:4]
        cap = cv2.VideoCapture(str(row["video_path"]))
        for j, tt in enumerate(sorted(want)):
            t = int(min(T - 1, max(0, round(tt * fps))))
            cap.set(cv2.CAP_PROP_POS_FRAMES, t)
            ok, fr = cap.read()
            ax = fig.add_subplot(gs[0, j])
            ax.axis("off")
            if not ok:
                continue
            fr = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            for tr in P["tracks"]:
                name = f"{tr['prompt']}#{tr['obj_id']}"
                m = tr["masks"].get(t)
                if m is None or name not in col_of:
                    continue
                m = cv2.resize(m.astype(np.uint8), (fr.shape[1], fr.shape[0]), interpolation=cv2.INTER_NEAREST)
                cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                c = tuple(int(255 * x) for x in col_of[name])
                cv2.drawContours(fr, cs, -1, c, 3)
            ax.imshow(fr)
            ax.set_title(f"t = {t / fps:.2f} s" + ("  (event)" if any(abs(e.t - t / fps) < .13 for e in tr_ev) else ""),
                         fontsize=7)
    for i, s in enumerate(objs):
        ax = fig.add_subplot(gs[1 + 2 * i, :])
        src = s.area if s.proxy == "exist" else s.q
        ax.plot(s.t, src, lw=1.3, color=col_of[s.obj])
        ax.plot(s.t, np.where(s.present, np.nan, np.nanmin(src) if np.isfinite(src).any() else 0), "|",
                color="#bbb", ms=6)                                     # absent frames
        for r in s.rels:
            ax.axvspan(r.t_s, r.t_e, color="#9ecae1" if r.kind.startswith("pour") else "#fdd0a2", alpha=.35, lw=0)
            ax.text(r.t_s, ax.get_ylim()[0], r.kind, fontsize=5, va="bottom")
        for e in [e for e in evs if e.obj == s.obj]:
            ok = e in tr_ev
            ax.axvline(e.t, color="#c00" if ok else "#999", lw=1.2 if ok else .8, ls="-" if ok else ":")
            ax.text(e.t, ax.get_ylim()[1], f"{e.pattern} Z{e.Z:.1f} C{e.C:.2f}", fontsize=5.5, va="top",
                    color="#c00" if ok else "#777")
        for te in t_exp:
            ax.axvline(te, color="#1f77b4", ls="--", lw=1)
        ax.set_ylabel(f"{s.obj.split('#')[0]}\n{s.material} ({s.proxy})", fontsize=6)
        ax.tick_params(labelsize=6)
        ax2 = fig.add_subplot(gs[2 + 2 * i, :], sharex=ax)
        cc = [c for c in close if c["obj"] == s.obj]
        for W, mk in ((cfg_W[0], "o"), (cfg_W[1], "s")):
            x = [c for c in cc if c["W"] == W]
            if x:
                ax2.scatter([c["t"] + W / 2 for c in x], [min(c["rho"], 3) for c in x], s=8, marker=mk,
                            c=["#d62728" if c["C"] >= tau_c else "#bbb" for c in x], lw=0,
                            label=f"{W}s window")
        ax2.axhline(1, color="k", ls="--", lw=.7)
        ax2.set_ylim(0, 3.1)
        ax2.set_ylabel("rho", fontsize=6)
        ax2.tick_params(labelsize=6)
        if not cc:
            ax2.text(.5, .5, "no admissible set (no θ / Unknown context / existence only)", transform=ax2.transAxes,
                     ha="center", va="center", fontsize=6, color="#777")
    if objs:
        fig.axes[-1].set_xlabel("time (s)   [red line: trusted event, grey dotted: untrusted, blue dashed: expert's "
                                "time; rho dots red = trusted window]", fontsize=7)
    fig.suptitle(f"{row['filename']}   label {row['subset']}   MATTER {scores['verdict']}   "
                 f"M0 {scores['M0']:.3f} (rank {scores['r_M0']:.2f})  ->  M4 {scores['M4']:.3f} "
                 f"(rank {scores['r_M4']:.2f}, Δ {scores['d_rank']:+.2f})   R-full {scores['R-full']:.2f}"
                 + (f"   human {scores['human']}" if scores.get("human") else ""), fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


cfg_W = (0.5, 1.5)


def main():
    global cfg_W
    p = parser(__doc__)
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--fusion-tag", default="cf")
    p.add_argument("--human", default=None, help="checker CSV (adds the human-checked Y videos as cards)")
    p.add_argument("--key", default=None)
    p.add_argument("--per-group", type=int, default=10)
    p.add_argument("--no-cards", action="store_true")
    a, cfg = setup(p)
    cfg_W = (cfg["engine"]["windows"]["short"], cfg["engine"]["windows"]["long"])
    R = wd(cfg, "results")
    if a.split == "test" and not any(R.glob("frozen_*")):
        raise SystemExit("test videos are drawn only after the freeze")
    out = wd(cfg, "results") / "viz"
    (out / "cards").mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    V = videos(cfg)
    V = V[V.subset.isin(EVAL_SUBSETS) & (V.split == a.split)].set_index("video_id")
    FT = f"_{a.fusion_tag}" if a.fusion_tag else ""
    fus = pd.read_pickle(R / f"fusion_scores_e3{FT}.pkl")
    fus = fus[fus.split == a.split]
    D = pd.DataFrame({m: fus[fus.model == m].groupby("video_id").score.mean() for m in ("M0", "M4", "M4-late")})
    D = D.reindex(V.index).dropna(subset=["M0", "M4"])
    D["subset"] = V.subset.reindex(D.index)
    D["r_M0"], D["r_M4"] = ranks(D.M0), ranks(D.M4)
    D["d_rank"] = D.r_M4 - D.r_M0
    rules = pd.read_pickle(R / "rule_scores.pkl")
    D["R-full"] = rules[rules.model == "R-full"].set_index("video_id").score.reindex(D.index)

    spec = importlib.util.spec_from_file_location("ra", ROOT / "scripts" / "26_registered_analyses.py")
    ra = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ra)
    st = pickle.load(open(R / "rule_events.pkl", "rb"))
    tau_c = st["chosen"]["R-full"]["tau_c"]
    evs, cc = st["events"]["R-full"], st["check_conf"]["R-full"]
    th = pickle.load(open(wd(cfg, "calib") / "thresholds_mat.pkl", "rb"))
    data = load_all_series(cfg, list(D.index))
    D["verdict"] = [ra.cascade(data[v]["objs"], th, tau_c, evs.get(v, []), cc.get(v, [])) if v in data else "untracked"
                    for v in D.index]
    close, erow = {}, []
    for v in D.index:
        close[v] = [c for s in data.get(v, {"objs": []})["objs"] for c in closeness(s, th, cfg)]
        for e in evs.get(v, []):
            erow.append(dict(video_id=v, subset=D.subset[v], pattern=e.pattern, Z=e.Z, C=e.C, source=e.source,
                             material=e.material))
    rho = lambda v, trusted_only: max([c["rho"] for c in close[v] if (c["C"] >= tau_c or not trusted_only)] or [np.nan])
    D["rho_all"] = [rho(v, False) for v in D.index]
    D["rho_trusted"] = [rho(v, True) for v in D.index]
    D["n_events"] = [len(evs.get(v, [])) for v in D.index]
    D["n_trusted"] = [len(trusted(evs.get(v, []), tau_c)) for v in D.index]
    E = pd.DataFrame(erow)
    D.drop(columns=[], errors="ignore").to_csv(out / f"viz_videos_{a.split}.csv")
    plot_shift(D, out / f"score_shift_{a.split}.png", plt)
    plot_close(D, E if len(E) else pd.DataFrame(columns=["subset", "C", "Z"]), tau_c, out / f"closeness_{a.split}.png", plt)
    p_ = D[D.subset == "P"]
    print(f"{a.split}: {len(D)} videos ({len(p_)} P). P mean rank change {p_.d_rank.mean():+.3f}; "
          f"HN {D[D.subset == 'HN'].d_rank.mean():+.3f}; CN {D[D.subset == 'CN'].d_rank.mean():+.3f}")
    print(p_.groupby("verdict").d_rank.agg(["count", "mean"]).round(3).to_string())
    for g in ("P", "HN", "CN"):
        x = D[D.subset == g].rho_trusted
        print(f"{g}: trusted windows with a bound {int(x.notna().sum())}/{int((D.subset == g).sum())} videos; "
              f"rho>=1 {float((x >= 1).mean()):.2f}, 0.7<=rho<1 {float(((x >= .7) & (x < 1)).mean()):.2f}")
    if a.no_cards:
        return

    pick = []
    if a.human:
        spec2 = importlib.util.spec_from_file_location("hs", ROOT / "scripts" / "33_human_subset.py")
        hs = importlib.util.module_from_spec(spec2)
        spec2.loader.exec_module(hs)
        H = pd.read_csv(a.human, encoding="utf-8-sig")
        J = hs.join(H, pd.read_csv(a.key or R / "label_check_200_key.csv"))
        hy = J[J.human == "Y"].video_id.unique()
        Vh = videos(cfg).set_index("video_id")
        ok_split = ("train", "val") if a.split == "val" else ("test",)       # human-checked train videos too
        pick += [("human_Y", v) for v in hy if v in Vh.index and Vh.subset.get(v) in EVAL_SUBSETS
                 and Vh.split.get(v) in ok_split]
    human = {} if not a.human else J.groupby("video_id").human.agg(lambda h: "Y" if (h == "Y").any() else h.iloc[0]).to_dict()
    p_ = p_.sort_values("d_rank")
    k = a.per_group
    pick += [("P_up", v) for v in p_.index[::-1][:k]] + [("P_down", v) for v in p_.index[:k]]
    pick += [("P_same", v) for v in p_.iloc[(p_.d_rank.abs()).argsort()].index[:k]]
    seen, sel = set(), []
    for g, v in pick:
        if v not in seen:
            seen.add(v)
            sel.append((g, v))
    tx = expert_times(cfg, [v for _, v in sel])
    Vall = videos(cfg).set_index("video_id")
    from matter.pipeline import load as load_raw
    rows = []
    extra = [v for _, v in sel if v not in data]
    data.update(load_all_series(cfg, extra))
    for g, v in sel:
        if v not in data:
            continue
        if v not in D.index:                     # a human-checked video of another split: no learned scores here
            vd = ra.cascade(data[v]["objs"], th, tau_c, evs.get(v, []), cc.get(v, []))
            close[v] = [c for s_ in data[v]["objs"] for c in closeness(s_, th, cfg)]
            D.loc[v, ["M0", "M4", "r_M0", "r_M4", "d_rank", "R-full", "verdict", "subset"]] = [
                np.nan, np.nan, np.nan, np.nan, np.nan,
                rules[rules.model == "R-full"].set_index("video_id").score.get(v, np.nan), vd, Vall.loc[v, "subset"]]
        raw_f = next((f for f in (work_dir(cfg, "raw") / f"{v}.pkl", work_dir(cfg, "raw") / f"{v}.pkl.gz") if f.exists()),
                     None)
        P = load_raw(raw_f) if raw_f is not None else None
        sc = dict(D.loc[v][["M0", "M4", "r_M0", "r_M4", "d_rank", "R-full", "verdict"]]) | {"human": human.get(v)}
        stem = Vall.loc[v, "filename"]
        card(v, Vall.loc[v], data[v], P, close[v], evs.get(v, []), tau_c, tx.get(v, []), sc,
             out / "cards" / f"{g}_{stem}.png", plt)
        rows.append(dict(group=g, video_id=v, filename=stem, **{k_: sc[k_] for k_ in sc}, n_expert_times=len(tx.get(v, []))))
    pd.DataFrame(rows).to_csv(out / "cards" / "index.csv", index=False)
    print(f"{len(rows)} cards -> {out / 'cards'}")


if __name__ == "__main__":
    main()
