"""Results figure of the paper (Fig. 3, one full-width row, 12/08 pre-registration §10): four panels from saved
outputs, no re-computation of any result.

  (a) liquid level: human Δ(h/H) vs. MATTER Δ(h/H) on the readable development windows (24_level_vs_human.py,
      variant --variant), with how many unreadable windows were withheld
  (b) event times: MATTER minus expert time for matched V1–V4 events (11_evaluate.py e5_pairs), with n / N
  (c) evidence funnel: independent CN-train scenes per stage and indicator (25_theta_diag.py funnel.csv),
      with the minimum scenes a threshold needs, and the share of test videos judged per subset (26 cascade)
  (d) generators: share of test P videos with a trusted R-full event, per generator x material x pattern

  python scripts/29_results_figure.py $S --fusion-tag cf
Outputs  work/results/figures/results_row.{pdf,png} and results_row_data.json (the numbers drawn).
"""
from __future__ import annotations
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from _common import parser, setup, videos, wd

SCOPE = ("V1", "V2", "V3", "V4")
STAGE_LABEL = {"all_windows": "all", "both_ends_measured": "measured", "outside_unknown_context": "context ok",
               "away_from_interactions": "no interaction"}
IND_LABEL = {("rigid", "size"): "rigid size", ("liquid", "level"): "container level",
             ("liquid_surface", "area3d"): "surface area", ("liquid_surface", "area"): "surface area"}


def _na(ax, msg):
    ax.text(0.5, 0.5, msg, ha="center", va="center", fontsize=7, color="0.4", transform=ax.transAxes, wrap=True)
    ax.set_xticks([]); ax.set_yticks([])


def panel_level(ax, W: pd.DataFrame | None, variant: str, out: dict):
    if W is None or "variant" not in W or not (W.variant == variant).any():
        return _na(ax, "(a) needs 24_level_vs_human.py\noutput for variant " + variant)
    w = W[W.variant == variant]
    Y, N = w[w.readable == "Y"], w[w.readable == "N"]
    meas = Y[np.isfinite(Y.d_code) & np.isfinite(Y.d_human)]
    lim = max(0.15, float(np.nanmax(np.abs(pd.concat([meas.d_code, meas.d_human])))) * 1.1) if len(meas) else 0.3
    ax.plot([-lim, lim], [-lim, lim], color="0.75", lw=0.8, zorder=0)
    ax.scatter(meas.d_human, meas.d_code, s=12, color="#1f6fb2", label=f"measured ({len(meas)}/{len(Y)})")
    wh = Y[~np.isfinite(Y.d_code) & np.isfinite(Y.d_human)]
    ax.scatter(wh.d_human, np.zeros(len(wh)) - lim * 0.92, s=12, marker="|", color="#d95f02",
               label=f"withheld ({len(Y) - len(meas)}/{len(Y)})")
    n_with = int((~np.isfinite(N.d_code)).sum())
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel(r"human $\Delta(h/H)$", fontsize=7); ax.set_ylabel(r"MATTER $\Delta(h/H)$", fontsize=7)
    err = (meas.d_code - meas.d_human).abs()
    ax.set_title(f"(a) level, median |err| {err.median():.3f}" if len(err) else "(a) level", fontsize=7)
    ax.text(0.03, 0.97, f"unreadable withheld: {n_with}/{len(N)}", transform=ax.transAxes, fontsize=6, va="top")
    ax.legend(fontsize=5.5, loc="lower right", frameon=False)
    out["a"] = dict(variant=variant, readable=len(Y), measured=len(meas), unreadable=len(N),
                    unreadable_withheld=n_with, median_abs_err=float(err.median()) if len(err) else None)


def panel_time(ax, pairs: pd.DataFrame | None, e5: dict | None, out: dict):
    if pairs is None or e5 is None:
        return _na(ax, "(b) needs 11_evaluate.py\n--gt-events output")
    d = (pairs.t_pred - pairs.t_gt).to_numpy() if len(pairs) else np.array([])
    ax.hist(d, bins=np.linspace(-0.5, 0.5, 11), color="#1f6fb2", edgecolor="white")
    ax.axvline(0, color="0.3", lw=0.8)
    t = e5["time"]
    med = t.get("median_abs_dt")
    ax.set_title(f"(b) time, matched {t['matched']}" + (f", median {med:.2f}s" if med is not None else ""), fontsize=7)
    ax.set_xlabel("MATTER $-$ expert time (s)", fontsize=7); ax.set_ylabel("events", fontsize=7)
    out["b"] = dict(matched=t["matched"], median_abs_dt=med, precision=t.get("P"), recall=t.get("R"))


def panel_funnel(ax, F: pd.DataFrame | None, C: pd.DataFrame | None, min_scenes: int, W_s: float, out: dict):
    if F is None or F.empty:
        return _na(ax, "(c) needs 25_theta_diag.py\nfunnel.csv")
    g = F[(F.W == W_s) | (F.W == str(W_s))].copy()
    g["ind"] = [IND_LABEL.get((m, p), f"{m} {p}") for m, p in zip(g.mat, g.proxy)]
    inds = list(dict.fromkeys(g.sort_values("ind").ind))
    pour = F[F.W.astype(str) == "pour"]
    stages = list(STAGE_LABEL)
    colors = ["#c6dbef", "#9ecae1", "#6baed6", "#2171b5"]
    yt, yl = [], []
    for k, ind in enumerate(inds):
        h = g[g.ind == ind].set_index("stage")
        for j, st in enumerate(stages):
            v = int(h.loc[st, "scenes"]) if st in h.index else 0
            y = k * (len(stages) + 1.2) + j
            ax.barh(y, v, color=colors[j], height=0.85)
            ax.text(v, y, f" {v}", va="center", fontsize=5)
        yt.append(k * (len(stages) + 1.2) + 1.5); yl.append(ind)
    if len(pour):
        y = len(inds) * (len(stages) + 1.2)
        v = int(pour.scenes.max())
        ax.barh(y, v, color="#08519c", height=0.85); ax.text(v, y, f" {v}", va="center", fontsize=5)
        yt.append(y); yl.append("pour bound")
    from matplotlib.patches import Patch
    ax.legend([Patch(color=c) for c in colors], [STAGE_LABEL[st] for st in stages], fontsize=5, frameon=False,
              loc="lower right", handlelength=1)
    ax.axvline(min_scenes, color="#d95f02", lw=0.9, ls="--")
    ax.text(min_scenes, 1.0, f"{min_scenes} scenes", color="#d95f02", fontsize=5.5, va="bottom", ha="center",
            transform=ax.get_xaxis_transform())
    ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=6); ax.invert_yaxis()
    ax.set_xlabel(f"independent CN scenes ({W_s}s windows)", fontsize=7)
    ttl = "(c) where evidence runs out"
    if C is not None and len(C):
        ttl += "\njudged: " + ", ".join(f"{r.subset} {r.evaluable_rate:.0%}" for r in C.itertuples())
    ax.set_title(ttl, fontsize=7)
    out["c"] = dict(funnel=g[["ind", "stage", "scenes", "windows"]].to_dict("records"),
                    pour_scenes=int(pour.scenes.max()) if len(pour) else None,
                    judged=C[["subset", "evaluable_rate"]].to_dict("records") if C is not None else None)


def panel_generators(ax, V: pd.DataFrame, events: dict, tau_c: float, trusted, out: dict):
    P = V[(V.subset == "P") & (V.split == "test")]
    if P.empty or not events:
        return _na(ax, "(d) needs rule events")
    cols = [(m, p) for m in ("rigid", "liquid") for p in SCOPE]
    gens = sorted(P.model.unique())
    M = np.zeros((len(gens), len(cols)))
    for i, gname in enumerate(gens):
        ids = P[P.model == gname].video_id
        for j, (m, p) in enumerate(cols):
            hit = [any(e.pattern == p and (e.material == m or (m == "liquid" and e.material.startswith("liquid")))
                       for e in trusted(events.get(v, []), tau_c)) for v in ids]
            M[i, j] = np.mean(hit) if len(hit) else np.nan
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=max(0.05, np.nanmax(M)), aspect="auto")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([p for _, p in cols], fontsize=5.5)
    ax.set_yticks(range(len(gens))); ax.set_yticklabels(gens, fontsize=5.5)
    ax.axvline(len(SCOPE) - 0.5, color="white", lw=1.5)
    ax.set_title("(d) test P videos with an event\nrigid | liquid", fontsize=7)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02).ax.tick_params(labelsize=5)
    out["d"] = dict(generators=gens, columns=[f"{m}:{p}" for m, p in cols], rate=M.round(4).tolist(),
                    n=[int((P.model == g).sum()) for g in gens])


def main():
    ap = parser(__doc__)
    ap.add_argument("--fusion-tag", default="cf")
    ap.add_argument("--variant", default="final", help="24_level_vs_human.py variant to draw in (a)")
    a, cfg = setup(ap)
    FT = f"_{a.fusion_tag}" if a.fusion_tag else ""
    R = wd(cfg, "results")
    rd = lambda f: pd.read_csv(f) if f.exists() else None
    W = rd(wd(cfg, "level_vs_human") / "windows.csv")
    pairs = rd(R / f"e5_pairs{FT}.csv")
    rep = json.load(open(R / f"test_report{FT}.json")) if (R / f"test_report{FT}.json").exists() else {}
    e5 = rep.get("events", {}).get("main_V1-V4")
    F = rd(wd(cfg, "theta_diag") / "funnel.csv")
    C = rd(R / f"registered_cascade_test{FT}.csv")
    V = videos(cfg)
    ev, tc = {}, 0.5
    if (R / "rule_events.pkl").exists():
        st = pickle.load(open(R / "rule_events.pkl", "rb"))
        ev, tc = st["events"].get("R-full", {}), st["chosen"]["R-full"]["tau_c"]
    from matter.engine.core import trusted

    fig, axs = plt.subplots(1, 4, figsize=(7.0, 1.9), gridspec_kw=dict(width_ratios=[1, 1, 1.25, 1.15]))
    out = {}
    panel_level(axs[0], W, a.variant, out)
    panel_time(axs[1], pairs, e5, out)
    panel_funnel(axs[2], F, C, cfg["engine"]["min_scenes_theta"], cfg["engine"]["windows"]["short"], out)
    panel_generators(axs[3], V, ev, tc, trusted, out)
    for ax in axs:
        ax.tick_params(labelsize=6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    o = R / "figures"
    o.mkdir(parents=True, exist_ok=True)
    fig.savefig(o / "results_row.pdf", bbox_inches="tight")
    fig.savefig(o / "results_row.png", dpi=250, bbox_inches="tight")
    json.dump(out, open(o / "results_row_data.json", "w"), indent=2, default=float)
    print("->", o / "results_row.pdf", "| panels drawn:", sorted(out))


if __name__ == "__main__":
    main()
