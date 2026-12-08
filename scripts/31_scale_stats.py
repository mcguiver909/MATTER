"""Scale of the study, counted per unit ("what was counted as one"), for the Data section and the appendix table.

Units: generated videos, source scenes, generators, expert statements; videos selected / tracked; frames tracked;
object tracks by material; measured samples; windows with a measurement at both ends (W = 0.5 s and 1.5 s, step W);
detected interactions by kind; discrete existence/count candidates; human checks.

Every count names its unit so that windows are never read as independent samples: windows and tracks come from
videos, and videos from source scenes (the independent unit of the splits).

Counts of outputs that depend on labels or rule results (events, Unknown videos) use train + val only, unless
--include-test is given; give it only after the registered test run (run_chain.sh mon, step test_once).
Reads saved outputs only; writes work/results/scale_stats.{csv,json}. Not part of run_chain.sh."""
import json
import pickle
from collections import Counter

import numpy as np
import pandas as pd
from _common import parser, setup, videos, load_all_series, wd

p = parser(__doc__)
p.add_argument("--include-test", action="store_true", help="also count events / Unknown on test (after test_once)")
p.add_argument("--level-marks", default="data/level_marks_Hyejin_Kang.csv")
a, cfg = setup(p)


def find_key(d, key, default=None):
    if isinstance(d, dict):
        if key in d:
            return d[key]
        for v in d.values():
            r = find_key(v, key, None)
            if r is not None:
                return r
    return default


rows = []


def add(group, unit, n, note=""):
    rows.append(dict(group=group, unit=unit, count=(None if n is None else (int(n) if float(n).is_integer() else float(n))),
                     note=note))


V = videos(cfg)
add("population", "generated videos", len(V), "Physion-Eval release (corrupted files removed)")
add("population", "source scenes", V["scene"].nunique())
add("population", "generators", V["model"].nunique(), ", ".join(sorted(map(str, V["model"].unique()))))
for s, n in V["subset"].value_counts().items():
    add("population / subset", f"videos in {s}", n)

ids = [v for v in V.video_id]
S = load_all_series(cfg, ids)
proc = V[V.video_id.isin(S)]
add("processed", "videos with measurement output (tracked)", len(proc))
add("processed", "source scenes of tracked videos", proc["scene"].nunique())
for sp, n in proc["split"].value_counts().items():
    add("processed / split", f"tracked videos in {sp}", n)
for (sp, s), n in proc.groupby(["split", "subset"]).size().items():
    add("processed / split x subset", f"{sp} {s}", n)

sam_fps = float(find_key(cfg, "sam_fps", 8))
meas_fps = float(find_key(cfg.get("measure", {}), "fps", 4))
dur = np.array([float(d.get("duration", np.nan)) for d in S.values()])
add("processed", "video seconds", round(np.nansum(dur), 1))
add("processed", "frames tracked (duration x SAM fps)", round(np.nansum(dur) * sam_fps), f"SAM at {sam_fps:g} fps")
add("processed", "frames measured (duration x measurement fps)", round(np.nansum(dur) * meas_fps),
    f"depth / flow / measurement at {meas_fps:g} fps")

TOOLS = {"hand", "sponge", "cloth", "rag", "towel", "knife", "faucet", "stream of liquid"}
Ws = cfg["engine"]["windows"]
tracks, samples, wins, rels, discs = Counter(), Counter(), Counter(), Counter(), Counter()


def both_ends(s, W):
    ts = np.asarray(s.t, float)
    if len(ts) < 2:
        return 0
    starts = np.arange(ts[0], ts[-1] - W + 1e-9, W)
    if len(starts) == 0:
        return 0
    ok = np.isfinite(np.asarray(s.q, float))
    i = np.clip(np.searchsorted(ts, starts), 0, len(ts) - 1)
    j = np.clip(np.searchsorted(ts, starts + W), 0, len(ts) - 1)
    return int(np.sum(ok[i] & ok[j]))


for d in S.values():
    for s in d["objs"]:
        name = s.obj.split("#")[0]
        if name in TOOLS:
            tracks["tool / hand (context only)"] += 1
            continue
        m = s.material
        tracks[m] += 1
        samples[m] += int(np.isfinite(np.asarray(s.q, float)).sum())
        for k, W in Ws.items():
            wins[(m, W)] += both_ends(s, float(W))
        for r in s.rels:
            rels[r.kind] += 1
        for dc in s.disc:
            discs[dc.kind] += 1
for m, n in sorted(tracks.items()):
    add("measurement", f"object tracks: {m}", n)
add("measurement", "object tracks: all scene objects", sum(n for m, n in tracks.items() if not m.startswith("tool")))
for m, n in sorted(samples.items()):
    add("measurement", f"measured samples (finite proxy): {m}", n)
for (m, W), n in sorted(wins.items()):
    add("measurement", f"windows with both ends measured: {m}, W = {W:g} s", n, "step = W; windows are not independent")
for k, n in sorted(rels.items()):
    add("interactions", f"detected interaction spans: {k}", n, "object-level; one pour can touch two objects")
for k, n in sorted(discs.items()):
    add("interactions", f"existence / count candidates: {k}", n)

# calibration evidence (written by 06 / 25)
f = wd(cfg, "results") / "theta_diag" / "funnel.csv"
if f.exists():
    F = pd.read_csv(f)
    add("calibration", "evidence funnel rows (see theta_diag/funnel.csv)", len(F))

# rule outputs: events and Unknown videos (labels / results -> train+val unless --include-test)
splits = {"train", "val", "test"} if a.include_test else {"train", "val"}
keep = set(proc[proc["split"].isin(splits)].video_id)
f = wd(cfg, "results") / "rule_events.pkl"
if f.exists():
    from matter.engine.core import trusted
    RE = pickle.load(open(f, "rb"))
    E, chosen = RE["events"], RE.get("chosen", {})
    for name in ("R-full", "R-agn"):
        if name not in E or name not in chosen:
            continue
        tc = chosen[name]["tau_c"]                      # events counted as the engine reports them: trusted at τ_C
        ev = [e for v, es in E[name].items() if v in keep for e in trusted(es, tc)]
        add("rule outputs", f"{name} trusted events at tau_C={tc} ({'+'.join(sorted(splits))})", len(ev))
        for pat, n in sorted(Counter(e.pattern for e in ev).items()):
            add("rule outputs", f"{name} events {pat} ({'+'.join(sorted(splits))})", n)
f = wd(cfg, "results") / "rule_scores.pkl"
if f.exists():
    R = pd.read_pickle(f)
    R = R[R.video_id.isin(keep)]
    for m, g in R.groupby("model"):
        if m in ("R-full", "R-agn", "R-mat", "R-mat-obs", "R-pvb"):
            add("rule outputs", f"{m}: videos with Unknown ({'+'.join(sorted(splits))})", int(g["unknown"].sum()),
                f"of {len(g)}")

# human checks
from pathlib import Path
for name, path in (("expert-sentence label check (author)", "docs/label_check_40_hyejin.csv"),):
    if Path(path).exists():
        add("human checks", name, len(pd.read_csv(path)), "sentences")
if Path(a.level_marks).exists():
    M = pd.read_csv(a.level_marks)
    add("human checks", "level-mark rows (container bottom / rim / surface)", len(M), "development set")
f = wd(cfg, "results") / "gt_events_test.csv"
if f.exists() and a.include_test:
    add("human checks", "expert-timed test events (E5 ground truth)", len(pd.read_csv(f)))

out = pd.DataFrame(rows)
out.to_csv(wd(cfg, "results") / "scale_stats.csv", index=False)
json.dump(rows, open(wd(cfg, "results") / "scale_stats.json", "w"), indent=1, default=str)
pd.set_option("display.width", 200, "display.max_colwidth", 80, "display.max_rows", 500)
print(out.to_string(index=False))
