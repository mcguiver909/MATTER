"""12/11 measurement adoption by the pre-registered human criteria (12/07 §7.1), mechanically, no hand tuning.

Re-measures only the videos of the marked windows (windows_key.csv) under each variant, then adopts the
switches one at a time, each judged against the set adopted so far (24_level_vs_human.adoption):
  start  M4 channel separation (registered as required, §7.2) with the old CLIP material
  1. M1  reviewed noun table for material      measure.material_source=noun_table
  2. M3  depth occlusion                        measure.occlusion_depth=true
  3. M2  observability                          measure.observability=true
Writes work/measure_choice.txt (the --set tokens for 05_remeasure) and work/level_vs_human/adoption.csv.

  python scripts/27_choose_measure.py $S --marks work/level_windows/level_marks_Hyejin_Kang.csv --workers 8
"""
from __future__ import annotations
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
import pandas as pd
from _common import parser, setup, work_dir, wd

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("lvh", HERE / "24_level_vs_human.py")
lvh = importlib.util.module_from_spec(_s)
_s.loader.exec_module(lvh)

START = ("m4", ["measure.material_source=clip", "measure.level_channel_split=true"])
STEPS = [("M1", "measure.material_source=noun_table"), ("M3", "measure.occlusion_depth=true"),
         ("M2", "measure.observability=true")]


def merge(sets: list[str], tok: str) -> list[str]:
    k = tok.split("=")[0]
    return [x for x in sets if x.split("=")[0] != k] + [tok]


def greedy(evaluate, start=START, steps=STEPS):
    """evaluate(name, tokens) -> metrics dict. Returns (chosen tokens, rows)."""
    name0, cur = start
    best = evaluate(name0, cur)
    rows = [dict(step="start", variant=name0, decision="base", **best)]
    for lab, tok in steps:
        cand = merge(cur, tok)
        adopted = [r["step"] for r in rows[1:] if r["decision"] == "adopt"]
        m = evaluate("_".join([name0] + adopted + [lab]), cand)
        dec = lvh.adoption(best, m)
        rows.append(dict(step=lab, variant=" ".join(cand), decision=dec, **m))
        if dec == "adopt":
            cur, best = cand, m
    return cur, rows


def main():
    ap = parser(__doc__)
    ap.add_argument("--marks", nargs="+", required=True)
    ap.add_argument("--key", default="level_windows/windows_key.csv")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--raw", default="raw")
    a, cfg = setup(ap)
    kf = Path(a.key) if Path(a.key).exists() else wd(cfg, a.key)
    key = pd.read_csv(kf)
    ex, zr = set(lvh.EXCLUDE.split(",")), set(lvh.ZERO.split(","))
    marks, _ = lvh.combine_markers([lvh.clean_marks(pd.read_csv(f, encoding="utf-8-sig"), ex, zr) for f in a.marks])
    df0 = marks.merge(key, on="wid", how="left", validate="one_to_one")
    base_set = [x for x in a.set]

    def evaluate(name, toks):
        out = f"series_adopt_{name}"
        cmd = [sys.executable, str(HERE / "05_remeasure.py"), "--config", a.config, "--raw", a.raw, "--out", out,
               "--workers", str(a.workers), "--ids", str(kf), "--note", f"12/11 adoption {name}",
               "--set", *base_set, *toks]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f"remeasure {name} failed:\n{r.stdout[-1500:]}\n{r.stderr[-3000:]}")
        cache, ser = {}, work_dir(cfg, out)
        df = df0.copy()
        res = [lvh.code_delta_series(k, ser, cache) for _, k in df.iterrows()]
        df["d_code"] = [x[0] for x in res]
        m = lvh.metrics(df)
        print(f"{name:22s} recall {m['recall_n']:>6s}  false {m['false_out_n']:>6s}  "
              f"med|Δerr| {m['med_abs_err']:.4f} (n={m['n_both']})", flush=True)
        return m

    key_m = lvh.metrics(df0.assign(d_code=df0.apply(lvh.code_delta_key, axis=1)))
    print(f"{'key (v3, mixed)':22s} recall {key_m['recall_n']:>6s}  false {key_m['false_out_n']:>6s}  "
          f"med|Δerr| {key_m['med_abs_err']:.4f} (n={key_m['n_both']})  [reference only]")
    chosen, rows = greedy(evaluate)
    o = wd(cfg, "level_vs_human")
    o.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([dict(step="reference", variant="key (v3)", decision="-", **key_m)] + rows).to_csv(
        o / "adoption.csv", index=False)
    (work_dir(cfg) / "measure_choice.txt").write_text(" ".join(chosen) + "\n")
    json.dump(dict(chosen=chosen, rows=rows), open(o / "adoption.json", "w"), indent=2, default=float)
    print("adopted:", " ".join(chosen), "->", work_dir(cfg) / "measure_choice.txt")


if __name__ == "__main__":
    main()
