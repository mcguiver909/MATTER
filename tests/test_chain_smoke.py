"""Smoke test of the analysis chain after measurement (12/08): 06 → 25 → 07 → 08 → 10 (cf and plain) → 10b →
26 val → 31 → freeze → 11 test (cf and plain, with E5) → 26 test → 18, on synthetic series. Checks that every step
runs on the files the previous step wrote and that the outputs the paper needs exist. No real data, no perception
models (08 without --caption)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))


def _series(vid, kind, rng):
    from test_engine import make
    t_n = 24                                                   # 6 s at 4 fps
    q = np.ones(t_n) + rng.normal(0, 0.01, t_n)
    if kind == "drop":                                         # sudden vanish-like drop at 3 s
        q[12:] *= 0.4
    rig = make(vid, "rigid", q, seed=int(rng.integers(1e6)))
    lv = 0.5 + rng.normal(0, 0.005, t_n)
    liq = make(vid, "liquid", lv, seed=int(rng.integers(1e6)))
    liq = type(liq)(**{**liq.__dict__, "obj": "water#1"})
    T, H, W = 48, 240, 320                                     # 8 fps tracks for the PVBench re-implementation
    sz = np.repeat(np.sqrt(np.clip(q, 0.05, None)), 2)[:T] * 60
    box = np.c_[np.full(T, 100.0), np.full(T, 80.0), 100 + sz, 80 + sz]
    pvb = dict(boxes_px=[box], areas_px=(sz ** 2)[None, :], frame_area=float(H * W), id_switches=0)
    return dict(objs=[rig, liq], stats={"track_success": 1.0, "occlusion_ratio": 0.0, "unknown_ratio": 0.0,
                                        "bg_fail_ratio": 0.0}, duration=6.0, counts={}, pvb=pvb, relations=[],
                cut_v6_reference=[], timing={})


def test_chain_after_measurement(tmp_path):
    from matter.pipeline import save
    rng = np.random.default_rng(0)
    rows = []
    for i in range(240):
        split = "train" if i < 160 else ("val" if i < 200 else "test")
        sub = ["CN", "P", "HN"][i % 3]
        rows.append(dict(video_id=f"v{i}", filename=f"v{i}.mp4", video_path=f"/x/v{i}.mp4", scene=f"s{i}",
                         model=["sora", "wan"][i % 2], view="third", subset=sub, split=split, has_glitches=int(sub != "CN"),
                         materials_llm="rigid" if sub == "P" else "", patterns_llm="V1" if sub == "P" else "",
                         caption="a cup on a table"))
    V = pd.DataFrame(rows)
    V.to_pickle(tmp_path / "videos.pkl")
    for r in rows:
        kind = "drop" if r["subset"] == "P" and rng.random() < 0.7 else "flat"
        save(_series(r["video_id"], kind, rng), tmp_path / "series" / f"{r['video_id']}.pkl")
    (tmp_path / "features").mkdir()
    ids = np.array(V.video_id, object)
    y = (V.subset == "P").to_numpy(float)
    for name in ("videomae_e3_cf", "videomae_e3"):
        v = rng.normal(size=(len(V), 768)).astype(np.float32)
        v[:, 0] += y * 0.8                                         # weak appearance signal
        np.savez(tmp_path / "features" / f"{name}.npz", ids=ids, v=v)
    (tmp_path / "results").mkdir()
    gt = [dict(video_id=r["video_id"], t=3.0, pattern="V1", material="rigid", obj_cat="obj", complete=True)
          for r in rows if r["split"] == "test" and r["subset"] == "P"]
    pd.DataFrame(gt).to_csv(tmp_path / "results" / "gt_events_test.csv", index=False)

    S = ["--set", f"paths.work={tmp_path}", "engine.min_scenes_theta=10", "engine.min_windows_theta=50",
         "engine.min_scenes_other=5", "fusion.epochs=3", "eval.bootstrap=20"]
    py = lambda *args: subprocess.run([sys.executable, *args], capture_output=True, text=True, cwd=ROOT)

    def run(script, *args):
        r = py(str(ROOT / "scripts" / script), *S, *args)
        assert r.returncode == 0, f"{script} {args}\n{r.stdout[-1500:]}\n{r.stderr[-3000:]}"
        return r.stdout

    run("06_calibrate.py", "--secondary")
    run("25_theta_diag.py")
    run("07_run_rules.py")
    run("08_build_features.py")
    run("10_train_fusion.py", "--task", "e3", "--vfeat-tag", "cf")
    out = run("10b_late_fusion.py", "--task", "e3", "--vfeat-tag", "cf")
    assert "M4-late seed 0: val AUROC" in out
    run("10_train_fusion.py", "--task", "e3")
    run("26_registered_analyses.py", "--split", "val", "--fusion-tag", "cf")
    run("31_scale_stats.py", "--level-marks", str(tmp_path / "none.csv"))
    run("26_registered_analyses.py", "--freeze", "test", "--fusion-tag", "cf")
    gtf = str(tmp_path / "results" / "gt_events_test.csv")
    run("11_evaluate.py", "--fusion-tag", "cf", "--gt-events", gtf, "--require-e5")
    run("11_evaluate.py", "--gt-events", gtf, "--require-e5")
    run("26_registered_analyses.py", "--split", "test", "--fusion-tag", "cf")
    run("18_sensitivity.py")

    R = tmp_path / "results"
    fus = pd.read_pickle(R / "fusion_scores_e3_cf.pkl")
    assert {"M0", "M4", "M4-late", "M4-Unknown", "M4-I", "M4-mat", "M4-late-mat", "M4-late-I", "M4-late-V6",
            "M4-late-Unknown"} <= set(fus.model)
    rep = json.load(open(R / "test_report_cf.json"))
    e5 = rep["events"]["main_V1-V4"]["time"]
    assert e5["N_gt"] == len(gt) and "median_abs_dt" in e5
    assert (R / "e5_pairs_cf.csv").exists() and (R / "test_report.json").exists()
    frozen = next(R.glob("frozen_test"))
    man = json.load(open(frozen / "MANIFEST.json"))["files"]
    names = {Path(m["file"]).name for m in man}
    assert {"fusion_scores_e3_cf.pkl", "fusion_scores_e3.pkl", "m4_late_e3_cf.csv", "rule_scores.pkl"} <= names
    F = pd.read_csv(next(tmp_path.rglob("funnel.csv")))
    assert {"all_windows", "both_ends_measured"} <= set(F.stage)
    for tag in ("val_cf", "test_cf"):
        T = pd.read_csv(R / f"registered_auroc_{tag}.csv")
        assert "M4-late" in set(T.model) and "R-mat-obs" in set(T.model)
        assert "P material (LLM label): rigid" in set(T.stratum) and "R-full evaluable (same set)" in set(T.stratum)
        C = pd.read_csv(R / f"registered_cascade_{tag}.csv")
        assert len(C) > 0
    sc = pd.read_csv(R / "scale_stats.csv").set_index("unit")["count"]
    assert sc["generated videos"] == 240 and sc["object tracks: rigid"] == 240
    assert "E3/full: M4-late - M0" in rep["paired"] and "E3/full: M4-late - M4-late-Unknown" in rep["paired"]
