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


def _series(vid, kind, rng, liquid_jump=False):
    from test_engine import make
    t_n = 24                                                   # 6 s at 4 fps
    q = np.ones(t_n) + rng.normal(0, 0.01, t_n)
    if kind == "drop":                                         # sudden vanish-like drop at 3 s
        q[12:] *= 0.4
    rig = make(vid, "rigid", q, seed=int(rng.integers(1e6)))
    lv = 0.5 + rng.normal(0, 0.005, t_n)
    if liquid_jump:                                            # v2 smoke: the level jumps up by itself at 3 s
        lv[12:] += 0.3
    liq = make(vid, "liquid", lv, seed=int(rng.integers(1e6)))
    liq = type(liq)(**{**liq.__dict__, "obj": "water#1"})
    T, H, W = 48, 240, 320                                     # 8 fps tracks for the PVBench re-implementation
    sz = np.repeat(np.sqrt(np.clip(q, 0.05, None)), 2)[:T] * 60
    box = np.c_[np.full(T, 100.0), np.full(T, 80.0), 100 + sz, 80 + sz]
    pvb = dict(boxes_px=[box], areas_px=(sz ** 2)[None, :], frame_area=float(H * W), id_switches=0)
    return dict(objs=[rig, liq], stats={"track_success": 1.0, "occlusion_ratio": 0.0, "unknown_ratio": 0.0,
                                        "bg_fail_ratio": 0.0}, duration=6.0, counts={}, pvb=pvb, relations=[],
                cut_v6_reference=[], timing={})


def _build(tmp_path, liquid_jump_p=False):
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
        jump = liquid_jump_p and r["subset"] == "P" and kind == "flat"
        save(_series(r["video_id"], kind, rng, jump), tmp_path / "series" / f"{r['video_id']}.pkl")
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
    return rows, gt


def _rave_inputs(tmp_path, rows, split, gt=True):
    """Expert times for the split's P videos (3 s) and M0 window scores peaking at 3 s (45 would write these)."""
    R = tmp_path / "results"
    P = [r for r in rows if r["split"] == split and r["subset"] == "P"]
    if gt:
        pd.DataFrame([dict(video_id=r["video_id"], t=3.0, pattern="V1", material="rigid", obj_cat="cup") for r in P]
                     ).to_csv(R / f"gt_events_{split}.csv", index=False)
    st = tmp_path / "statements_llm.pkl"
    if not st.exists():                                                # all P videos: one rigid V1 sentence each
        pd.DataFrame([dict(video_id=r["video_id"], llm_conservation="yes", llm_material="rigid", llm_patterns=["V1"],
                           llm_object="cup", statement=("between 2.8s and 3.2s the cup vanishes" if i % 2 else
                                                        "the cup suddenly disappears at 3.0s"))
                      for i, r in enumerate(rr for rr in rows if rr["subset"] == "P")]).to_pickle(st)
    from matter.eval.rave import windows
    w = []
    for r in P:
        for L in (1.0, 2.0):
            for t0, t1 in windows(6.0, L, 0.25):
                w.append(dict(video_id=r["video_id"], length=L, t0=t0, t1=t1, logit=-abs((t0 + t1) / 2 - 3.0)))
    pd.DataFrame(w).to_csv(R / f"m0_sw_{split}.csv", index=False)


def test_chain_after_measurement(tmp_path):
    rows, gt = _build(tmp_path)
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
    out = run("34_rule_effects.py")                                   # prereg §16 (exploratory)
    assert "matches rule_scores.pkl: True" in out
    E = pd.read_csv(tmp_path / "results" / "rule_effects_val.csv")
    assert {"ladder", "condition", "pattern_loo", "pattern_only", "flags"} <= set(E.view)
    loo = E[(E.view == "pattern_loo") & (E.task == "E3 P vs HN+CN") & (E.model == "R-full -V1")]
    assert len(loo) == 1 and loo.delta_lo.iloc[0] <= loo.delta.iloc[0] <= loo.delta_hi.iloc[0]
    out = run("35_viz.py", "--per-group", "2")                          # A/B figures and P cards (no raw here)
    viz = tmp_path / "results" / "viz"
    assert (viz / "score_shift_val.png").exists() and (viz / "closeness_val.png").exists()
    Vz = pd.read_csv(viz / "viz_videos_val.csv")
    assert {"r_M0", "r_M4", "d_rank", "verdict", "rho_trusted"} <= set(Vz.columns)
    assert len(list((viz / "cards").glob("P_*.png"))) >= 4
    out = run("36_final_table.py", "--v1", str(tmp_path), "--v1b", str(tmp_path))   # prereg §17 (same run as both)
    F = pd.read_csv(tmp_path / "results" / "final_table_val.csv")
    assert {"R-pvb", "R-full (v1)", "R-exist (v1b)"} <= set(F.model) and "adoption (prereg §17)" in out
    assert (tmp_path / "results" / "relation_counts_val.csv").exists()
    out = run("41_scene_pairs.py")                                       # prereg §19: counts only (no P/rigid here)
    assert (tmp_path / "results" / "pairs" / "pair_counts.csv").exists()
    _rave_inputs(tmp_path, rows, "val")                                  # prereg §19: RAVE A/B/C on val
    out = run("44_rave_eval.py", "--v1", str(tmp_path), "--v1b", str(tmp_path))
    R_ = tmp_path / "results"
    A = pd.read_csv(R_ / "rave_detection_val.csv")
    assert {"AUROC", "recall at the rule's FPR"} <= set(A.view) and "M0" in set(A.model)
    T = pd.read_csv(R_ / "rave_time_val.csv")
    assert T.method.str.startswith("M0-sw").any() and (T.hit.between(0, 1)).all()
    rule = json.load(open(R_ / "m0_sw_rule.json"))
    assert rule["length"] == 1.0 and rule["rule"] == "max"               # the synthetic peak sits at 3 s
    assert T[T.method.str.startswith("M0-sw") & (T.tol == 0.5)].hit.iloc[0] == 1.0
    assert T.method.str.startswith("constant (3.00s").any() and (T.method == "unverified track end/start").any()
    CC = pd.read_csv(R_ / "rave_caption_ceiling_val.csv")
    assert set(CC.status) == {"object in caption"}
    thr = json.load(open(R_ / "rave_thresholds.json"))
    assert "E3' vs HN+CN" in thr and "M0 seed-mean (flag)" in thr
    CND = pd.read_csv(R_ / "rave_time_conditional_val.csv")
    assert {"hit_given_flagged", "flagged", "fpr_matched"} <= set(CND.columns) and len(CND) >= 4
    Dd = pd.read_csv(R_ / "rave_time_diff_val.csv")
    assert {"all RAVE videos", "videos both flag"} <= set(Dd.on)
    run("44_rave_eval.py", "--v1", str(tmp_path), "--sheet", "--n", "30")
    n_rave = sum(r["subset"] == "P" and r["split"] in ("val", "test") for r in rows)
    assert len(pd.read_csv(R_ / "rave_check30.csv")) == min(30, n_rave)
    r = py(str(ROOT / "scripts" / "44_rave_eval.py"), *S, "--v1", str(tmp_path), "--v1b", str(tmp_path), "--split", "test")
    assert r.returncode != 0 and "after the freezes" in (r.stdout + r.stderr)
    run("31_scale_stats.py", "--level-marks", str(tmp_path / "none.csv"))
    run("26_registered_analyses.py", "--freeze", "test", "--fusion-tag", "cf")
    gtf = str(tmp_path / "results" / "gt_events_test.csv")
    run("11_evaluate.py", "--fusion-tag", "cf", "--gt-events", gtf, "--require-e5")
    run("11_evaluate.py", "--gt-events", gtf, "--require-e5")
    run("26_registered_analyses.py", "--split", "test", "--fusion-tag", "cf")
    run("18_sensitivity.py")
    _rave_inputs(tmp_path, rows, "test", gt=False)                     # prereg §19 on test, after the freeze
    run("44_rave_eval.py", "--v1", str(tmp_path), "--v1b", str(tmp_path), "--split", "test")
    assert (tmp_path / "results" / "rave_time_test.csv").exists()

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


def test_chain_v2_self_tolerance(tmp_path):
    """run_v2.sh's steps with engine.liquid_tolerance=self: liquids get no dataset θ here (too few scenes), so every
    liquid judgment comes from the within-video tolerance; the self-refilling P liquids must be found."""
    import pickle
    _build(tmp_path, liquid_jump_p=True)
    S = ["--set", f"paths.work={tmp_path}", "engine.min_scenes_theta=10", "engine.min_windows_theta=50",
         "engine.min_scenes_other=5", "fusion.epochs=3", "eval.bootstrap=20", "measure.level_proxy=volume",
         "engine.liquid_tolerance=self"]

    def run(script, *args):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *S, *args], capture_output=True,
                           text=True, cwd=ROOT)
        assert r.returncode == 0, f"{script} {args}\n{r.stdout[-1500:]}\n{r.stderr[-3000:]}"
        return r.stdout

    run("06_calibrate.py", "--secondary")
    th = pickle.load(open(tmp_path / "calib" / "thresholds_mat.pkl", "rb"))
    assert th.self_k and all(np.isfinite(v) for v in th.self_k.values())
    run("25_theta_diag.py")
    run("07_run_rules.py")
    ev = pickle.load(open(tmp_path / "results" / "rule_events.pkl", "rb"))["events"]
    flat = [e for d in ev.values() for v in d.values() for e in v]        # setting -> video -> events
    from matter.pipeline import load
    jumped = set()
    for f in (tmp_path / "series").glob("*.pkl"):
        q = [o for o in load(f)["objs"] if o.material == "liquid"][0].q
        if np.nanmedian(q[12:]) - np.nanmedian(q[:12]) > 0.15:
            jumped.add(f.stem)
    ev2 = [e for e in flat if e.material == "liquid" and e.pattern == "V2" and e.source == "continuous"]
    hit = {e.video_id for e in ev2} & jumped
    # here the synthetic CN liquids are plentiful, so liquids also get a dataset θ and v1's Q1 filter, which erases
    # some noisy pre-jump samples; the self-tolerance path itself is checked in test_liquid_v2
    assert len(jumped) >= 10 and len(hit) / len(jumped) >= 0.7, (len(hit), len(jumped))   # most refills are found
    r_in = np.median([e.r for e in ev2 if e.video_id in jumped])           # excess over the tolerance
    r_out = [e.r for e in ev2 if e.video_id not in jumped]                  # 1%-level windows of calm videos
    assert not r_out or r_in > 5 * max(r_out), (r_in, max(r_out))
    run("08_build_features.py")
    run("10_train_fusion.py", "--task", "e3", "--vfeat-tag", "cf")
    run("10b_late_fusion.py", "--task", "e3", "--vfeat-tag", "cf")
    run("26_registered_analyses.py", "--split", "val", "--fusion-tag", "cf")
    T = pd.read_csv(tmp_path / "results" / "registered_auroc_val_cf.csv")
    assert {"M4", "M4-late"} <= set(T.model)
    # prereg §15 script on a fake 200-sheet: 30 statements over train/val/test videos
    vids = [f"v{i}" for i in range(1, 240, 8)]
    K = pd.DataFrame(dict(id=range(1, len(vids) + 1), statement=[f"s{i} at 3.0s" for i in range(len(vids))],
                          video_id=vids))
    K.to_csv(tmp_path / "results" / "label_check_200_key.csv", index=False)
    H = pd.DataFrame({"no": K.id, "사람_보존위반": ["Y" if i % 3 == 1 else "N" for i in range(1, 240, 8)],
                      "사람_패턴": ["V2" if i % 3 == 1 else "" for i in range(1, 240, 8)], "statement": K.statement})
    H.to_csv(tmp_path / "human.csv", index=False, encoding="utf-8-sig")
    out = run("33_human_subset.py", "--human", str(tmp_path / "human.csv"))
    assert "violation rate Y-N" in out
    R = pd.read_csv(tmp_path / "results" / "human200_trainval.csv")
    assert len(R) == sum(int(v[1:]) < 200 for v in vids) and set(R.verdict) <= set(
        ["violation", "consistent", "no_theta", "unobserved", "untracked"])
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "33_human_subset.py"), *S, "--human",
                        str(tmp_path / "human.csv"), "--split", "test"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode != 0 and "freeze" in r.stderr + r.stdout              # test only after the freeze
