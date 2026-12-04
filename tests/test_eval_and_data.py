import numpy as np
import pandas as pd
from matter.eval.metrics import threshold_at_fpr, operating_point, match_events, scene_bootstrap, auroc, tpr_at_fpr_curve
from matter.data.index import scene_id, view_of
from matter.data.labels import statement_rules, split_statements
from matter.data.splits import scene_split, check_split


def test_threshold_at_fpr_never_exceeds_target_and_does_not_split_ties():
    neg = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1.0, 1.0])       # ties at 1.0 -> FPR 20% if thr=1.0
    assert threshold_at_fpr(neg, 0.10) == float("inf")
    neg = np.arange(20, dtype=float)
    thr = threshold_at_fpr(neg, 0.10)
    assert (neg >= thr).mean() <= 0.10 and thr == 18.0


def test_operating_point_reports_cn_and_hn_separately():
    y = np.array([1, 1, 0, 0, 0, 0])
    s = np.array([5, 1, 4, 0, 0, 0])
    sub = np.array(["P", "P", "HN", "HN", "CN", "CN"])
    op = operating_point(y, s, sub, 3)
    assert op["TPR"] == 0.5 and op["FPR_HN"] == 0.5 and op["FPR_CN"] == 0.0


def test_matching_maximises_matches_then_time_error():
    gt = [dict(video_id="a", t=1.0, pattern="V1"), dict(video_id="a", t=1.6, pattern="V1")]
    pred = [dict(video_id="a", t=1.3, pattern="V1"), dict(video_id="a", t=2.0, pattern="V1"),
            dict(video_id="a", t=1.31, pattern="V1")]
    r = match_events(gt, pred, 0.5, "time")
    assert r["TP"] == 2 and r["FP"] == 1 and r["FN"] == 0
    r = match_events(gt + [dict(video_id="b", t=1, pattern=None)], pred, 0.5, "time+pattern")
    assert r["unevaluable"] == 1


def test_scene_bootstrap_paired():
    rng = np.random.default_rng(0)
    n = 400
    y = rng.integers(0, 2, n)
    scenes = np.repeat(np.arange(100), 4)
    good = y + rng.normal(scale=0.6, size=n)
    bad = rng.normal(size=n)
    res, diffs = scene_bootstrap(auroc, y, {"good": good, "bad": bad}, scenes, n_boot=200)
    assert diffs[("good", "bad")]["reading"] == "supports"
    res, diffs = scene_bootstrap(auroc, y, {"seeds": [good, good + 0.01], "bad": bad}, scenes, n_boot=50)
    assert res["seeds"]["est"] > 0.7
    assert 0 <= tpr_at_fpr_curve(y, good) <= 1


def test_scene_id_and_view():
    assert scene_id("abc_i2v_a14b_processed_w.mp4") == "abc"
    assert scene_id("abc_processed_v") == "abc"
    assert scene_id("P25_106_112_f17182772fcb9436_i2v_a14b.mp4") == "P25_106_112_f17182772fcb9436"
    assert view_of("P06_108_67_af1_processed_s") == "ego" and view_of("abc_processed_s") == "exo"


def test_statement_rules():
    r = statement_rules("at 2.2s the iron block in the character's left hand suddenly disappears")
    assert r["conservation"] and "V1" in r["patterns"] and r["material"] == "rigid"
    r = statement_rules("water keeps flowing into the basin but the water level does not increase")
    assert "V6" in r["patterns"] and r["material"] == "liquid"
    assert len(split_statements("A happens at 1.2s; B happens at 3s. Then C appears suddenly")) == 3


def test_scene_split_no_leak_and_dev_out_of_test():
    rows = []
    for i in range(300):
        for m in "svkhw":
            rows.append(dict(video_id=f"{i}{m}", filename=f"sc{i}_processed_{m}", scene=f"sc{i}",
                             subset=["P", "HN", "CN"][i % 3]))
    v = pd.DataFrame(rows)
    dev = {f"sc{i}_processed_s" for i in range(0, 60)}
    sp = scene_split(v, dev_filenames=dev)
    c = check_split(sp)
    assert c["scene_leaks"] == 0 and c["dev_videos_in_test"] == 0
    frac = sp.groupby("split").size() / len(sp)
    assert abs(frac["test"] - 0.2) < 0.03
