import numpy as np
import pandas as pd
from matter.context import FEATURES, GROUPS
from matter.pilot import (PilotModel, rule_v1b, candidate_metrics, event_metrics, tau_fp_per_video, shuffle_groups,
                          scene_bootstrap, fit_logistic)


def fake_table(n=400, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
    for b in ("depth_missing", "occluder_missing", "reseg_missing", "hand_missing", "flow_missing", "returns_post", "container_pre"):
        df[b] = (rng.random(n) < 0.3).astype(float)
    df["ov_at"] = rng.random(n); df["ov_post_mean"] = rng.random(n); df["reseg_max"] = rng.random(n)
    df["border_dist"] = rng.random(n) * 0.3; df["outward_motion"] = rng.normal(size=n); df["run_len_pre"] = rng.random(n) * 3
    df["kind"] = rng.choice(["D", "A", "R"], n, p=[0.6, 0.3, 0.1])
    df["video_id"] = [f"v{i // 8}" for i in range(n)]
    df["scene"] = [f"s{i // 16}" for i in range(n)]
    df["subset"] = [("CN" if (i // 8) % 3 == 0 else "P" if (i // 8) % 3 == 1 else "HN") for i in range(n)]
    df["model"] = rng.choice(["sora", "veo"], n)
    df["label"] = "normal"
    viol = (df.subset == "P") & (rng.random(n) < 0.3)
    df.loc[viol, "label"] = "violation"
    df.loc[viol, "ov_at"] = 0.0; df.loc[viol, "reseg_max"] = 0.05          # make violations separable
    df.loc[(df.subset == "P") & ~viol & (rng.random(n) < 0.2), "label"] = "unknown"
    df["cause"] = np.where(df.label == "normal", rng.choice(["occlusion_return", "exit", "carried", "tracker_miss", "other"], n), "")
    df["t"] = rng.random(n) * 5; df["t_c"] = df["t"]; df["t_v"] = df["t"]
    df["prompt"] = "bowl"; df["prompt_norm"] = "bowl"; df["prompt_group"] = "bowl"
    df["gt_idx"] = np.where(viol, 0, -1); df["track"] = 0; df["t_native"] = df.t * 8
    for ty in ("D", "A", "R"):
        df[f"is_{ty}"] = (df.kind == ty).astype(float)
    gts = {v: [(float(df[(df.video_id == v) & viol].t.iloc[0]), float(df[(df.video_id == v) & viol].t.iloc[0]), frozenset({"V1"}), frozenset({"bowl"}))]
           for v in df[viol].video_id.unique()}
    return df, gts


def test_models_fit_score_save_load(tmp_path):
    df, gts = fake_table()
    tr, va = df[df.scene.isin([f"s{i}" for i in range(0, 20)])], df[~df.scene.isin([f"s{i}" for i in range(0, 20)])]
    for name in ["diag_gauss", "shrink_gauss", "gmm", "history_only", "supervised", "missing_only", "type_len_only"]:
        feats = {"history_only": ["run_len_pre", "speed_pre", "area_ref", "n_same_noun_alive"],
                 "missing_only": ["depth_missing", "occluder_missing", "reseg_missing", "hand_missing", "flow_missing"],
                 "type_len_only": ["is_D", "is_A", "is_R", "run_len_pre", "gap_len"]}.get(name, FEATURES)
        m = PilotModel(name, feats, seed=0).fit(tr, tr.label.values)
        s = m.score(va)
        assert s.shape == (len(va),) and np.isfinite(s).all()
        m.save(tmp_path / f"{name}.joblib")
        m2 = PilotModel.load(tmp_path / f"{name}.joblib")
        assert np.allclose(m2.score(va), s, atol=1e-6)
        if name in ("supervised",):
            assert m.info["converged"] or m.info["n_iter"] > 10
            assert len(m.log) >= 1 and "objective" in m.log[0]
    ok, sc = rule_v1b(va)
    assert ok.dtype == bool and sc.shape == (len(va),)


def test_metrics_and_controls():
    df, gts = fake_table()
    m = PilotModel("supervised", FEATURES).fit(df, df.label.values)
    s = m.score(df)
    cn = df.subset.values == "CN"
    tau = tau_fp_per_video(s[cn], df.video_id.values[cn], 0.1)
    assert (s[cn] > tau).sum() / df[cn].video_id.nunique() <= 0.1 + 1e-9
    cm = candidate_metrics(df, s, tau)
    assert cm["auroc_viol_vs_cn"] > 0.8 and cm["n_violation"] > 0
    em = event_metrics(df, s, tau, gts, None)
    assert 0 <= em["joint_ap"] <= 1 and em["candidate_recall"] == 1.0 and em["object_coverage"] == 1.0
    sh = shuffle_groups(df, ["spatial"], seed=1)
    assert not np.allclose(sh.ov_at.values, df.ov_at.values)
    assert np.allclose(sh.run_len_pre.values, df.run_len_pre.values)
    mean, lo, hi = scene_bootstrap(df, s, lambda d, ss: candidate_metrics(d, ss, tau)["auroc_viol_vs_cn"], n=30)
    assert lo <= mean <= hi


def test_fit_logistic_logs():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3)); y = (X[:, 0] > 0).astype(float)
    log = []
    coef, b, info = fit_logistic(X, y, log=log)
    assert coef[0] > 0 and info["objective_final"] < info["objective_init"] and len(log) > 0
