"""Audit tests for the MATTER pilot (12/12). They call the production functions in matter/context.py and
matter/pilot.py on synthetic raw caches with hand-computable expectations. Tests named test_issue_* are expected to
FAIL on commit 4af0d4a if the issue is real (they assert the CORRECT behaviour); test_ok_* should pass.
Run:  MATTER_REPO=~/ghj/matter python -m pytest -q -p no:cacheprovider test_audit_pilot.py
      (or put the file under <repo>/tests/audit/; the repository root is then found automatically)
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import os
def _find_repo():
    if os.environ.get("MATTER_REPO"):
        return Path(os.environ["MATTER_REPO"]).expanduser().resolve()
    for d in Path(__file__).resolve().parents:
        for c in (d, d / "mcguiver909" / "matter"):
            if (c / "matter" / "context.py").exists():
                return c
    raise RuntimeError("set MATTER_REPO to the repository root")
REPO = _find_repo()
sys.path.insert(0, str(REPO))

from matter.context import candidates_and_context, match_gt, FEATURES, GROUPS, MISSING_BITS  # noqa: E402
from matter.pilot import (PilotModel, fit_logistic, evidence_reliability, selective_metrics, event_metrics,  # noqa: E402
                          tau_fp_per_video, candidate_metrics, _sigmoid)
from matter.perception.linking import link_tracks  # noqa: E402

H, W, FPS = 30, 40, 8.0
CFG = {"measure": {"min_object_area": 0.001, "geo_front_margin": 0.03, "geo_max_gap": 6}}


def track(prompt, oid, boxes, T, area_override=None):
    area = np.zeros(T, np.float32)
    box = np.full((T, 4), np.nan, np.float32)
    masks = {}
    for t, (x, y, w, h) in boxes.items():
        m = np.zeros((H, W), bool)
        m[int(round(y * H)):int(round((y + h) * H)), int(round(x * W)):int(round((x + w) * W))] = True
        masks[t], area[t], box[t] = m, m.mean(), (x, y, w, h)
    if area_override:
        for t, a in area_override.items():
            area[t] = a
    return dict(prompt=prompt, obj_id=oid, area=area, box=box, masks=masks, link_score=np.ones(T, np.float32),
                c_trk=np.ones(T, np.float32), prob=np.ones(T, np.float32), tracker_prob=np.ones(T, np.float32))


def raw(tracks, T, S_idx, flow_fn=None, recheck=None, depth=2.0):
    pts = [np.zeros((H, W, 3), np.float16) + np.float16(depth) for _ in S_idx]
    valid = [np.ones((H, W), bool) for _ in S_idx]
    flows = [np.zeros((H, W, 2), np.float16) for _ in range(len(S_idx) - 1)]
    if flow_fn:
        for i in range(len(S_idx) - 1):
            flows[i] = flow_fn(int(S_idx[i]), int(S_idx[i + 1])).astype(np.float16)
    return dict(fps=FPS, n_native=T, tracks=tracks, frame_idx=np.asarray(S_idx), points=pts, valid=valid,
                flows=flows, geo_shape=(H, W), recheck=recheck or {})


# --------------------------------------------------------------------------------------------- feature computation
def test_issue_flow_units_depend_on_geometry_spacing():
    """Same object moving 0.5 px per native frame. flow_mag_pre should be the same whether the geometry frames near the
    event are dense (step 1) or sparse (step 2). The code divides by S_idx[1]-S_idx[0] (first step) instead of the
    step actually used."""
    T = 40
    obj = track("bowl", "m0", {t: (0.3, 0.3, 0.2, 0.2) for t in range(0, 20)}, T)

    def flow(a, b):
        f = np.zeros((H, W, 2), np.float32)
        f[..., 0] = 0.5 * (b - a)                      # 0.5 geo px per native frame, whole image
        return f
    dense_start = np.array([0, 1] + list(range(2, T, 2)))        # first step 1 frame, later steps 2 frames
    uniform = np.arange(0, T, 2)
    a = next(c for c in candidates_and_context(raw([obj], T, dense_start, flow), CFG) if c["kind"] == "D")
    b = next(c for c in candidates_and_context(raw([obj], T, uniform, flow), CFG) if c["kind"] == "D")
    assert a["flow_missing"] == 0 and b["flow_missing"] == 0
    assert a["flow_mag_pre"] == pytest.approx(b["flow_mag_pre"], rel=1e-3), (a["flow_mag_pre"], b["flow_mag_pre"])


def test_issue_cam_flow_not_time_normalised():
    """cam_flow is per geometry step: the same camera speed gives values that scale with the step length."""
    T = 40
    obj = track("bowl", "m0", {t: (0.3, 0.3, 0.2, 0.2) for t in range(0, 20)}, T)

    def flow(a, b):
        f = np.zeros((H, W, 2), np.float32); f[..., 0] = 0.5 * (b - a); return f
    s1 = np.arange(0, T, 1); s4 = np.arange(0, T, 4)
    a = next(c for c in candidates_and_context(raw([obj], T, s1, flow), CFG) if c["kind"] == "D")
    b = next(c for c in candidates_and_context(raw([obj], T, s4, flow), CFG) if c["kind"] == "D")
    assert a["cam_flow"] == pytest.approx(b["cam_flow"], rel=1e-3), (a["cam_flow"], b["cam_flow"])


def test_issue_recheck_key_mismatch_with_min_area():
    """pipeline.py keys re-checks on runs of area > 0 (min_area_frac 0.0005); context.py uses area >= 0.001.
    A last frame with area 0.0007 shifts the run end by one frame, so an existing re-check is reported missing."""
    T = 40
    obj = track("bowl", "m0", {t: (0.3, 0.3, 0.2, 0.2) for t in range(0, 21)}, T, area_override={20: 0.0007})
    # pipeline would key the vanish at e = 21 (area > 0 run ends at 21)
    P = raw([obj], T, np.arange(0, T, 2), recheck={("m0", "vanish", 21): 0.8})
    d = next(c for c in candidates_and_context(P, CFG) if c["kind"] == "D")
    assert d["reseg_missing"] == 0.0, "re-check exists in raw but the feature says missing"


def test_issue_relinked_near_marks_whole_merged_segment():
    """link_tracks sets link_score on EVERY frame merged from the later track, so relinked_near is 1 for any candidate
    inside a merged segment, not only at the re-link moment."""
    T = 60
    a = track("bowl", "m0", {t: (0.3, 0.3, 0.2, 0.2) for t in range(0, 20)}, T)
    b = track("bowl", "m1", {t: (0.36, 0.3, 0.2, 0.2) for t in range(24, 50)}, T)   # moved: IoU < 1
    a["obj_id"], b["obj_id"] = "m0", "m1"
    linked = link_tracks([a, b], FPS, None, max_gap_s=1.0)
    assert len(linked) == 1
    tr = linked[0]
    assert np.all(tr["link_score"][24:50] < 1.0)              # whole later segment
    # the D at frame 50 (end of the merged segment) is 26 frames (3.25 s) after the link
    P = raw([tr], T, np.arange(0, T, 2))
    d50 = next(c for c in candidates_and_context(P, CFG) if c["kind"] == "D" and abs(c["t"] - 50 / FPS) < 1e-6)
    assert d50["relinked_near"] == 0.0, "D 3 s after the re-link is flagged as relinked"


def test_note_end_of_video_censoring_only_via_gap_len():
    """A disappearance 2 frames before the clip end has a 2-frame post window; it is encoded exactly like a real
    1 s non-return (returns_post 0, t_return = W_a) and no feature records the truncated window."""
    T = 40
    end = track("bowl", "m0", {t: (0.3, 0.3, 0.2, 0.2) for t in range(0, T - 2)}, T)
    mid = track("cup", "m0", {t: (0.3, 0.3, 0.2, 0.2) for t in range(0, 20)}, T)
    c_end = next(c for c in candidates_and_context(raw([end], T, np.arange(0, T, 2)), CFG) if c["kind"] == "D")
    c_mid = next(c for c in candidates_and_context(raw([mid], T, np.arange(0, T, 2)), CFG) if c["kind"] == "D")
    diff = {f for f in FEATURES if c_end[f] != c_mid[f]}
    # only run length and gap_len (= time to clip end) differ; returns_post/t_return/free_post are identical and there is
    # no explicit censoring bit
    assert diff == {"run_len_pre", "gap_len"}, diff
    assert c_end["returns_post"] == c_mid["returns_post"] == 0.0


@pytest.mark.xfail(reason="I-20 partial: no background reference in a 2-track scene; camera flow is subtracted only when RAFT flow exists", strict=False)
def test_issue_comotion_from_camera_pan():
    """Hand and object both static in the world; the camera pans so both boxes move right together.
    comotion should not indicate carrying (it is ~1, so cause_label would say 'carried' when hand overlap is high)."""
    T = 40
    pan = lambda t: 0.01 * t
    obj = track("bowl", "m0", {t: (0.2 + pan(t), 0.3, 0.2, 0.2) for t in range(0, 20)}, T)
    hand = track("hand", "m0", {t: (0.25 + pan(t) + (0.01 if t % 3 == 0 else 0), 0.6, 0.15, 0.15) for t in range(0, T)}, T)
    d = next(c for c in candidates_and_context(raw([obj, hand], T, np.arange(0, T, 2)), CFG) if c["kind"] == "D")
    assert d["comotion"] < 0.5, f"camera pan read as hand co-motion: {d['comotion']:.2f}"


def test_issue_duplicate_same_noun_track_is_occluder():
    """An unmerged duplicate track of the same object (same noun, same place) is treated as the occluder:
    ov_at = 1, occluder found, cause 'occlusion' instead of a tracker issue."""
    T = 40
    a = track("bowl", "m0", {t: (0.3, 0.3, 0.2, 0.2) for t in range(0, 20)}, T)
    dup = track("bowl", "m1", {t: (0.3, 0.3, 0.2, 0.2) for t in range(15, 35)}, T)
    d = next(c for c in candidates_and_context(raw([a, dup], T, np.arange(0, T, 2)), CFG)
             if c["kind"] == "D" and c["obj_id"] == "m0")
    assert not (d["ov_at"] > 0.5 and d["occluder_missing"] == 0), "same-object duplicate counted as an occluder"


def test_issue_reliability_penalises_unexplained_disappearance():
    """No occluder at all (the signature of a true vanishing) lowers r through occluder_missing AND depth_missing,
    so abstaining on low r removes violations first."""
    T = 40
    vanish = track("bowl", "m0", {t: (0.3, 0.3, 0.2, 0.2) for t in range(0, 20)}, T)
    occ_obj = track("cup", "m0", {t: (0.3, 0.3, 0.2, 0.2) for t in range(0, 20)}, T)
    occluder = track("box", "m0", {t: (0.25, 0.25, 0.3, 0.3) for t in range(18, 30)}, T)
    S = np.arange(0, T, 2)
    v = next(c for c in candidates_and_context(raw([vanish], T, S), CFG) if c["kind"] == "D")
    P = raw([occ_obj, occluder], T, S)
    for i, t in enumerate(S):            # occluder nearer
        if 18 <= t < 30:
            P["points"][i][int(0.25 * H):int(0.55 * H), int(0.25 * W):int(0.55 * W), 2] = 1.0
    o = next(c for c in candidates_and_context(P, CFG) if c["kind"] == "D" and c["prompt"] == "cup")
    rv = evidence_reliability(pd.DataFrame([v]))[0]
    ro = evidence_reliability(pd.DataFrame([o]))[0]
    assert v["depth_missing"] == 1 and v["occluder_missing"] == 1       # depth "missing" only because no occluder
    assert rv >= ro, f"unexplained vanishing r={rv:.2f} < occluded r={ro:.2f}"


# --------------------------------------------------------------------------------------------- labels
def test_issue_one_gt_event_labels_several_candidates():
    """One expert V1 event; D and R candidates of the same gap (and a second object when the expert noun is empty)
    are all labelled violation -> duplicate positives for one event."""
    T = 40
    bowl = track("bowl", "m0", {t: (0.4, 0.4, 0.2, 0.2) for t in range(0, 20)}, T)
    hand = track("hand", "m0", {**{t: (0.4, 0.4, 0.25, 0.25) for t in range(20, 22)}}, T)
    cup = track("cup", "m0", {t: (0.0, 0.0, 0.1, 0.1) for t in range(0, 21)}, T)
    C = candidates_and_context(raw([bowl, hand, cup], T, np.arange(0, T, 2)), CFG)
    gts = [(2.5, 2.5, frozenset({"V1"}), frozenset())]           # noun not extracted
    labs = match_gt(C, gts, {})
    n_viol = sum(l == "violation" for l in labs)
    assert n_viol <= 1, f"{n_viol} candidates labelled violation for one expert event: " \
                        f"{[(c['prompt'], c['kind'], round(c['t'], 2)) for c, l in zip(C, labs) if l == 'violation']}"


def test_issue_supervised_and_density_train_on_normal_P():
    """Plan: density models on CN normals only; supervised main contrast = violation vs CN-normal.
    Code: both use every label=='normal' row, including P/HN normals (weak labels)."""
    rng = np.random.default_rng(0)
    n = 300
    df = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
    df["kind"] = "D"; df["subset"] = np.where(np.arange(n) < 100, "CN", "P")
    df["label"] = np.where(np.arange(n) < 100, "normal", np.where(np.arange(n) < 200, "normal", "violation"))
    df.loc[100:199, FEATURES] += 50.0                              # normal(P) rows far away
    g = PilotModel("shrink_gauss", FEATURES).fit(df, df.label.values)
    mu = g.per_type["D"].mu * g.sd + g.mean
    cn_mu = df.loc[:99, FEATURES].mean().to_numpy()
    assert np.allclose(mu, cn_mu, atol=1.0), "density mean pulled by P/HN 'normal' rows (fit is not CN-only)"


# --------------------------------------------------------------------------------------------- metrics
def test_issue_selective_recall_drops_abstained_violations():
    """Abstaining on 30 % (all of them violations) should not leave violation recall at 1.0."""
    n = 100
    df = pd.DataFrame(dict(label=["violation"] * 40 + ["normal"] * 60, subset=["P"] * 40 + ["CN"] * 60))
    s = np.r_[np.r_[np.zeros(30), np.ones(10)], np.zeros(60)]     # 10 of 40 violations above tau
    r = np.r_[np.zeros(30), np.ones(70)]                           # the 30 missed violations are least reliable
    out = selective_metrics(df, s, r, tau=0.5, fractions=(0.0, 0.3))
    # 10 of 40 violations are detected; abstaining does not detect any more of them
    assert out["abstain_30_viol_recall"] == pytest.approx(10 / 40), out


def test_issue_fp_per_video_denominator_excludes_cn_without_candidates():
    """10 CN videos, only 2 have candidates, 1 FP in total -> 0.1 FP/video. Code divides by 2 -> 0.5."""
    df = pd.DataFrame(dict(video_id=["a", "a", "b"], subset=["CN"] * 3, label=["normal"] * 3, kind=["D"] * 3,
                           t=[1.0, 2.0, 1.0], t_c=[1.0, 2.0, 1.0], t_v=[1.0, 2.0, 1.0], gt_idx=-1,
                           prompt_norm="bowl", prompt_group="bowl"))
    s = np.array([1.0, 0.0, 0.0])
    n_cn_videos = 10
    em = event_metrics(df, s, 0.5, {}, None, n_videos={"CN": n_cn_videos})     # denominator = all evaluated CN videos
    assert em["fp_per_video_CN"] == pytest.approx(1 / n_cn_videos), em["fp_per_video_CN"]


def test_issue_candidate_recall_ignores_gt_videos_without_candidates():
    """Two P videos with one expert event each; only one has candidates (matched). Candidate recall should be 0.5."""
    df = pd.DataFrame(dict(video_id=["p1"], subset=["P"], label=["violation"], kind=["D"], t=[1.0], t_c=[1.0],
                           t_v=[1.0], gt_idx=[0], prompt_norm=["bowl"], prompt_group=["bowl"]))
    gts = {"p1": [(1.0, 1.0, frozenset({"V1"}), frozenset({"bowl"}))],
           "p2": [(2.0, 2.0, frozenset({"V1"}), frozenset({"cup"}))]}
    em = event_metrics(df, np.array([1.0]), 0.5, gts, None)
    assert em["candidate_recall"] == pytest.approx(0.5), em["candidate_recall"]


def test_issue_density_calibrated_score_saturates():
    """Calibrated density scores are ECDF positions among train normals: everything beyond the largest train-normal NLL
    ties at 1.0, so the ranking among clear outliers (most violations) is lost."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(200, len(FEATURES))), columns=FEATURES)
    df["kind"] = "D"; df["label"] = "normal"; df["subset"] = "CN"
    m = PilotModel("diag_gauss", FEATURES).fit(df, df.label.values)
    out = pd.DataFrame(rng.normal(size=(50, len(FEATURES))) * np.linspace(5, 50, 50)[:, None], columns=FEATURES)
    out["kind"] = "D"
    s = m.score(out)
    assert len(np.unique(s)) > 10, f"{len(np.unique(s))} distinct scores among 50 increasingly extreme candidates"


def test_issue_tau_from_in_sample_train_scores():
    """64 sets tau on the fold-TRAIN CN scores of the same supervised model. With many weak features the in-sample
    CN scores are lower than held-out ones, so the realised FP/video on held-out CN exceeds the 0.1 target."""
    rng = np.random.default_rng(1)
    def table(n_vid, seed):
        r = np.random.default_rng(seed)
        rows = []
        for v in range(n_vid):
            sub = "CN" if v % 2 == 0 else "P"
            for _ in range(6):
                rows.append(dict(video_id=f"{seed}_{v}", subset=sub, kind="D",
                                 label="normal" if sub == "CN" or r.random() > 0.3 else "violation"))
        d = pd.DataFrame(rows)
        X = r.normal(size=(len(d), len(FEATURES)))
        X[:, 0] += (d.label == "violation").to_numpy() * 0.8
        return pd.concat([d, pd.DataFrame(X, columns=FEATURES)], axis=1)
    tr, te = table(60, 1), table(400, 2)
    m = PilotModel("supervised", FEATURES).fit(tr, tr.label.values)        # production default C=1
    cn_tr, cn_te = tr[tr.subset == "CN"], te[te.subset == "CN"]
    from matter.pilot import tau_inner_oof
    tau = tau_inner_oof(lambda d: PilotModel("supervised", FEATURES).fit(d, d.label.values), tr, 0.1, k=3)   # I-08
    realised = (m.score(cn_te) > tau).sum() / cn_te.video_id.nunique()
    assert realised <= 0.15, f"target 0.1 FP/video, realised on held-out CN {realised:.2f}"


# --------------------------------------------------------------------------------------------- things that should hold
def test_ok_logistic_gradient_matches_objective():
    """Finite-difference check of the analytic gradient used by L-BFGS (weighted, L2)."""
    from scipy.optimize import check_grad
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 5)); y = (rng.random(80) < 0.3).astype(float)
    w = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
    captured = {}
    import scipy.optimize as so
    orig = so.minimize
    def spy(f, x0, jac=True, **k):
        captured["f"] = f
        return orig(f, x0, jac=jac, **k)
    so.minimize = spy
    try:
        fit_logistic(X, y, w=w, C=0.5)
    finally:
        so.minimize = orig
    f = captured["f"]
    th = rng.normal(size=6) * 0.3           # moderate logits (see the next test for saturated ones)
    h = 1e-5
    g_num = np.array([(f(th + h * e)[0] - f(th - h * e)[0]) / (2 * h) for e in np.eye(6)])   # central differences
    rel = np.linalg.norm(g_num - f(th)[1]) / np.linalg.norm(g_num)
    assert rel < 1e-5, rel


def test_ok_logistic_gradient_when_saturated():
    """Objective and gradient agree also for large logits (I-22 fixed with logaddexp)."""
    import scipy.optimize as so
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 5)); y = (rng.random(80) < 0.3).astype(float)
    cap, orig = {}, so.minimize
    so.minimize = lambda f, x0, jac=True, **k: (cap.setdefault("f", f), orig(f, x0, jac=jac, **k))[1]
    try:
        fit_logistic(X, y)
    finally:
        so.minimize = orig
    f, th, h = cap["f"], rng.normal(size=6) * 3, 1e-5
    g_num = np.array([(f(th + h * e)[0] - f(th - h * e)[0]) / (2 * h) for e in np.eye(6)])
    rel = np.linalg.norm(g_num - f(th)[1]) / np.linalg.norm(g_num)
    assert rel < 1e-4         # objective rewritten with logaddexp (I-22): gradient matches even when saturated


def test_ok_logistic_contribution_sums_to_logit():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(200, len(FEATURES))), columns=FEATURES)
    df["kind"] = "D"; df["subset"] = "CN"; df["label"] = np.where(rng.random(200) < 0.3, "violation", "normal")
    df.loc[df.label == "violation", "ov_at"] += 1.5
    m = PilotModel("supervised", FEATURES).fit(df, df.label.values)
    row = df.iloc[3]
    vals = np.array([row[f] for f in FEATURES], float)
    z = (np.nan_to_num(vals) - m.mean) / m.sd                    # exactly as 67 computes it
    assert float(z @ m.coef + m.intercept) == pytest.approx(float(m.score(df.iloc[[3]])[0]), abs=1e-9)


@pytest.mark.parametrize("name", ["supervised", "mlp", "shrink_gauss", "diag_gauss", "gmm", "history_only",
                                  "missing_only", "type_len_only"])
def test_ok_checkpoint_matches_trained_model_in_fresh_process(name, tmp_path):
    """What 64's roundtrip does NOT check: scores of the in-memory trained model vs the checkpoint loaded in another
    process."""
    from matter.pilot import HISTORY
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(400, len(FEATURES))), columns=FEATURES)
    for b in MISSING_BITS:
        df[b] = (rng.random(400) < 0.3).astype(float)
    df["kind"] = rng.choice(["D", "A", "R"], 400); df["subset"] = "CN"
    df["label"] = np.where(rng.random(400) < 0.3, "violation", "normal")
    df["scene"] = [f"s{i // 8}" for i in range(400)]
    for ty in "DAR":
        df[f"is_{ty}"] = (df.kind == ty).astype(float)
    feats = {"history_only": HISTORY, "missing_only": MISSING_BITS,
             "type_len_only": ["is_D", "is_A", "is_R", "run_len_pre", "gap_len"]}.get(name, FEATURES)
    m = PilotModel(name, feats, seed=0).fit(df, df.label.values)
    ref = m.score(df)
    ck, dpath, out = tmp_path / "m.joblib", tmp_path / "d.pkl", tmp_path / "s.npy"
    m.save(ck); df.to_pickle(dpath)
    code = (f"import sys,numpy as np,pandas as pd; sys.path.insert(0,r'{REPO}'); from matter.pilot import PilotModel; "
            f"m=PilotModel.load(r'{ck}'); np.save(r'{out}', m.score(pd.read_pickle(r'{dpath}')))")
    subprocess.run([sys.executable, "-c", code], check=True)
    assert np.allclose(np.load(out), ref, atol=1e-6)


def test_ok_scene_folds_disjoint_and_generator_grouped():
    sys.path.insert(0, str(REPO / "scripts"))
    import importlib.util
    spec = importlib.util.spec_from_file_location("p64", REPO / "scripts" / "64_pilot_models.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    df = pd.DataFrame(dict(scene=[f"s{i // 5}" for i in range(500)], model=[f"g{i % 5}" for i in range(500)]))
    folds = mod.scene_folds(df, 5)
    assert sum(len(f) for f in folds) == df.scene.nunique() and len(set().union(*folds)) == df.scene.nunique()
    fold_of = {s: k for k, f in enumerate(folds) for s in f}
    assert df.assign(f=df.scene.map(fold_of)).groupby("scene").f.nunique().max() == 1


def test_issue_45_rejects_split_dev():
    """Plan: `45_m0_sliding.py --split dev --all`; the parser only allows val|test, so M2/M4 can't be produced."""
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "45_m0_sliding.py"), "--split", "dev", "--all", "--limit", "1"],
                       capture_output=True, text=True, cwd=str(REPO))
    assert "invalid choice" not in r.stderr, r.stderr.strip().splitlines()[-1]
