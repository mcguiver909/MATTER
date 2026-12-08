import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("lf", ROOT / "scripts" / "10b_late_fusion.py")
lf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lf)


def f41(n_events=0, top_z=0.0, trusted_frac=0.0):
    f = np.zeros(41, np.float32)
    f[0] = np.log1p(n_events)                 # V1 x rigid count
    f[24] = top_z
    f[40] = trusted_frac
    return f


def test_summary_reads_the_fixed_layout():
    S = lf.summary(np.stack([f41(), f41(3, 2.5, 0.4)]))
    assert S.shape == (2, 4)
    assert np.allclose(S[0], [0, 0, 0, 0])
    assert np.allclose(S[1], [1, 2.5, np.log1p(3), 0.4], atol=1e-5)


def test_stacker_keeps_m0_order_without_evidence_and_uses_evidence():
    rng = np.random.default_rng(0)
    n = 600
    y = rng.integers(0, 2, n)
    m0 = y * 0.8 + rng.normal(size=n)                       # weak appearance score
    has = (rng.random(n) < 0.3) & (y == 1)                  # evidence only on some positives
    S = np.c_[has, has * 3.0, np.log1p(has * 2), rng.random(n) * 0.5]
    pred, coef, _ = lf.fit_stacker(m0, S, y)
    s = pred(m0, S)
    assert coef[0] > 0 and coef[1] > 0
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(y, s) > roc_auc_score(y, m0)
    # identical summaries -> same ordering as M0
    S2 = np.zeros_like(S)
    pred2, _, _ = lf.fit_stacker(m0, S2, y)
    assert np.all(np.argsort(pred2(m0, S2)) == np.argsort(m0))


def test_script_end_to_end(tmp_path):
    import subprocess
    import pandas as pd
    rng = np.random.default_rng(1)
    n = 160
    ids = [f"v{i}" for i in range(n)]
    split = np.r_[["train"] * 100, ["val"] * 30, ["test"] * 30]
    sub = rng.choice(["P", "HN", "CN"], n)
    V = pd.DataFrame(dict(video_id=ids, filename=[f"{i}.mp4" for i in ids], video_path=[f"/x/{i}.mp4" for i in ids],
                          scene=[f"s{i // 2}" for i in range(n)], model="sora", subset=sub, split=split))
    V.to_pickle(tmp_path / "videos.pkl")
    (tmp_path / "features").mkdir()
    np.savez(tmp_path / "features" / "videomae_e3_cf.npz", ids=np.array(ids, object),
             v=rng.normal(size=(n, 768)).astype(np.float32))
    M = np.stack([f41(int(s == "P" and rng.random() < .4), 3.0, .5) for s in sub])
    np.savez(tmp_path / "features" / "rule_features.npz", ids=np.array(ids, object), matter=M, abl_noI=M * 0)
    (tmp_path / "results").mkdir()
    rows = [dict(video_id=v, model="M0", seed=s, split=sp, score=float(rng.normal()))
            for s in (0, 1, 2) for v, sp in zip(ids, split) if sp != "train"]
    pd.DataFrame(rows).to_pickle(tmp_path / "results" / "fusion_scores_e3_cf.pkl")
    r = subprocess.run([sys.executable, str(ROOT / "scripts/10b_late_fusion.py"), "--vfeat-tag", "cf", "--set",
                        f"paths.work={tmp_path}", "fusion.epochs=2"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    out = pd.read_pickle(tmp_path / "results" / "fusion_scores_e3_cf.pkl")
    late = out[out.model == "M4-late"]
    assert len(late) == 3 * 60 and set(late.split) == {"val", "test"}
    assert (out.model == "M4-late-I").sum() == 3 * 60 and "M4-late-mat" not in set(out.model)   # only built ones
    assert (out.model == "M0").sum() == 3 * 60
    assert (tmp_path / "results" / "m4_late_e3_cf.csv").exists()
