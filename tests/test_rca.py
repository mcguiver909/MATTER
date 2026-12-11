"""48_rca.py runs end to end on the synthetic chain (train/val only) and never needs test rows."""
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))


def test_rca_runs_on_synthetic_chain(tmp_path):
    from test_chain_smoke import _build, _rave_inputs
    rows, _ = _build(tmp_path)
    S = ["--set", f"paths.work={tmp_path}", "engine.min_scenes_theta=10", "engine.min_windows_theta=50",
         "engine.min_scenes_other=5", "fusion.epochs=3"]

    def run(script, *args):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *S, *args], capture_output=True,
                           text=True, cwd=ROOT)
        assert r.returncode == 0, f"{script}\n{r.stdout[-2000:]}\n{r.stderr[-3000:]}"
        return r.stdout

    run("06_calibrate.py")
    run("07_run_rules.py")
    run("08_build_features.py")
    run("10_train_fusion.py", "--task", "e3", "--vfeat-tag", "cf", "--models", "M0,M4")
    run("10b_late_fusion.py", "--task", "e3", "--vfeat-tag", "cf")
    _rave_inputs(tmp_path, rows, "val")
    out47 = run("47_train_vs_val.py")
    T = pd.read_csv(tmp_path / "results" / "train_vs_val.csv")
    assert {"train_auroc", "val_auroc", "logged_val_auroc", "train_focal", "val_bce"} <= set(T.columns)
    assert T[T.features == "cross-fitted"].logged_val_auroc.notna().all()
    out = run("48_rca.py", "--quick")
    d = tmp_path / "results" / "rca_1211"
    summ = (d / "summary.md").read_text()
    assert "SKIPPED" not in summ, summ[-3000:]
    for f in ("percep_by_subset", "feat41_stats", "feat_classifiers", "fusion_controlled", "complement_groups",
              "stats_paired_bootstrap", "shortcut_baselines", "rules_auroc_val"):
        assert (d / f"{f}.csv").exists(), f
    F = pd.read_csv(d / "feat41_stats.csv")
    assert len(F) == 41
    C = pd.read_csv(d / "fusion_controlled.csv")
    assert {"video only", "MATTER only", "concat (paper's ours)", "concat, shuffled MATTER"} <= set(C.model)
    V = pd.read_csv(d / "complement_val_videos.csv")
    assert set(pd.read_pickle(tmp_path / "videos.pkl").set_index("video_id").loc[V.video_id, "split"]) == {"val"}


def test_fusion_saves_curves_and_heads_and_probe_runs(tmp_path):
    from test_chain_smoke import _build
    rows, _ = _build(tmp_path)
    S = ["--set", f"paths.work={tmp_path}", "engine.min_scenes_theta=10", "engine.min_windows_theta=50",
         "engine.min_scenes_other=5", "fusion.epochs=3"]

    def run(script, *args):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *S, *args], capture_output=True,
                           text=True, cwd=ROOT)
        assert r.returncode == 0, f"{script}\n{r.stdout[-2000:]}\n{r.stderr[-3000:]}"
        return r.stdout

    run("06_calibrate.py")
    run("07_run_rules.py")
    run("08_build_features.py")
    out = run("10_train_fusion.py", "--task", "e3", "--vfeat-tag", "cf", "--models", "M0,M4")
    assert "curve: epoch 0" in out
    H = tmp_path / "results" / "heads"
    assert (H / "M4_e3_cf_seed0.pt").exists() and (H / "M0_e3_cf_seed0_curve.csv").exists()
    C = pd.read_csv(H / "M4_e3_cf_seed0_curve.csv")
    assert {"train_loss", "val_loss", "train_auroc", "val_auroc"} <= set(C.columns) and len(C) <= 3
    import torch
    h = torch.load(H / "M4_e3_cf_seed0.pt", weights_only=False)
    assert h["n_aux"] == 41 and h["mu"].shape == (41,)
    # probe: same folder as A and B (series present) -> runs and reports zero change
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "50_probe_exist.py"), *S, "--a", str(tmp_path),
                        "--b", str(tmp_path)], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "per-video change in #verified" in r.stdout and "lost 0" in r.stdout


def test_miss_review_csv(tmp_path):
    from test_chain_smoke import _build, _rave_inputs
    rows, _ = _build(tmp_path)
    S = ["--set", f"paths.work={tmp_path}", "engine.min_scenes_theta=10", "engine.min_windows_theta=50",
         "engine.min_scenes_other=5"]

    def run(script, *args):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *S, *args], capture_output=True,
                           text=True, cwd=ROOT)
        assert r.returncode == 0, f"{script}\n{r.stdout[-2000:]}\n{r.stderr[-3000:]}"
        return r.stdout

    run("06_calibrate.py")
    run("07_run_rules.py")
    _rave_inputs(tmp_path, rows, "val")
    St = pd.read_pickle(tmp_path / "statements_llm.pkl")
    key = pd.DataFrame(dict(id=range(1, len(St) + 1), statement=St.statement, video_id=St.video_id))
    key.to_csv(tmp_path / "key.csv", index=False)
    nos = ",".join(str(i) for i in key.id[:40])
    out = run("52_miss_review_csv.py", "--key", str(tmp_path / "key.csv"), "--audit-nos", nos, "--n", "20",
              "--out", str(tmp_path / "miss.csv"))
    assert "funnel (RAVE train+val" in out
    D = pd.read_csv(tmp_path / "miss.csv")
    assert list(D.columns)[:3] == ["row_id", "video_id", "video_file"]
    assert set(D.split) <= {"train", "val"} and (D.group == "both").sum() == 10
    assert (tmp_path / "miss_noexpert.csv").exists()
