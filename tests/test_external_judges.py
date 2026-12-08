import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("xj", ROOT / "scripts" / "28_external_judges.py")
xj = importlib.util.module_from_spec(spec)
spec.loader.exec_module(xj)


def test_rule_choice_from_caption_only():
    tab = {"lemonade": "liquid", "sink": "unknown"}
    assert xj.rule_kinds("A cup of water is poured onto a plate.", tab) == ["rigid", "liquid"] or \
        set(xj.rule_kinds("A cup of water is poured onto a plate.", tab)) >= {"liquid"}
    assert xj.rule_kinds("A man walks in a park.", tab) == ["generic"]


def test_video_verdict_and_parse_failures():
    assert xj.video_verdict([1, 0], [True, True]) == "violated"
    assert xj.video_verdict([1, 1], [True, True]) == "followed"
    assert xj.video_verdict([2, None], [True, False]) == "indeterminate"
    assert xj.video_verdict([None], [False]) == "indeterminate"     # official script would have said 0


def test_score_end_to_end(tmp_path):
    work = tmp_path / "work"
    o = work / "external" / "val"
    o.mkdir(parents=True)
    ids = [f"v{i}" for i in range(6)]
    sub = ["P", "P", "HN", "HN", "CN", "CN"]
    pd.DataFrame(dict(video_id=ids, video_path=[f"/x/{i}.mp4" for i in ids], subset=sub, model="m")) \
        .to_csv(o / "videos.csv", index=False)
    pd.DataFrame([[f"/x/{i}.mp4", "p", s] for i, s in zip(ids, [.1, .2, .3, .8, .9, .7])]) \
        .to_csv(o / "videocon_out.csv", header=False, index=False)
    rin = pd.DataFrame(dict(videopath=[f"/x/{i}.mp4" for i in ids], rule="r", video_id=ids, rule_kind="rigid"))
    rin.to_csv(o / "vp2_rule_in.csv", index=False)
    rin.assign(raw=["0", "0", "1", "2", "1", "x"], label=[0, 0, 1, 2, 1, None],
               parse_ok=[True, True, True, True, True, False]).to_csv(o / "vp2_rule_out.csv", index=False)
    pd.DataFrame(dict(videopath=[f"/x/{i}.mp4" for i in ids], label=[1, 2, 3, 4, 5, 5], parse_ok=True)) \
        .to_csv(o / "vp2_pc_out.csv", index=False)

    class A:
        split = "val"
    from matter.config import load_config
    cfg = load_config(overrides=[f"paths.work={work}"])
    xj.score(cfg, A())
    chk = json.load(open(o / "check.json")); res = json.load(open(o / "results.json"))
    assert chk["videocon"]["ok"] and chk["vp2_rule"]["parse_failures"] == 1
    assert res["E1"]["videocon_AUROC"] == 1.0
    assert abs(res["E3"]["vp2_rule_evaluable_rate"] - 4 / 6) < 1e-9
    assert res["E3"]["vp2_rule_on_evaluable"]["sensitivity"] == 1.0
    assert (work / "external" / "ready_videocon").exists()
