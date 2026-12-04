"""CPU smoke test of stage B (measurement + interactions) on synthetic perception output."""
import numpy as np
from matter.config import load_config
from matter.pipeline import measure
from matter.perception.prompts import build_prompts

CFG = load_config()
H, W, DS, FPS, T = 120, 160, 4, 30.0, 90
h, w = H // DS, W // DS


def m(y0, y1, x0, x1):
    a = np.zeros((h, w), bool)
    a[y0:y1, x0:x1] = True
    return a


def kettle():
    a = np.zeros((h, w), bool)
    for i in range(8):
        a[2 + i, 4 + i:9 + i] = True
    return a


def frame_entry(objs):
    ids = np.arange(len(objs))
    masks = np.stack([o for o in objs])
    boxes = []
    for o in objs:
        ys, xs = np.nonzero(o)
        boxes.append([xs.min() / w, ys.min() / h, (xs.max() - xs.min() + 1) / w, (ys.max() - ys.min() + 1) / h])
    return dict(obj_ids=ids, masks=masks, probs=np.full(len(objs), .9), tracker_probs=np.full(len(objs), .9),
                boxes=np.array(boxes, np.float32))


def fake_P(level_rises: bool):
    cap = "Water is poured from the kettle into the cup on the table."
    prompts = build_prompts(cap)
    sam = {p: {} for p in prompts["objects"] + prompts["extra"]}
    for t in range(T):
        sam["kettle"][t] = frame_entry([kettle()])
        sam["cup"][t] = frame_entry([m(18, 29, 12, 24)])
        lvl = 27 - (int(6 * min(max(t - 30, 0), 45) / 45) if level_rises else 0)
        sam["water"][t] = frame_entry([m(lvl, 29, 12, 24)])
        if 30 <= t < 75:
            sam["stream of liquid"][t] = frame_entry([m(9, 19, 13, 15)])
        sam["hand"][t] = frame_entry([m(0, 3, 0, 3)])
    sam = {p: d for p, d in sam.items() if d}
    S_idx = np.arange(0, T, 7)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    pts = np.dstack([xx / W, yy / H, np.ones((H, W), np.float32) * 2]).astype(np.float16)
    return dict(prompts=prompts, sam=sam, times=S_idx / FPS, frame_idx=S_idx, fps=FPS, n_native=T,
                points=[pts] * len(S_idx), valid=[np.ones((H, W), bool)] * len(S_idx),
                flows=[np.zeros((H // 2, W // 2, 2), np.float16)] * (len(S_idx) - 1), frame_shape=(H, W), timing={})


def test_measure_builds_series_relations_and_levels():
    row = dict(video_id="smoke", caption="Water is poured from the kettle into the cup on the table.")
    out = measure(row, fake_P(True), CFG)
    names = {o.obj.split("#")[0]: o for o in out["objs"]}
    assert {"kettle", "cup", "water"} <= set(names)
    rel = [r for r in out["relations"] if r["kind"] == "pour"]
    assert rel and rel[0]["src"] == "kettle" and rel[0]["dst"] == "cup" and abs(rel[0]["t_s"] - 1.0) < 0.05
    water = names["water"]
    assert water.material == "liquid" and any(r.kind == "pour" and r.sign == +1 for r in water.rels)
    q = water.q[np.isfinite(water.q)]
    assert q[-1] > q[0] + 0.3                     # level rises while pouring
    assert out["pvb"]["areas_px"].shape[1] == T and len(out["pvb"]["boxes_px"]) == len(out["objs"])
    flat = measure(row, fake_P(False), CFG)
    wq = {o.obj.split("#")[0]: o for o in flat["objs"]}["water"].q
    assert np.nanmax(wq) - np.nanmin(wq) < 0.05   # poured, level flat -> the V6 situation
