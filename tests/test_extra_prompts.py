"""12/11 (prereg §22): extra generic prompts are tracked on top of existing raw perception and audited in stage B."""
import numpy as np
from matter.config import load_config
from matter.pipeline import measure, perceive_extra, to_tracks, link_tracks
from test_pipeline_smoke import fake_P, frame_entry, m, T, FPS


class _Sam:
    def __init__(self, masks_by_prompt):
        self.calls = []
        self.mp = masks_by_prompt

    def track(self, path, prompts, n_frames, fps, downsample=4, frames=None):
        self.calls.append(list(prompts))
        out = {p: {} for p in prompts}
        for p in prompts:
            for t, mask in self.mp.get(p, {}).items():
                out[p][t] = frame_entry([mask])
        return {p: d for p, d in out.items() if d}

    def recheck(self, frames, prompt, box, lo, hi):
        return 0.0


class _Dino:
    def embed(self, crops):
        return np.zeros((len(crops), 8), np.float32)


class _Models:
    def __init__(self, sam):
        self.sam, self.dino = sam, _Dino()


def _raw():
    P = fake_P(False)
    cfg = load_config()
    P["tracks"] = link_tracks(to_tracks(P["sam"], T, cfg["perception"]["sam3"]["min_area_frac"]), FPS, None,
                              max_gap_s=cfg["measure"]["persistent_check_s"])
    for tr in P["tracks"]:
        tr["masks"] = {int(t): x for t, x in tr["masks"].items()}
    P["recheck"] = {}
    P["geo_shape"] = P["points"][0].shape[:2]
    return P, cfg


def test_extra_prompts_add_tagged_tracks_and_skip_known(monkeypatch, tmp_path):
    P, cfg = _raw()
    # a "utensil" that is present for the first half of the video only (a vanish candidate)
    sam = _Sam({"utensil": {t: m(5, 12, 28, 36) for t in range(0, 45)}, "object": {}})
    monkeypatch.setattr("matter.pipeline.read_frames", lambda p: (np.zeros((T, 120, 160, 3), np.uint8), None, FPS, None))
    row = dict(video_id="x", caption="Water is poured from the kettle into the cup on the table.", video_path="v.mp4")
    Q = perceive_extra(row, P, _Models(sam), cfg, ["utensil", "object", "cup"])   # cup already tracked -> skipped
    assert sam.calls == [["utensil", "object"]]
    new = [tr for tr in Q["tracks"] if tr.get("extra")]
    assert len(new) == 1 and new[0]["prompt"] == "utensil" and str(new[0]["obj_id"]).startswith("x")
    assert len(Q["tracks"]) == len(P["tracks"]) + 1 and len(P["tracks"]) == len([t for t in P["tracks"]])  # P untouched
    assert Q["prompts"]["extra_generic"] == ["utensil", "object"] and Q["prompts"]["material"]["utensil"] == "rigid"
    assert Q["points"] is P["points"] and Q["flows"] is P["flows"]                   # geometry reused
    out = measure(row, Q, cfg)
    names = {o.obj.split("#")[0] for o in out["objs"]}
    assert "utensil" in names                                                        # audited despite being generic
    ut = next(o for o in out["objs"] if o.obj.startswith("utensil"))
    assert any(d.kind == "vanish" for d in ut.disc)
