"""Same-scene pairs for the existence question (prereg §19, 12/09, fixed before any MATTER score is looked at).

Question: of two generated videos from the same Physion-Eval source scene, one with a human-confirmed unexplained
appearance / disappearance of a rigid object and one without, does a method score the violating one higher, and
does MATTER point to the right object and moment?

Candidates (from the metadata only, no model output):
  positive  P video whose LLM labels say rigid + V1 or V2
  negative  another video of the same scene: CN (expert found no glitch) first; HN (other physics errors, no
            conservation label) as a second, harder kind
  both videos processed (so every method can score them); val and test only (M0 is trained on train, θ on CN-train)
  "dev-seen": scenes with any video in the 200-sentence check (used while developing v1b) are counted but kept out
  of the independent evaluation sheet
This script counts pairs and source scenes and writes one blind sheet per annotator: per scene one candidate pair in
random order (A / B), no labels, no scores, no expert text. A pair enters the evaluation only if both annotators
independently mark the same video as the one with an unexplained rigid appearance / disappearance, name the same
object and direction, give times within 1 s, and mark the other video as observable without such an event.

  python scripts/41_scene_pairs.py $S                                   # counts + sheets (val, test)
  python scripts/41_scene_pairs.py $S --human work/results/label_check_200_jayeon.csv   # + rigid share of the 66
Outputs: work/results/pairs/{pair_counts.csv, candidates.csv, sheet_annotator1.csv, sheet_annotator2.csv,
pair_key.csv (which of A/B is the candidate positive: do not open before labelling)}."""
from __future__ import annotations
import numpy as np
import pandas as pd
from _common import parser, setup, videos, wd, series_path, ROOT


def has(col: pd.Series, *tokens) -> pd.Series:
    s = col.fillna("").astype(str)
    return s.map(lambda x: any(t in x.split("|") for t in tokens))


def candidates(V: pd.DataFrame) -> pd.DataFrame:
    pos = V[(V.subset == "P") & has(V.materials_llm, "rigid") & has(V.patterns_llm, "V1", "V2")]
    rows = []
    for kind, neg in (("CN", V[V.subset == "CN"]), ("HN", V[V.subset == "HN"])):
        m = pos.merge(neg, on="scene", suffixes=("_pos", "_neg"))
        m = m[m.video_id_pos != m.video_id_neg]
        m["neg_kind"] = kind
        rows.append(m)
    C = pd.concat(rows, ignore_index=True)
    return C[["scene", "split_pos", "neg_kind", "video_id_pos", "filename_pos", "model_pos", "patterns_llm_pos",
              "video_id_neg", "filename_neg", "model_neg"]].rename(columns={"split_pos": "split"})


def main():
    p = parser(__doc__)
    p.add_argument("--human", default=None, help="checker CSV of the 200 sentences (dev-seen scenes, rigid share)")
    p.add_argument("--key", default=None)
    p.add_argument("--max-scenes", type=int, default=80, help="per split, scenes on the annotation sheet")
    p.add_argument("--seed", type=int, default=0)
    a, cfg = setup(p)
    out = wd(cfg, "results") / "pairs"
    out.mkdir(parents=True, exist_ok=True)
    V = videos(cfg)
    for c in ("materials", "patterns"):                       # LLM labels; keyword-rule labels if the LLM step is absent
        if f"{c}_llm" not in V:
            V[f"{c}_llm"] = V.get(f"{c}_rule", "")
    V = V[V.split.isin(["val", "test"])].copy()
    V["processed"] = V.video_id.map(lambda v: series_path(cfg, v).exists())
    C = candidates(V)
    proc = V.set_index("video_id").processed
    C["both_processed"] = C.video_id_pos.map(proc) & C.video_id_neg.map(proc)

    seen = set()
    if a.human:
        import importlib.util
        spec = importlib.util.spec_from_file_location("hs", ROOT / "scripts" / "33_human_subset.py")
        hs = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(hs)
        H = pd.read_csv(a.human, encoding="utf-8-sig")
        J = hs.join(H, pd.read_csv(a.key or wd(cfg, "results") / "label_check_200_key.csv"))
        Vall = videos(cfg).set_index("video_id")
        seen = set(Vall.scene.reindex(J.video_id).dropna())
        Y = J[(J.human == "Y") & J.human_pattern.isin(["V1", "V2"])]
        mats = Vall.materials_llm.reindex(Y.video_id).fillna("")
        print(f"human Y with V1/V2: {len(Y)} statements ({Y.video_id.nunique()} videos); LLM material of the video "
              f"includes rigid: {int(mats.str.contains('rigid').sum())}, liquid: {int(mats.str.contains('liquid').sum())}, "
              f"neither: {int((~mats.str.contains('rigid|liquid')).sum())}")
    C["dev_seen"] = C.scene.isin(seen)
    C.to_csv(out / "candidates.csv", index=False)

    rows = []
    for (split, kind), g in C.groupby(["split", "neg_kind"]):
        for name, sel in (("all", np.ones(len(g), bool)), ("both processed", g.both_processed.to_numpy()),
                          ("both processed, not dev-seen", (g.both_processed & ~g.dev_seen).to_numpy())):
            h = g[sel]
            rows.append(dict(split=split, negative=kind, filter=name, pairs=len(h), scenes=h.scene.nunique(),
                             positive_videos=h.video_id_pos.nunique(), negative_videos=h.video_id_neg.nunique()))
    T = pd.DataFrame(rows)
    T.to_csv(out / "pair_counts.csv", index=False)
    with pd.option_context("display.width", 200):
        print(T.to_string(index=False))

    # blind sheets: one pair per scene (CN negative preferred), random A/B order, same pairs for both annotators
    rng = np.random.default_rng(a.seed)
    E = C[C.both_processed & ~C.dev_seen].copy()
    E["pref"] = (E.neg_kind != "CN").astype(int)
    pick = []
    for split, g in E.groupby("split"):
        scenes = g.scene.unique()
        scenes = rng.permutation(scenes)[:a.max_scenes]
        for sc in scenes:
            h = g[g.scene == sc].sort_values("pref")
            h = h[h.pref == h.pref.iloc[0]]
            pick.append(h.iloc[rng.integers(len(h))])
    P = pd.DataFrame(pick).reset_index(drop=True)
    if not len(P):
        print("no evaluable pair: nothing written to the sheets")
        return
    swap = rng.random(len(P)) < 0.5
    P["pair_id"] = [f"pair{i:03d}" for i in range(len(P))]
    P["video_A"] = np.where(swap, P.filename_neg, P.filename_pos)
    P["video_B"] = np.where(swap, P.filename_pos, P.filename_neg)
    P["positive_is"] = np.where(swap, "B", "A")
    P[["pair_id", "split", "scene", "neg_kind", "positive_is", "video_id_pos", "video_id_neg", "filename_pos",
       "filename_neg"]].to_csv(out / "pair_key.csv", index=False)
    cols = dict(pair_id=P.pair_id, video_A=P.video_A, video_B=P.video_B,
                which_has_unexplained_rigid_appear_or_vanish="", object="", direction_appear_or_vanish="",
                time_s="", other_video_object_visible_and_no_such_event="", unsure_reason="")
    sheet = pd.DataFrame(cols)
    for k in (1, 2):
        sheet.to_csv(out / f"sheet_annotator{k}.csv", index=False, encoding="utf-8-sig")
    print(f"\n{len(P)} pairs on the blind sheets ({P.scene.nunique()} scenes; "
          f"{', '.join(f'{s}: {n}' for s, n in P.split.value_counts().items())}) -> {out}")
    print("which_has_...: A / B / neither / both / unsure;  direction: appear / vanish;  "
          "time_s: when it happens in that video;  other_video_...: yes / no / unsure")


if __name__ == "__main__":
    main()
