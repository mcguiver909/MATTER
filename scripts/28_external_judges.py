"""Released physics judges as external baselines (12/08 pre-registration §10.4). Runs in the matter env; the judges
themselves run in a separate env through scripts/run_external.sh (docs/EXTERNAL_JUDGES.md).

  make   python scripts/28_external_judges.py $S make --split val --n 20     # Friday development check
         python scripts/28_external_judges.py $S make --split test           # Monday, after the freeze
  score  python scripts/28_external_judges.py $S score --split val|test

Judges and inputs (official settings: 32 uniformly sampled frames over the whole video)
  VideoCon-Physics   official entailment_inference.py; P(yes) to "Does this video follow the physical laws?";
                     violation score = 1 - P(yes). External baseline for E4 (general physics), E1–E3 also reported.
  VideoPhy-2 rule    tools/videophy2_rule_raw.py (raw text kept); fixed conservation rules chosen from the caption's
                     nouns (lexicon + reviewed noun table), never from expert text or labels; per video: any 0 ->
                     violated, all judged 1 -> followed, else indeterminate; parse failures counted separately.
  VideoPhy-2 pc      1–5 physical-commonsense score, violation score = 6 - score; supplementary for E4.

Outputs  work/external/<split>/{*_in.csv, *_out.csv, check.json, results.json, per_video.csv};
         'score' on val writes work/external/ready_<judge> for every judge whose output passed the format check.
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from _common import parser, setup, videos, wd, EVAL_SUBSETS
from matter.eval.metrics import auroc
from matter.perception.prompts import caption_nouns, other_nouns, NOUN2MAT
from matter.data.noun_materials import load_table

RULES = {
    "rigid": "The intact solid object keeps its physical size, and it does not appear from or vanish into nothing, "
             "even when the camera or viewpoint changes.",
    "liquid": "The amount of liquid changes only when liquid visibly flows in, flows out, or is wiped away; "
              "liquid does not appear from or vanish into nothing.",
    "generic": "No object or material appears from nothing or vanishes into nothing.",
}
PROMPT_VIDEOCON = ("The following is a conversation between a curious human and AI assistant. The assistant gives "
                   "helpful, detailed, and polite answers to the user's questions.\nHuman: <|video|>\n"
                   "Human: Does this video follow the physical laws?\nAI: ")
TASKS = {"E1": (["P"], ["CN"]), "E2": (["P"], ["HN"]), "E3": (["P"], ["HN", "CN"]), "E4": (["P", "HN"], ["CN"])}
JUDGES = ("videocon", "vp2_rule", "vp2_pc")


def rule_kinds(caption: str, table: dict) -> list[str]:
    """Materials named in the caption -> which fixed rules to ask (§10.4)."""
    nouns = caption_nouns(caption, 6) + other_nouns(caption, caption_nouns(caption, 6), 6)
    mats = {NOUN2MAT.get(n) or table.get(n.lower(), "unknown") for n in nouns}
    kinds = [k for k, ms in (("rigid", {"rigid"}), ("liquid", {"liquid", "liquid_surface"})) if mats & ms]
    return kinds or ["generic"]


def make(cfg, a):
    V = videos(cfg)
    V = V[V.subset.isin(EVAL_SUBSETS) & (V.split == a.split) & V.video_path.fillna("").ne("")]
    if a.n:
        V = V.groupby("subset", group_keys=False).apply(lambda g: g.sample(min(len(g), max(1, a.n // 3)),
                                                                         random_state=0))
    table = load_table(cfg["measure"].get("noun_table", "docs/noun_materials.csv"))
    o = wd(cfg, "external", a.split)
    o.mkdir(parents=True, exist_ok=True)
    V[["video_id", "video_path", "subset", "model"]].to_csv(o / "videos.csv", index=False)
    pd.DataFrame(dict(videopath=V.video_path, caption=PROMPT_VIDEOCON)).to_csv(o / "videocon_in.csv", index=False)
    pd.DataFrame(dict(videopath=V.video_path, caption="")).to_csv(o / "vp2_pc_in.csv", index=False)
    rows = [dict(videopath=r.video_path, rule=RULES[k], video_id=r.video_id, rule_kind=k)
            for r in V.itertuples() for k in rule_kinds(r.caption, table)]
    R = pd.DataFrame(rows)
    R.to_csv(o / "vp2_rule_in.csv", index=False)
    print(f"{len(V)} videos ({V.subset.value_counts().to_dict()}), {len(R)} rule queries "
          f"({R.rule_kind.value_counts().to_dict()}) -> {o}")


def video_verdict(labels: list, oks: list) -> str:
    lab = [l for l, ok in zip(labels, oks) if ok]
    if any(l == 0 for l in lab):
        return "violated"
    if lab and all(l == 1 for l in lab):
        return "followed"
    return "indeterminate"


def sens_spec(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    tp, fn = int(((y == 1) & pred).sum()), int(((y == 1) & ~pred).sum())
    tn, fp = int(((y == 0) & ~pred).sum()), int(((y == 0) & pred).sum())
    return dict(sensitivity=tp / (tp + fn) if tp + fn else None, specificity=tn / (tn + fp) if tn + fp else None,
                n_pos=tp + fn, n_neg=tn + fp)


def read_videocon(f, path2id):
    if not f.exists():
        return None
    d = pd.read_csv(f, header=None, names=["videopath", "caption", "score"])
    d["video_id"] = d.videopath.map(path2id)
    return d.dropna(subset=["video_id"]).drop_duplicates("video_id", keep="last").set_index("video_id").score


def score(cfg, a):
    o = wd(cfg, "external", a.split)
    Vv = pd.read_csv(o / "videos.csv")
    path2id = dict(zip(Vv.video_path, Vv.video_id))
    check, res = {}, {}
    per = Vv.set_index("video_id")[["subset", "model"]].copy()

    s = read_videocon(o / "videocon_out.csv", path2id)
    check["videocon"] = dict(ok=s is not None and len(s) == len(Vv) and bool(s.between(0, 1).all()),
                             rows=0 if s is None else int(len(s)), expected=len(Vv))
    if s is not None:
        per["videocon_violation"] = 1 - s

    f = o / "vp2_pc_out.csv"
    if f.exists():
        d = pd.read_csv(f)
        d["video_id"] = d.videopath.map(path2id)
        col = "label" if "label" in d else "score"          # wrapper output ('label', 'parse_ok') or official
        sc = d.drop_duplicates("video_id").set_index("video_id")[col]
        check["vp2_pc"] = dict(ok=len(sc) == len(Vv) and bool(sc.dropna().between(1, 5).all())
                               and sc.notna().mean() >= 0.9, rows=int(len(sc)),
                               expected=len(Vv), parse_failures=int((~d.get("parse_ok", pd.Series(True))).sum()))
        per["vp2_pc_violation"] = 6 - sc
    else:
        check["vp2_pc"] = dict(ok=False, rows=0, expected=len(Vv))

    f = o / "vp2_rule_out.csv"
    if f.exists():
        d = pd.read_csv(f)
        n_in = len(pd.read_csv(o / "vp2_rule_in.csv"))
        g = d.groupby("video_id")
        per["vp2_rule"] = g.apply(lambda x: video_verdict(list(x.label), list(x.parse_ok)))
        counts = dict(queries=int(len(d)), violated=int((d.label == 0).sum()), followed=int((d.label == 1).sum()),
                      indeterminate=int((d.label == 2).sum()), parse_failures=int((~d.parse_ok).sum()))
        check["vp2_rule"] = dict(ok=len(d) == n_in and "raw" in d, rows=int(len(d)), expected=n_in, **counts)
    else:
        check["vp2_rule"] = dict(ok=False, rows=0)

    for t, (pos, neg) in TASKS.items():
        m = per[per.subset.isin(pos + neg)]
        y = m.subset.isin(pos).astype(int).to_numpy()
        r = {}
        for col in ("videocon_violation", "vp2_pc_violation"):
            if col in m and m[col].notna().all() and 0 < y.sum() < len(y):
                r[col.replace("_violation", "") + "_AUROC"] = auroc(y, m[col].to_numpy())
        if "vp2_rule" in per:
            v = m.vp2_rule.fillna("indeterminate")
            ev = (v != "indeterminate").to_numpy()
            r["vp2_rule_evaluable_rate"] = float(ev.mean())
            r["vp2_rule_on_evaluable"] = sens_spec(y[ev], (v[ev] == "violated").to_numpy())
            r["vp2_rule_all_indeterminate_as_followed"] = sens_spec(y, (v == "violated").to_numpy())
        res[t] = r
    per.to_csv(o / "per_video.csv")
    js = lambda x: x.item() if hasattr(x, "item") else str(x)
    json.dump(check, open(o / "check.json", "w"), indent=2, default=js)
    json.dump(res, open(o / "results.json", "w"), indent=2, default=js)
    if a.split == "val":
        for j, c in check.items():
            flag = wd(cfg, "external") / f"ready_{j}"
            if c["ok"]:
                flag.write_text(json.dumps(c, default=js))
            elif flag.exists():
                flag.unlink()
    print(json.dumps(check, indent=1, default=js))
    print(json.dumps(res, indent=1, default=js))


def main():
    ap = parser(__doc__)
    ap.add_argument("cmd", choices=["make", "score"])
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--n", type=int, default=0, help="videos for the development check (0 = all)")
    a, cfg = setup(ap)
    make(cfg, a) if a.cmd == "make" else score(cfg, a)


if __name__ == "__main__":
    main()
