"""Is VideoPhy-2 a better main dataset for MATTER? (12/09) Count, before running MATTER on anything, how many
generated videos carry a human judgment on a rule that MATTER can measure.

VideoPhy-2 (Bansal et al., ICLR 2026; public on Hugging Face) lists for each generated video the candidate physics
rules that human annotators marked as followed / not followed / cannot be determined, plus rules they added
(human_violated_rules). For each MATTER event type
  existence   an object appears or vanishes without cause (V1 / V2)
  rigid size  a rigid object grows or shrinks / keeps its size
  liquid      the amount or level of a contained liquid changes / is kept
we count positives (a rule of that type not followed or added as violated) and negatives (a rule of that type
followed, none of that type violated, the video's rules otherwise judgeable), per split and generator, and write a
sample sheet (video URL + matched rule) so that two people can check on the videos whether the event is clear.

The rule texts are matched with keyword patterns (below); the sheet is there to check the patterns too.
Downloads only the annotation tables (no videos) to --out (default ~/ghj/data/videophy2). Public data, no token.

  python scripts/40_videophy2_survey.py                      # counts + sheets
  python scripts/40_videophy2_survey.py --per-type 25        # sample size per type and label
"""
from __future__ import annotations
import argparse
import ast
import re
from pathlib import Path
import pandas as pd

TYPES = {
    "existence": r"\b(disappear\w*|vanish\w*|appear\w* (out of|from) nowhere|materiali[sz]\w*|pops? (up|into)|"
                 r"out of (thin air|nowhere)|cease\w* to exist|object permanence|(remain|stay)\w* (present|visible|in the scene)|"
                 r"duplicat\w*|multipl(y|ies|ied)|spontaneously appear\w*|emerge\w* from nothing|number of)\b",
    "rigid size": r"\b(size|shrink\w*|grow\w* (larger|bigger|smaller)|enlarg\w*|dimension\w*|scale\w*|"
                  r"become\w* (larger|smaller|bigger))\b",
    "liquid": r"\b((water|liquid|coffee|milk|juice|wine|tea|beer|soda) (level|amount|volume)|level of (the )?"
              r"(water|liquid)|amount of (water|liquid)|volume of (water|liquid)|fill\w*|overflow\w*|"
              r"(cup|glass|bottle|bowl|pot|container|jug|pitcher|bucket) (is |becomes )?(full|empty))\b",
}
LISTS = ("physics_rules_followed", "physics_rules_unfollowed", "physics_rules_cannot_be_determined",
         "human_violated_rules")


def as_list(x) -> list[str]:
    if isinstance(x, list):
        return [str(v) for v in x]
    if not isinstance(x, str) or x.strip() in ("", "[]", "nan"):
        return []
    try:
        v = ast.literal_eval(x)
        return [str(t) for t in v] if isinstance(v, (list, tuple)) else [str(v)]
    except (ValueError, SyntaxError):
        return [t.strip() for t in re.split(r"\n|;", x) if t.strip()]


def match(rules: list[str], pat: str) -> list[str]:
    return [r for r in rules if re.search(pat, r, re.I)]


def survey(df: pd.DataFrame, split: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, items = [], []
    for i, r in df.iterrows():
        L = {c: as_list(r.get(c)) for c in LISTS}
        bad = L["physics_rules_unfollowed"] + L["human_violated_rules"]
        for t, pat in TYPES.items():
            pos, fol, unk = match(bad, pat), match(L["physics_rules_followed"], pat), \
                match(L["physics_rules_cannot_be_determined"], pat)
            label = "violated" if pos else ("followed" if fol else ("cannot_tell" if unk else None))
            if label is None:
                continue
            rule = (pos or fol or unk)[0]
            rows.append(dict(split=split, type=t, label=label, model=r.get("model_name"), pc=r.get("pc"),
                             sa=r.get("sa"), video_url=r.get("video_url"), caption=r.get("caption"),
                             action=r.get("action"), category=r.get("category")))
            items.append(dict(split=split, type=t, label=label, model=r.get("model_name"), pc=r.get("pc"),
                              video_url=r.get("video_url"), caption=r.get("caption"), rule=rule,
                              human_clear_event="", same_object_and_direction="", note=""))
    return pd.DataFrame(rows), pd.DataFrame(items)


def load_split(repo: str, out: Path) -> pd.DataFrame:
    from huggingface_hub import hf_hub_download, list_repo_files
    files = [f for f in list_repo_files(repo, repo_type="dataset") if f.endswith((".csv", ".parquet", ".json", ".jsonl"))]
    if not files:
        raise SystemExit(f"{repo}: no table file found")
    f = sorted(files, key=lambda x: (not x.endswith(".csv"), x))[0]
    p = Path(hf_hub_download(repo, f, repo_type="dataset", local_dir=out / repo.split("/")[-1]))
    return (pd.read_csv(p) if p.suffix == ".csv" else pd.read_parquet(p) if p.suffix == ".parquet"
            else pd.read_json(p, lines=p.suffix == ".jsonl"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(Path.home() / "ghj/data/videophy2"))
    ap.add_argument("--per-type", type=int, default=20)
    ap.add_argument("--repos", nargs="*", default=["videophysics/videophy2_train", "videophysics/videophy2_test"])
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    allc, alli = [], []
    for repo in a.repos:
        df = load_split(repo, out)
        miss = [c for c in LISTS if c not in df.columns]
        print(f"{repo}: {len(df)} rows, {df.video_url.nunique() if 'video_url' in df else '?'} videos; "
              f"columns missing: {miss or 'none'}")
        c, it = survey(df, repo.split("_")[-1])
        allc.append(c)
        alli.append(it)
    C, I = pd.concat(allc), pd.concat(alli)
    tab = C.pivot_table(index=["split", "type"], columns="label", values="video_url", aggfunc="nunique", fill_value=0)
    print("\nvideos per MATTER event type and human label (unique video URLs):")
    print(tab.to_string())
    div = (C[C.label != "cannot_tell"].groupby(["split", "type", "label"])
           .agg(videos=("video_url", "nunique"), prompts=("caption", "nunique"), actions=("action", "nunique"),
                generators=("model", "nunique")))
    print("\ndiversity (distinct prompts / actions / generators behind the videos):")
    print(div.to_string())
    div.to_csv(out / "survey_diversity.csv")
    # same-prompt pairs (PhyProbe-style correspondence): prompts with a violated AND a followed video of one type
    vf = C[C.label != "cannot_tell"].groupby(["split", "type", "caption"]).label.agg(set)
    both = vf[vf.map(lambda s_: {"violated", "followed"} <= s_)]
    pairs = both.reset_index().groupby(["split", "type"]).caption.nunique().rename("prompts_with_both")
    print("\nprompts with both a violated and a followed video of the same type (same-prompt pairs):")
    print(pairs.to_string() if len(pairs) else "  none")
    pairs.to_csv(out / "survey_same_prompt.csv")
    print("\nviolated / followed by generator (all splits):")
    print(C[C.label != "cannot_tell"].pivot_table(index=["type", "model"], columns="label", values="video_url",
                                                  aggfunc="nunique", fill_value=0).to_string())
    tab.to_csv(out / "survey_counts.csv")
    sheet = (I[I.label != "cannot_tell"].groupby(["type", "label"], group_keys=False)
             .apply(lambda g: g.sample(min(len(g), a.per_type), random_state=0)))
    sheet.to_csv(out / "survey_sheet.csv", index=False, encoding="utf-8-sig")
    print(f"\ncounts -> {out / 'survey_counts.csv'}\nsheet  -> {out / 'survey_sheet.csv'}  "
          f"({len(sheet)} rows: open each video_url, fill human_clear_event / same_object_and_direction)")


if __name__ == "__main__":
    main()
