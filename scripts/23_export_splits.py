"""Dataset part of the submission (course guideline: 'source code and dataset'): the subsets and splits we built.

  python scripts/23_export_splits.py $S            -> data/physion_eval_splits.csv (commit this file)

One row per Physion-Eval video: video_id, filename, scene (source scene), model (generator), view, subset
(P / P_unk / P_out / HN / CN / U, from the LLM labels of the expert text; *_rest = not sampled), split (scene-level
train / val / test), targeted (P, CN and the sampled HN: the 3,231 videos we ran perception on), processed (measured,
3,189), extraction_failed (targeted but SAM tracking failed, 42, excluded).
No caption or expert text is written (dataset sentences never go into git), so the file can be shared; the videos
themselves are downloaded from Physion-Eval by each user (we do not redistribute them).
"""
from pathlib import Path
import pandas as pd
from _common import parser, setup, videos, work_dir

COLS = ["video_id", "filename", "scene", "model", "view", "subset", "split"]


TARGET = ("P", "HN", "CN")          # HN here is the sampled part; unsampled HN is HN_rest


def export(V: pd.DataFrame, series_ids: set) -> pd.DataFrame:
    out = V[[c for c in COLS if c in V.columns]].copy()
    out["targeted"] = out.subset.isin(TARGET)
    out["processed"] = out.video_id.isin(series_ids)
    out["extraction_failed"] = out.targeted & ~out.processed
    return out.sort_values(["split", "subset", "video_id"]).reset_index(drop=True)


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data" / "physion_eval_splits.csv"))
    p.add_argument("--series", default="series")
    a, cfg = setup(p)
    V = videos(cfg)
    stem = lambda f: f.name.split(".")[0]  # noqa: E731
    ser = {stem(f) for f in work_dir(cfg, a.series).glob("*.pkl*")}
    T = export(V, ser)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    T.to_csv(a.out, index=False)
    print(T.groupby(["split", "subset"]).size().unstack(fill_value=0).to_string())
    print(f"targeted {int(T.targeted.sum())}, processed {int(T.processed.sum())}, "
          f"extraction failed {int(T.extraction_failed.sum())} -> {a.out}")
