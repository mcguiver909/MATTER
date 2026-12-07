"""Dataset part of the submission (course guideline: 'source code and dataset'): the subsets and splits we built.

  python scripts/23_export_splits.py $S            -> data/physion_eval_splits.csv (commit this file)

One row per Physion-Eval video: video_id, filename, scene (source scene), model (generator), view, subset
(P / P_unk / P_out / HN / CN / U, from the LLM labels of the expert text), split (scene-level train / val / test),
processed (in the 3,231 videos we ran perception on), extraction_failed (SAM tracking failed, excluded).
No caption or expert text is written (dataset sentences never go into git), so the file can be shared; the videos
themselves are downloaded from Physion-Eval by each user (we do not redistribute them).
"""
from pathlib import Path
import pandas as pd
from _common import parser, setup, videos, work_dir

COLS = ["video_id", "filename", "scene", "model", "view", "subset", "split"]


def export(V: pd.DataFrame, series_ids: set, raw_ids: set) -> pd.DataFrame:
    out = V[[c for c in COLS if c in V.columns]].copy()
    out["processed"] = out.video_id.isin(raw_ids | series_ids)
    out["extraction_failed"] = out.video_id.isin(raw_ids) & ~out.video_id.isin(series_ids)
    return out.sort_values(["split", "subset", "video_id"]).reset_index(drop=True)


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data" / "physion_eval_splits.csv"))
    p.add_argument("--series", default="series")
    p.add_argument("--raw", default="raw")
    a, cfg = setup(p)
    V = videos(cfg)
    stem = lambda f: f.name.split(".")[0]  # noqa: E731
    ser = {stem(f) for f in work_dir(cfg, a.series).glob("*.pkl*")}
    raw = {stem(f) for f in work_dir(cfg, a.raw).glob("*.pkl*")}
    T = export(V, ser, raw)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    T.to_csv(a.out, index=False)
    print(T.groupby(["split", "subset"]).size().unstack(fill_value=0).to_string())
    print(f"processed {int(T.processed.sum())}, extraction failed {int(T.extraction_failed.sum())} -> {a.out}")
