"""Source-scene splits (70/10/20) with development scenes forced out of the test split (plan §3)."""
from __future__ import annotations
import numpy as np
import pandas as pd


def scene_split(videos: pd.DataFrame, ratio=(0.7, 0.1, 0.2), seed: int = 0,
                dev_filenames: set[str] | None = None, stratify_col: str = "subset") -> pd.DataFrame:
    """Assign train/val/test per *scene*; every video of a scene shares the split.

    Scenes are stratified by their dominant subset so that P/HN/CN proportions are similar.
    Scenes containing any development video (pilot / dev validation) go to train or val only.
    """
    rng = np.random.default_rng(seed)
    v = videos.copy()
    dev_scenes = set(v.loc[v["filename"].isin(dev_filenames or set()), "scene"])
    order = {"P": 0, "P_unk": 1, "P_out": 2, "HN": 3, "CN": 4, "U": 5}
    sc = (v.assign(o=v[stratify_col].map(order).fillna(9))
            .groupby("scene")["o"].min().rename("stratum").reset_index())
    sc["dev"] = sc["scene"].isin(dev_scenes)
    assign = {}
    for _, g in sc.groupby("stratum"):
        scenes = g["scene"].to_numpy()
        rng.shuffle(scenes)
        n = len(scenes)
        n_tr, n_va = int(round(n * ratio[0])), int(round(n * ratio[1]))
        for i, s in enumerate(scenes):
            assign[s] = "train" if i < n_tr else ("val" if i < n_tr + n_va else "test")
    # move dev scenes out of test (swap with random non-dev train scenes of the same stratum)
    for _, g in sc.groupby("stratum"):
        dev_test = [s for s in g.loc[g["dev"], "scene"] if assign[s] == "test"]
        donors = [s for s in g.loc[~g["dev"], "scene"] if assign[s] == "train"]
        rng.shuffle(donors)
        for s in dev_test:
            assign[s] = "train"
            if donors:
                assign[donors.pop()] = "test"
    v["split"] = v["scene"].map(assign)
    v["dev_scene"] = v["scene"].isin(dev_scenes)
    return v


def check_split(v: pd.DataFrame) -> dict:
    leaks = v.groupby("scene")["split"].nunique().gt(1).sum()
    dev_in_test = int((v["dev_scene"] & (v["split"] == "test")).sum())
    tab = pd.crosstab(v["subset"], v["split"])
    return dict(scene_leaks=int(leaks), dev_videos_in_test=dev_in_test, table=tab)



def cap_subsets(v: pd.DataFrame, caps: dict | None, seed: int = 0, keep_filenames: set[str] | None = None) -> pd.DataFrame:
    """Keep about caps[subset] videos of each capped subset, sampled by source scene (v3.15 time budget).

    The rest of a capped subset becomes '<subset>_rest' and is never extracted, trained on or evaluated.
    Whole scenes are kept or dropped; development (pilot) videos are always kept. Applied after the scene
    split, so the train / val / test assignment does not change. caps: {subset: n or None (= all), 0 = none}."""
    v = v.copy()
    keep_f = keep_filenames or set()
    rng = np.random.default_rng(seed)
    for sub, n_max in (caps or {}).items():
        if n_max is None:
            continue
        g = v[v["subset"] == sub]
        if len(g) <= n_max:
            continue
        forced = set(g.loc[g["filename"].isin(keep_f), "scene"])
        scenes = np.array(sorted(set(g["scene"]) - forced))
        rng.shuffle(scenes)
        per_scene = g.groupby("scene").size()
        kept, total = set(forced), int(per_scene.reindex(list(forced)).fillna(0).sum())
        for s in scenes:
            if total >= n_max:
                break
            kept.add(s)
            total += int(per_scene[s])
        v.loc[(v["subset"] == sub) & ~v["scene"].isin(kept), "subset"] = f"{sub}_rest"
    return v


def cap_hn(v: pd.DataFrame, n_max: int | None, seed: int = 0, keep_filenames: set[str] | None = None) -> pd.DataFrame:
    """HN-only shortcut of cap_subsets."""
    return cap_subsets(v, {"HN": n_max} if n_max else None, seed, keep_filenames)


def crossfit_folds(df: pd.DataFrame, n_folds: int = 5, seed: int = 0, pos_col: str = "y") -> pd.Series:
    """Scene-level folds over the given (train) rows for cross-fitted features (code review 12/06, item 2).

    Every video of a scene gets the same fold. Scenes with any positive and the rest are shuffled separately and
    dealt round-robin, so each fold holds about the same number of positive scenes. -> fold per row (df index)."""
    rng = np.random.default_rng(seed)
    pos = df.groupby("scene")[pos_col].max()
    fold, k = {}, 0
    for has_pos in (True, False):
        scenes = np.array(sorted(pos.index[(pos > 0) == has_pos]), dtype=object)
        rng.shuffle(scenes)
        for sc in scenes:
            fold[sc] = k % n_folds
            k += 1
    return df["scene"].map(fold).astype(int)
