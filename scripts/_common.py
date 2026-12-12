"""Shared helpers for the numbered pipeline scripts.

Protocols (plan §3, §5.6 step 6): `--set protocol=lomo:<Model>` (leave one generation model out: train/val on
the other models' train/val scenes, test on the held-out model's test scenes) or `protocol=view:ego2exo` /
`view:exo2ego`. Calibration, features, training and results of a protocol go to work/protocols/<name>/;
per-video perception outputs (work/series) are shared.
"""
from __future__ import annotations
import argparse
import hashlib
import time
import os
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from matter.config import load_config, work_dir  # noqa: E402

PROTOCOL_DIRS = {"calib", "results", "features", "videomae", "pilot_cards"}
EVAL_SUBSETS = ["P", "HN", "CN"]                 # E1–E3 (P_unk is resolved before evaluation, plan §3)


def parser(desc: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--config", default=str(ROOT / "configs/default.yaml"))
    p.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. paths.videos=/data/v")
    return p


def setup(p: argparse.ArgumentParser):
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    cfg.setdefault("protocol", None)
    return a, cfg


def wd(cfg, *parts) -> Path:
    """work dir; protocol-specific for calibration / features / results."""
    proto = cfg.get("protocol")
    if proto and parts and parts[0] in PROTOCOL_DIRS:
        return work_dir(cfg, "protocols", proto.replace(":", "_"), *parts)
    return work_dir(cfg, *parts)


def bad_videos() -> set:
    f = ROOT / "configs/bad_videos.txt"
    return {l.split("#")[0].strip() for l in f.read_text().splitlines() if l.split("#")[0].strip()} if f.exists() else set()


def apply_protocol(V: pd.DataFrame, proto: str | None) -> pd.DataFrame:
    if not proto:
        return V
    kind, arg = proto.split(":", 1)
    V = V.copy()
    if kind == "lomo":
        held = V["model"] == arg
        V.loc[held & (V["split"] != "test"), "split"] = "drop"
        V.loc[~held & (V["split"] == "test"), "split"] = "drop"
    elif kind == "view":
        src, dst = arg.split("2")
        V.loc[(V["view"] == dst) & (V["split"] != "test"), "split"] = "drop"
        V.loc[(V["view"] == src) & (V["split"] == "test"), "split"] = "drop"
    else:
        raise ValueError(proto)
    return V[V["split"] != "drop"]


def videos(cfg) -> pd.DataFrame:
    """Video table with subset and split (output of 02, updated by 05b), corrupted files removed."""
    f = work_dir(cfg) / "videos.pkl"
    if not f.exists():
        sys.exit(f"{f} not found: run scripts/02_labels_and_splits.py first")
    V = pd.read_pickle(f)
    V = V[~V["filename"].isin(bad_videos())]
    return apply_protocol(V, cfg.get("protocol"))


def vmae_labeled(cfg, task: str) -> pd.DataFrame:
    """P / HN / CN videos with a file and the VideoMAE label y of `task` (e3: P vs rest, e4: P + HN vs CN)."""
    V = videos(cfg)
    lab = V[(V.video_path.fillna("") != "") & V.subset.isin(["P", "HN", "CN"])]
    y = (lab.subset == "P") if task == "e3" else lab.subset.isin(["P", "HN"])
    return lab.assign(y=y.astype(int))


def series_path(cfg, video_id: str, folder: str = "series") -> Path:
    return work_dir(cfg, folder) / f"{video_id}.pkl"


def load_all_series(cfg, ids, min_area: float | None = None, folder: str = "series") -> dict:
    """Per-video measurement outputs with the analysis-time minimum object area applied."""
    from matter.pipeline import load
    from matter.engine.series import apply_min_area
    thr = cfg["measure"].get("min_object_area", 0.001) if min_area is None else min_area
    out = {}
    for v in ids:
        f = series_path(cfg, v, folder)
        if f.exists():
            d = load(f)
            d["objs"] = apply_min_area(d["objs"], thr)
            out[v] = d
    return out


def dev_filenames(cfg) -> set:
    names = set()
    for lst in cfg["data"].get("dev_video_lists") or []:
        f = Path(lst) if Path(lst).is_absolute() else ROOT / lst
        if f.exists():
            names |= {l.strip().replace(".mp4", "") for l in f.read_text().splitlines() if l.strip()}
    return names


FROZEN_KEYS = ("perception", "measure", "interaction")


def freeze_check(cfg, allow_change: bool = False, note: str = ""):
    """Record the extraction settings at the start of full extraction (plan §3 '설정 동결'); refuse silent
    changes afterwards. A deliberate change is logged with its reason in work/freeze_log.jsonl."""
    snap = {k: cfg[k] for k in FROZEN_KEYS}
    h = hashlib.sha1(json.dumps(snap, sort_keys=True, default=str).encode()).hexdigest()[:12]
    f = work_dir(cfg) / "frozen_config.yaml"
    log = work_dir(cfg) / "freeze_log.jsonl"
    if not f.exists():
        # several shards start at once: write to a temp file and rename (atomic), so no shard reads a half file
        tmp = f.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(yaml.safe_dump(dict(hash=h, settings=snap), allow_unicode=True))
        try:
            os.link(tmp, f)                      # fails if another shard created it first
            with open(log, "a") as fh:
                fh.write(json.dumps(dict(event="freeze", hash=h, note=note)) + "\n")
            tmp.unlink(missing_ok=True)
            return h
        except FileExistsError:
            tmp.unlink(missing_ok=True)
    old = None
    for _ in range(50):                          # another shard may still be writing (old non-atomic writers)
        old = yaml.safe_load(f.read_text())
        if isinstance(old, dict) and "hash" in old:
            break
        time.sleep(0.2)
    if old["hash"] != h:
        if not allow_change:
            sys.exit(f"extraction settings differ from the frozen ones ({old['hash']} -> {h}). "
                     "Re-run with --allow-change --note '<reason>' to record a deliberate change.")
        with open(log, "a") as fh:
            fh.write(json.dumps(dict(event="change", old=old["hash"], new=h, note=note)) + "\n")
        f.write_text(yaml.safe_dump(dict(hash=h, settings=snap), allow_unicode=True))
    return h


def smoke_subset(V, limit: int):
    """Smoke-test subset shared by 61/62 (audit I-19): limit//3 videos per subset, one video per scene, generators
    taken in round-robin order so every generator is represented."""
    if not limit:
        return V
    import pandas as pd
    V = V.sample(frac=1, random_state=0)
    out = []
    for _, g in V.groupby("subset"):
        g = g.drop_duplicates("scene").copy()
        g["_rr"] = g.groupby("model").cumcount()
        out.append(g.sort_values(["_rr", "model"]).head(max(1, limit // 3)).drop(columns="_rr"))
    return pd.concat(out)


def load_raw(cfg, raw: str, video_id: str):
    """Raw perception cache of one video (None if missing). Read only."""
    import gzip
    import pickle
    f = work_dir(cfg, raw) / f"{video_id}.pkl.gz"
    if not f.exists():
        return None
    with gzip.open(f, "rb") as g:
        return pickle.load(g)


def _quiet(fn_arg):
    fn, arg = fn_arg
    import traceback
    try:
        return fn(arg), None
    except Exception:  # noqa: BLE001  one broken video must not stop a full run; the caller reports it
        return None, traceback.format_exc()


def pmap(fn, args: list, workers: int = 1, every: int = 200):
    """Ordered map over videos, optionally in `workers` processes. Yields (arg, result, error traceback or None)."""
    t0 = time.time()
    if workers <= 1:
        it = map(_quiet, ((fn, x) for x in args))
        pool = None
    else:
        import multiprocessing as mp
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[k] = "1"                      # children only (spawn re-reads the environment)
        pool = mp.get_context("spawn").Pool(workers)
        it = pool.imap(_quiet, ((fn, x) for x in args), chunksize=4)
    for i, (x, (res, err)) in enumerate(zip(args, it)):
        if (i + 1) % every == 0:
            print(f"{i + 1}/{len(args)} videos, {time.time() - t0:.0f}s", flush=True)
        yield x, res, err
    if pool is not None:
        pool.close()
        pool.join()


def git_commit() -> str:
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def md_table(d: pd.DataFrame) -> str:
    """Markdown table with the index as first column (pandas.to_markdown needs the optional package tabulate)."""
    head = [str(d.index.name or "")] + [str(c) for c in d.columns]
    rows = [[str(i)] + [str(x) for x in r] for i, r in zip(d.index, d.itertuples(index=False))]
    return "\n".join("| " + " | ".join(r) + " |" for r in [head, ["---"] * len(head)] + rows)
