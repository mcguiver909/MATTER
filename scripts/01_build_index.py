"""Build the video index: metadata + file paths + source-scene ids (+ optional ffprobe of every file)."""
from _common import parser, setup, work_dir
from matter.data.index import load_metadata, attach_paths, scene_id, view_of, probe_video

p = parser(__doc__)
p.add_argument("--probe", action="store_true", help="read fps / frames / size of every video (slow)")
a, cfg = setup(p)
meta = load_metadata(cfg["paths"]["metadata"])
df = attach_paths(meta, cfg["paths"]["videos"])
df["scene"] = df["filename"].map(scene_id)
df["view"] = df["filename"].map(view_of)
missing = int((~df["exists"]).sum())
if a.probe:
    info = df.loc[df["exists"], "video_path"].map(probe_video)
    for k in ("fps", "n_frames", "width", "height", "duration"):
        df.loc[info.index, k] = info.map(lambda d: d.get(k))
out = work_dir(cfg) / "index.pkl"
df.to_pickle(out)
print(f"{len(df)} videos, {df['scene'].nunique()} source scenes, {missing} without a file -> {out}")
print("NOTE: the plan text states 4,179 source scenes; this count groups by file-name stem and should be "
      "used (or the grouping rule revisited) before the split is frozen.")
