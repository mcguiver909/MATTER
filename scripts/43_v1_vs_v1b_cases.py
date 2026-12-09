"""What the corrected existence check changed, case by case (prereg §17/§19; development cases, 12/09).

On the 200 human-checked sentences (these were looked at while v1b was designed, so this is a development view,
not an independent evaluation): for human-confirmed V1/V2 statements, did the method have a trusted event within
±0.5 s of the stated time under v1 (R-full) and under v1b (R-exist)? For human-N videos, did it call a violation?
Reads <v1>/results/human200_<split>.csv and <v1b>/results/human200_<split>.csv written by 33_human_subset.py
(run it on work_v1b with --rule R-exist first).

  python scripts/33_human_subset.py $S <v1b tokens> --human ... --rule R-exist
  python scripts/43_v1_vs_v1b_cases.py --v1 work --v1b work_v1b
"""
import argparse
from pathlib import Path
import pandas as pd


def compare(A: pd.DataFrame, B: pd.DataFrame) -> pd.DataFrame:
    k = ["no", "video_id"]
    M = A.merge(B, on=k, suffixes=("_v1", "_v1b"))
    M = M[M.processed_v1 & M.processed_v1b] if "processed_v1" in M else M
    rows = []
    Y = M[(M.human_v1 == "Y") & M.human_pattern_v1.isin(["V1", "V2"]) & M["time_any_0.5_v1"].notna()]
    a, b = Y["time_any_0.5_v1"].astype(bool), Y["time_any_0.5_v1b"].astype(bool)
    rows += [dict(group="human Y, V1/V2 with a time", outcome=o, n=int(n)) for o, n in
             (("hit in both", (a & b).sum()), ("fixed by v1b (v1 missed)", (~a & b).sum()),
              ("lost by v1b (v1 hit)", (a & ~b).sum()), ("missed in both", (~a & ~b).sum()))]
    N = M[M.human_v1 == "N"].drop_duplicates("video_id")
    fa, fb = N.verdict_v1 == "violation", N.verdict_v1b == "violation"
    rows += [dict(group="human N videos", outcome=o, n=int(n)) for o, n in
             (("violation in both", (fa & fb).sum()), ("false alarm removed by v1b", (fa & ~fb).sum()),
              ("new false alarm in v1b", (~fa & fb).sum()), ("no violation in both", (~fa & ~fb).sum()))]
    return pd.DataFrame(rows), M


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v1", default="work")
    ap.add_argument("--v1b", default="work_v1b")
    ap.add_argument("--split", default="trainval")
    a = ap.parse_args()
    A = pd.read_csv(Path(a.v1) / "results" / f"human200_{a.split}.csv")
    B = pd.read_csv(Path(a.v1b) / "results" / f"human200_{a.split}.csv")
    T, M = compare(A, B)
    out = Path(a.v1b) / "results"
    T.to_csv(out / f"v1_vs_v1b_cases_{a.split}.csv", index=False)
    M.to_csv(out / f"v1_vs_v1b_rows_{a.split}.csv", index=False)
    print("development cases (the 200 sentences were seen while designing v1b):")
    print(T.to_string(index=False))
    print("->", out / f"v1_vs_v1b_cases_{a.split}.csv", "(per-statement rows next to it, for picking slide examples)")


if __name__ == "__main__":
    main()
