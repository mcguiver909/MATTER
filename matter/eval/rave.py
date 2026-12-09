"""Physion-Eval-RAVE (Rigid Appear–Vanish Events, prereg §19): the subset, its ground truth from the expert
sentences, detection at a false-alarm rate fixed on val, and one-time-per-video temporal localisation with chance,
constant and unverified-track baselines and source-scene bootstrap intervals.

Patterns: V1 = vanish (E: 1 -> 0), V2 = appear (E: 0 -> 1)."""
from __future__ import annotations
import re
import numpy as np
import pandas as pd

EXIST = ("V1", "V2")
TOOLS = {"hand", "sponge", "cloth", "rag", "towel", "knife", "faucet", "stream of liquid"}


# ------------------------------------------------------------------ subset and ground truth
def _has(col: pd.Series, *keys) -> np.ndarray:
    return col.fillna("").astype(str).str.split("|").map(lambda l: any(k in l for k in keys)).to_numpy(bool)


def rave_mask(V: pd.DataFrame) -> np.ndarray:
    """P videos whose LLM labels say rigid and V1 / V2. Videos without LLM labels are never in it."""
    if "patterns_llm" not in V or "materials_llm" not in V:
        return np.zeros(len(V), bool)
    return (V.subset == "P").to_numpy() & _has(V.materials_llm, "rigid") & _has(V.patterns_llm, *EXIST)


_NUM = r"(\d+(?:\.\d+)?)"
_UNIT = r"\s*(?:s\b|sec\b|secs\b|seconds?\b)"
_INTERVALS = [
    re.compile(rf"between\s+{_NUM}(?:{_UNIT})?\s+and\s+{_NUM}{_UNIT}", re.I),
    re.compile(rf"from\s+{_NUM}(?:{_UNIT})?\s+to\s+{_NUM}{_UNIT}", re.I),
    re.compile(rf"{_NUM}(?:{_UNIT})?\s*(?:-|–|—|~|to)\s*{_NUM}{_UNIT}", re.I),
]
_SINGLE = re.compile(rf"{_NUM}{_UNIT}", re.I)


def parse_times(stmt: str, max_t: float = 30.0) -> list[tuple[float, float]]:
    """Every time in a sentence as [t0, t1]: intervals ("1.8s-5.8s", "between 3.8s and 5s", "from 0 to 2 seconds")
    and single times ("at 2.2s", "at 3 seconds") as [t, t]. Values of max_t or more are dropped."""
    s = str(stmt or "")
    out, used = [], []
    for rx in _INTERVALS:
        for m in rx.finditer(s):
            if any(m.start() < b and a < m.end() for a, b in used):
                continue
            a, b = float(m.group(1)), float(m.group(2))
            if a < max_t and b < max_t and a <= b:
                out.append((a, b))
                used.append((m.start(), m.end()))
    for m in _SINGLE.finditer(s):
        if any(m.start() < b and a < m.end() for a, b in used):
            continue
        t = float(m.group(1))
        if t < max_t:
            out.append((t, t))
    return sorted(set(out))


def norm_noun(w) -> str:
    """Lower case, singular (simple English rules)."""
    w = str(w or "").strip().lower()
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and re.search(r"(ches|shes|sses|xes|oes)$", w):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def statement_nouns(stmt: str, llm_object=None) -> frozenset:
    """Lexicon nouns named in the sentence, plus the LLM's object head noun; normalised."""
    from matter.perception.prompts import NOUN2MAT, _WORD
    out = {norm_noun(n) for n in NOUN2MAT if _WORD[n].search(str(stmt or ""))}
    if isinstance(llm_object, str) and llm_object.strip():
        out.add(norm_noun(llm_object.split()[-1]))
    return frozenset(x for x in out if x)


def pattern_list(x) -> list:
    """llm_patterns as stored (list, tuple, numpy array, None or NaN) -> list of str."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return []
    if isinstance(x, str):
        return [p for p in x.split("|") if p]
    return [str(p) for p in list(x)]


def gt_from_statements(S: pd.DataFrame, ids) -> dict:
    """video_id -> [(t0, t1, patterns, nouns)] from LLM 'yes', rigid, V1/V2 sentences of the given videos."""
    ids = set(ids)
    S = S[S.video_id.isin(ids) & (S.llm_conservation == "yes") & (S.llm_material == "rigid")]
    out = {}
    for r in S.itertuples():
        pats = frozenset(p for p in pattern_list(r.llm_patterns) if p in EXIST)
        if not pats:
            continue
        nouns = statement_nouns(r.statement, getattr(r, "llm_object", None))
        for t0, t1 in parse_times(r.statement):
            out.setdefault(r.video_id, []).append((t0, t1, pats, nouns))
    return out


def gt_from_events_csv(gt: pd.DataFrame, ids) -> dict:
    """Fallback without statements_llm.pkl: 17's table (first time of each sentence, first pattern)."""
    g = gt[gt.t.notna() & gt.pattern.isin(EXIST) & gt.video_id.isin(set(ids))]
    if "material" in g:
        g = g[g.material.fillna("rigid") == "rigid"]
    out = {}
    for r in g.itertuples():
        o = getattr(r, "obj_cat", None)
        nouns = frozenset({norm_noun(o)}) if isinstance(o, str) and o.strip() else frozenset()
        out.setdefault(r.video_id, []).append((float(r.t), float(r.t), frozenset({r.pattern}), nouns))
    return out


# ------------------------------------------------------------------ predictions
def top_event(events, tau_c: float):
    """The trusted discrete V1/V2 event with the largest Z (ties: larger C, then earlier t); None if none."""
    from matter.engine.core import trusted
    ev = [e for e in trusted(events, tau_c) if e.source == "discrete" and e.pattern in EXIST and np.isfinite(e.t)]
    if not ev:
        return None
    return sorted(ev, key=lambda e: (-(e.Z if np.isfinite(e.Z) else -np.inf), -e.C, e.t))[0]


def has_violation(events, tau_c: float, exist_only: bool) -> bool:
    from matter.engine.core import trusted
    tr = trusted(events, tau_c)
    if exist_only:
        tr = [e for e in tr if e.source == "discrete" and e.pattern in EXIST]
    return len(tr) > 0


def unverified_track_time(objs) -> float:
    """Baseline without MATTER's checks: the earliest vanish / appear candidate of any audited track (tools excluded),
    verified or not, transient or not — the time a track simply ends or starts. NaN if none."""
    ts = [d.t for o in objs if o.obj.split("#")[0] not in TOOLS
          for d in getattr(o, "disc", []) if d.kind in ("vanish", "appear") and np.isfinite(d.t)]
    return float(min(ts)) if ts else np.nan


# ------------------------------------------------------------------ scoring
def _dist(p: float, g) -> float:
    return max(g[0] - p, 0.0, p - g[1])


def time_hits(pred_t: np.ndarray, gts: list, tol: float) -> np.ndarray:
    """1 if the prediction is within tol of any ground-truth time or interval of the video, else 0 (also when there
    is no prediction: a miss stays in the denominator)."""
    out = np.zeros(len(gts))
    for i, (p, g) in enumerate(zip(pred_t, gts)):
        if np.isfinite(p) and g:
            out[i] = float(min(_dist(p, x) for x in g) <= tol)
    return out


def abs_err(pred_t: np.ndarray, gts: list) -> np.ndarray:
    return np.array([min(_dist(p, x) for x in g) if np.isfinite(p) and g else np.nan for p, g in zip(pred_t, gts)])


def matched_gt(p: float, g: list, tol: float):
    """The ground-truth entry nearest to p if within tol (for type / object agreement), else None."""
    if not np.isfinite(p) or not g:
        return None
    best = min(g, key=lambda x: _dist(p, x))
    return best if _dist(p, best) <= tol else None


def object_match(event_obj: str, nouns: frozenset, synonyms: dict | None = None) -> bool:
    """Exact (normalised) match of the event's object noun with a noun of the sentence; with a synonym table,
    both sides are first mapped to their group name."""
    e = norm_noun(str(event_obj or "").split("#")[0])
    if not e or not nouns:
        return False
    if synonyms:
        canon = lambda w: synonyms.get(w, w)
        return canon(e) in {canon(n) for n in nouns}
    return e in nouns


def load_synonyms(path) -> dict:
    """YAML {group: [words]} -> {normalised word: group}."""
    import yaml
    groups = yaml.safe_load(open(path)) or {}
    return {norm_noun(w): g for g, ws in groups.items() for w in [g, *ws]}


def chance_hits(pred_t: np.ndarray, gts: list, tol: float, n: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """Hit rate when the predicted times are shuffled among the videos that have a prediction (misses stay misses):
    mean and 95% interval over n permutations."""
    rng = np.random.default_rng(seed)
    have = np.where(np.isfinite(pred_t))[0]
    if len(have) == 0 or len(gts) == 0:
        return 0.0, 0.0, 0.0
    vals = []
    for _ in range(n):
        p = np.full(len(pred_t), np.nan)
        p[have] = pred_t[rng.permutation(have)]
        vals.append(time_hits(p, gts, tol).mean())
    return float(np.mean(vals)), float(np.quantile(vals, .025)), float(np.quantile(vals, .975))


def scene_boot_mean_diff(a: np.ndarray, b: np.ndarray, scenes, n_boot: int = 2000, seed: int = 0):
    """Mean(a) − mean(b) on the same videos with a source-scene bootstrap 95% interval."""
    a, b, scenes = np.asarray(a, float), np.asarray(b, float), np.asarray(scenes)
    rng = np.random.default_rng(seed)
    uniq = np.unique(scenes)
    idx_of = {u: np.where(scenes == u)[0] for u in uniq}
    d = []
    for _ in range(n_boot):
        idx = np.concatenate([idx_of[u] for u in rng.choice(uniq, len(uniq), replace=True)])
        d.append(a[idx].mean() - b[idx].mean())
    return float(a.mean() - b.mean()), float(np.quantile(d, .025)), float(np.quantile(d, .975))


# ------------------------------------------------------------------ detection at a fixed false-alarm rate
def threshold_at(neg: np.ndarray, fpr: float) -> float:
    """Threshold that lets at most `fpr` of the negatives through (score > threshold)."""
    neg = np.asarray(neg, float)
    if len(neg) == 0 or not np.isfinite(fpr):
        return np.inf
    return float(np.quantile(neg, 1 - fpr, method="higher")) if fpr > 0 else float(np.max(neg))


def recall_at_fpr(pos: np.ndarray, neg: np.ndarray, fpr: float) -> float:
    """Share of positives above the threshold that lets at most `fpr` of the negatives through."""
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    return float(np.mean(np.asarray(pos, float) > threshold_at(neg, fpr)))


def matched_detection(verdict: np.ndarray, scores: dict, y: np.ndarray, scenes, thresholds: dict | None = None,
                      n_boot: int = 2000, seed: int = 0):
    """Rule verdict (bool) vs score models (name -> array or list of per-seed arrays; rates averaged over seeds).

    thresholds None (val): each model's threshold is set on these negatives at the rule's own false-alarm rate, and is
    re-derived in every bootstrap resample; the thresholds are returned so that test can reuse them.
    thresholds given (test): name -> list of per-seed thresholds fixed on val; the achieved false-alarm rates are
    reported. Differences to the rule use a source-scene bootstrap."""
    verdict, y, scenes = np.asarray(verdict, bool), np.asarray(y, int), np.asarray(scenes)
    arrs = {k: (s if isinstance(s, list) else [s]) for k, s in scores.items()}

    def rates(idx):
        yy, vv = y[idx], verdict[idx]
        fpr_r = float(vv[yy == 0].mean()) if (yy == 0).any() else np.nan
        rec, fpr, thr = {"rule": float(vv[yy == 1].mean()) if (yy == 1).any() else np.nan}, {"rule": fpr_r}, {}
        for k, A in arrs.items():
            ts = thresholds[k] if thresholds else [threshold_at(np.asarray(a)[idx][yy == 0], fpr_r) for a in A]
            thr[k] = ts
            rec[k] = float(np.mean([np.mean(np.asarray(a)[idx][yy == 1] > t) for a, t in zip(A, ts)]))
            fpr[k] = float(np.mean([np.mean(np.asarray(a)[idx][yy == 0] > t) for a, t in zip(A, ts)]))
        return rec, fpr, thr

    full = np.arange(len(y))
    est, fpr, thr = rates(full)
    rng = np.random.default_rng(seed)
    uniq = np.unique(scenes)
    idx_of = {u: np.where(scenes == u)[0] for u in uniq}
    boots = {k: [] for k in est}
    for _ in range(n_boot):
        idx = np.concatenate([idx_of[u] for u in rng.choice(uniq, len(uniq), replace=True)])
        r, _, _ = rates(idx)
        for k in est:
            boots[k].append(r[k] - r["rule"])
    rows = []
    for k, v in est.items():
        row = dict(model=k, fpr=fpr[k], recall=v)
        if k != "rule":
            b = np.asarray(boots[k], float)
            row.update(minus_rule=v - est["rule"], lo=float(np.nanquantile(b, .025)), hi=float(np.nanquantile(b, .975)))
        rows.append(row)
    return rows, thr


# ------------------------------------------------------------------ M0 sliding window (prereg §19 B)
def windows(duration: float, length: float, stride: float) -> list[tuple[float, float]]:
    """[t0, t0 + length) windows covering the video; one window over the whole video if it is shorter."""
    if not np.isfinite(duration) or duration <= 0:
        return []
    if duration <= length:
        return [(0.0, float(duration))]
    n = int(np.floor((duration - length) / stride + 1e-9)) + 1
    return [(round(k * stride, 6), round(k * stride + length, 6)) for k in range(n)]


def sw_predict(t0: np.ndarray, t1: np.ndarray, score: np.ndarray, rule: str) -> float:
    """Predicted time from window scores. 'max': centre of the highest-scoring window. 'jump': where the score rises
    most between consecutive windows; the later window differs from the earlier one by the part its leading edge
    newly covers, so the predicted time is the midpoint of the two windows' ends."""
    o = np.argsort(t0)
    t0, t1, score = np.asarray(t0, float)[o], np.asarray(t1, float)[o], np.asarray(score, float)[o]
    if len(score) == 0 or not np.isfinite(score).any():
        return np.nan
    if rule == "max" or len(score) == 1:
        k = int(np.nanargmax(score))
        return float((t0[k] + t1[k]) / 2)
    if rule == "jump":
        d = np.diff(score)
        if not np.isfinite(d).any():
            return np.nan
        k = int(np.nanargmax(d))
        return float((t1[k] + t1[k + 1]) / 2)
    raise ValueError(rule)
