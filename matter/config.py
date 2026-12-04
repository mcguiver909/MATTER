"""Configuration loading: YAML file + dotted command-line overrides (key.sub=value)."""
from __future__ import annotations
import copy
from pathlib import Path
import yaml

DEFAULT = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"


def _set(d: dict, dotted: str, value):
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = yaml.safe_load(value) if isinstance(value, str) else value


def load_config(path: str | None = None, overrides: list[str] | None = None) -> dict:
    cfg = yaml.safe_load(open(DEFAULT, encoding="utf-8"))
    if path and Path(path).resolve() != DEFAULT:
        user = yaml.safe_load(open(path, encoding="utf-8")) or {}
        cfg = _merge(cfg, user)
    for ov in overrides or []:
        k, v = ov.split("=", 1)
        _set(cfg, k, v)
    return cfg


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def work_dir(cfg: dict, *parts: str) -> Path:
    p = Path(cfg["paths"]["work"]).joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True) if p.suffix else p.mkdir(parents=True, exist_ok=True)
    return p
