from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

from ...utils import load_json


def parse_group_profile_specs(specs: Sequence[str] | Mapping[str, str] | None) -> Dict[str, Path]:
    out: Dict[str, Path] = {}
    if isinstance(specs, Mapping):
        return {str(group).lower(): Path(path) for group, path in specs.items()}
    for text in specs or []:
        parts = str(text).split("=", 1)
        if len(parts) != 2:
            raise ValueError(f"Context profile spec must be group=path, got {text!r}")
        out[str(parts[0]).lower()] = Path(parts[1])
    return out


def _profile_rows(path: Path) -> Mapping[str, Mapping[str, float]]:
    data = load_json(Path(path))
    raw = data.get("normalized_profiles", data.get("profiles", data))
    return {str(city).lower(): dict(profile) for city, profile in dict(raw).items()}


def load_public_context_features(
    specs: Mapping[str, Path],
    cities: Sequence[str],
    *,
    include_raw: bool = False,
) -> Tuple[List[str], Dict[str, List[float]]]:
    groups = {str(group).lower(): _profile_rows(path) for group, path in specs.items()}
    wanted = [str(city).lower() for city in cities]
    feature_names: List[str] = []
    group_keys: Dict[str, List[str]] = {}
    for group in sorted(groups):
        keys = sorted(
            {
                str(key)
                for profile in groups[group].values()
                for key in profile
                if include_raw or not str(key).startswith("__raw_")
            }
        )
        group_keys[group] = keys
        feature_names.extend([f"{group}:{key}" for key in keys])
    features: Dict[str, List[float]] = {}
    missing: List[str] = []
    for city in wanted:
        vector: List[float] = []
        for group in sorted(groups):
            profile = groups[group].get(city)
            if profile is None:
                missing.append(f"{group}:{city}")
                profile = {}
            for key in group_keys[group]:
                try:
                    value = float(profile.get(key, 0.0))
                except (TypeError, ValueError):
                    value = 0.0
                vector.append(float(value) if math.isfinite(value) else 0.0)
        features[city] = vector
    if missing:
        raise ValueError(f"Missing public context profiles: {missing}")
    return feature_names, features


def _cosine(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    keys = [key for key in set(a) | set(b) if not str(key).startswith("__raw_")]
    dot = sum(float(a.get(key, 0.0)) * float(b.get(key, 0.0)) for key in keys)
    an = math.sqrt(sum(float(a.get(key, 0.0)) ** 2 for key in keys))
    bn = math.sqrt(sum(float(b.get(key, 0.0)) ** 2 for key in keys))
    if an <= 0.0 or bn <= 0.0:
        return 0.0
    return float(dot / (an * bn))


def _entropy_confidence(weights: Mapping[str, float]) -> float:
    vals = [float(v) for v in weights.values() if float(v) > 0.0 and math.isfinite(float(v))]
    if len(vals) <= 1:
        return 1.0
    total = sum(vals)
    probs = [v / max(total, 1e-12) for v in vals]
    ent = -sum(p * math.log(p) for p in probs if p > 0.0)
    max_ent = math.log(len(probs))
    if max_ent <= 0.0:
        return 1.0
    return float(max(0.0, min(1.0, 1.0 - ent / max_ent)))


def load_public_context_group_confidence(
    specs: Mapping[str, Path],
    cities: Sequence[str],
    source_cities: Sequence[str],
    *,
    sim_temperature: float = 0.1,
) -> Dict[str, Dict[str, float]]:
    groups = {str(group).lower(): _profile_rows(path) for group, path in specs.items()}
    wanted = [str(city).lower() for city in cities]
    sources = [str(city).lower() for city in source_cities]
    missing: List[str] = []
    out: Dict[str, Dict[str, float]] = {city: {} for city in wanted}
    for group, profiles in groups.items():
        for city in wanted:
            if city not in profiles:
                missing.append(f"{group}:{city}")
                continue
            sims: Dict[str, float] = {}
            for src in sources:
                if src not in profiles:
                    missing.append(f"{group}:{src}")
                    continue
                sims[src] = _cosine(profiles[city], profiles[src])
            if not sims:
                out[city][group] = 0.0
                continue
            temp = max(float(sim_temperature), 1e-6)
            max_sim = max(sims.values())
            raw = {src: math.exp((score - max_sim) / temp) for src, score in sims.items()}
            total = sum(raw.values())
            weights = {src: float(value / max(total, 1e-12)) for src, value in raw.items()}
            out[city][group] = _entropy_confidence(weights)
    if missing:
        raise ValueError(f"Missing public context profiles: {sorted(set(missing))}")
    return out
