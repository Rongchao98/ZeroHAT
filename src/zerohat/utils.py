from __future__ import annotations

import csv
import hashlib
import json
import math
import pickle
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np


PAD_ID = 0
MASK_ID = 1
EOS_ID = 2
SPECIAL_OFFSET = 3


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_pickle(path: Path) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)


def save_pickle(obj: Any, path: Path) -> None:
    ensure_dir(path.parent)
    with open(path, "wb") as f:
        pickle.dump(obj, f, protocol=4)


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj: Any, path: Path) -> None:
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(obj), f, indent=2, sort_keys=True)


def write_csv(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    ensure_dir(path.parent)
    fields = sorted({key for row in rows for key in row.keys()})
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def set_seed(seed: int) -> np.random.RandomState:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    return np.random.RandomState(seed)


def stable_hash(value: Any, modulo: Optional[int] = None) -> int:
    h = hashlib.sha1(str(value).encode("utf-8")).hexdigest()
    out = int(h[:16], 16)
    if modulo:
        return out % modulo
    return out


def stable_float(value: Any) -> float:
    return stable_hash(value, 10_000_000) / 10_000_000.0


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-6)
    arr = arr - np.max(arr)
    probs = np.exp(arr)
    total = probs.sum()
    if not np.isfinite(total) or total <= 0:
        return np.ones_like(probs) / max(1, probs.size)
    return probs / total


def sample_index(probs: Sequence[float], rng: np.random.RandomState) -> int:
    p = np.asarray(probs, dtype=np.float64)
    total = p.sum()
    if not np.isfinite(total) or total <= 0:
        return int(rng.randint(0, len(p)))
    p = p / total
    return int(rng.choice(np.arange(len(p)), p=p))


def sample_from_ids(
    ids: Sequence[int], weights: Sequence[float], rng: np.random.RandomState
) -> int:
    if not ids:
        return 0
    idx = sample_index(weights, rng)
    return int(ids[idx])


def counter_to_probs(counter: Counter, ids: Sequence[int], alpha: float = 1.0) -> np.ndarray:
    vals = np.asarray([counter.get(int(i), 0.0) + alpha for i in ids], dtype=np.float64)
    vals /= vals.sum() if vals.sum() > 0 else 1.0
    return vals


def categorical_jsd(p_counts: Mapping[Any, float], q_counts: Mapping[Any, float]) -> float:
    keys = set(p_counts.keys()) | set(q_counts.keys())
    p_total = float(sum(p_counts.values()))
    q_total = float(sum(q_counts.values()))
    if p_total <= 0 or q_total <= 0:
        return float("nan")
    out = 0.0
    for key in keys:
        p = float(p_counts.get(key, 0.0)) / p_total
        q = float(q_counts.get(key, 0.0)) / q_total
        m = 0.5 * (p + q)
        if p > 0:
            out += 0.5 * p * math.log(p / m, 2)
        if q > 0:
            out += 0.5 * q * math.log(q / m, 2)
    return float(out)


def histogram_jsd(
    p_values: Sequence[float], q_values: Sequence[float], num_bins: int = 50
) -> float:
    if not p_values or not q_values:
        return float("nan")
    p_arr = np.asarray(p_values, dtype=np.float64)
    q_arr = np.asarray(q_values, dtype=np.float64)
    lo = float(min(p_arr.min(), q_arr.min()))
    hi = float(max(p_arr.max(), q_arr.max(), lo + 1e-6))
    bins = np.linspace(lo, hi, int(num_bins) + 1)
    p_hist, _ = np.histogram(p_arr, bins=bins)
    q_hist, _ = np.histogram(q_arr, bins=bins)
    return categorical_jsd(dict(enumerate(p_hist)), dict(enumerate(q_hist)))


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6371.0
    p1 = math.radians(float(lat1))
    p2 = math.radians(float(lat2))
    dp = math.radians(float(lat2) - float(lat1))
    dl = math.radians(float(lon2) - float(lon1))
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return radius * 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def safe_mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if v == v and np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


class Firewall:
    """Records file access and prevents target HAT leakage in train/sample phases."""

    def __init__(self, phase: str, observed: Sequence[str] = (), unobserved: Sequence[str] = ()):
        self.phase = phase
        self.observed = set(c.lower() for c in observed)
        self.unobserved = set(c.lower() for c in unobserved)
        self.loaded_files: List[Dict[str, Any]] = []

    def record(
        self, path: Path, city: str, artifact_type: str, split: Optional[str] = None
    ) -> None:
        city = city.lower()
        split = split or ""
        forbidden = (
            self.phase in {"train", "sample"} and city in self.unobserved and artifact_type == "hat"
        )
        if forbidden:
            raise RuntimeError(
                "Zero-shot firewall violation: attempted to load unobserved HAT "
                f"{city}/{split} during {self.phase}: {path}"
            )
        self.loaded_files.append(
            {
                "phase": self.phase,
                "city": city,
                "artifact_type": artifact_type,
                "split": split,
                "path": str(path),
            }
        )

    def manifest(self) -> Dict[str, Any]:
        return {
            "phase": self.phase,
            "observed": sorted(self.observed),
            "unobserved": sorted(self.unobserved),
            "loaded_files": self.loaded_files,
            "passed": True,
        }


def load_env(env_dir: Path, city: str, firewall: Optional[Firewall] = None) -> Dict[str, Any]:
    path = Path(env_dir) / city.lower() / "env.pkl"
    if firewall:
        firewall.record(path, city, "environment")
    return load_pickle(path)


def env_city_ids(env: Mapping[str, Any]) -> List[int]:
    return [int(r["region_id"]) for r in env["regions"]]


def env_region_matrix(env: Mapping[str, Any]) -> Tuple[List[int], np.ndarray]:
    ids = env_city_ids(env)
    mat = np.asarray([env["region_features_by_id"][str(i)] for i in ids], dtype=np.float64)
    return ids, mat
