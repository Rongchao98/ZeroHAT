from __future__ import annotations


from collections import Counter, defaultdict


from pathlib import Path


from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


import numpy as np


from ..utils import (
    Firewall,
    SPECIAL_OFFSET,
    load_pickle,
    sample_index,
)


def _seq(traj: Mapping[str, Any], key: str) -> List[int]:
    return [int(x) for x in traj.get(key, [])]


def _valid_len(traj: Mapping[str, Any]) -> int:
    return min(
        len(traj.get("macro_ids", [])),
        len(traj.get("micro_ids", [])),
        len(traj.get("cat_ids", [])),
        len(traj.get("abs_time_ids", [])),
        len(traj.get("gap_ids", [])),
    )


def _category_maps(env: Mapping[str, Any]) -> Tuple[Dict[int, str], Dict[str, int]]:
    name_by_id = {
        int(k): str(v)
        for k, v in env.get("category_map", {}).get("local_category_name_by_id", {}).items()
    }
    id_by_name = {str(v): int(k) for k, v in name_by_id.items()}
    return name_by_id, id_by_name


def _sample_weighted(
    ids: Sequence[Any], weights: Sequence[float], rng: np.random.RandomState
) -> Any:
    if not ids:
        return None
    return ids[sample_index(weights, rng)]


def _counter_weights(
    counter: Counter, ids: Sequence[Any], fallback: Optional[Counter] = None, alpha: float = 0.1
) -> np.ndarray:
    fallback = fallback or Counter()
    vals = np.asarray(
        [
            float(counter.get(x, 0.0)) + 0.25 * float(fallback.get(x, 0.0)) + float(alpha)
            for x in ids
        ]
    )
    total = float(vals.sum())
    return vals / total if total > 0 else np.ones(len(ids), dtype=np.float64) / max(1, len(ids))


class SourceBehaviorPrior:
    """Source-only activity, timing and trace-length priors for generation."""

    def __init__(self) -> None:
        self.length_counts: Counter = Counter()
        self.start_category_counts: Counter = Counter()
        self.category_counts: Counter = Counter()
        self.category_transition_counts: Dict[str, Counter] = defaultdict(Counter)
        self.time_by_category: Dict[str, Counter] = defaultdict(Counter)
        self.gap_by_category: Dict[str, Counter] = defaultdict(Counter)
        self.global_time_counts: Counter = Counter()
        self.global_gap_counts: Counter = Counter()
        self.loaded_files: List[str] = []

    def fit(
        self,
        data_root: Path,
        observed: Sequence[str],
        envs: Mapping[str, Mapping[str, Any]],
        firewall: Firewall,
    ) -> None:
        for city in observed:
            city = city.lower()
            path = Path(data_root) / city / "train.pkl"
            firewall.record(path, city, "hat", split="train")
            trajs = load_pickle(path)
            name_by_id, _ = _category_maps(envs[city])
            self.loaded_files.append(str(path))
            for traj in trajs:
                n = _valid_len(traj)
                if n <= 0:
                    continue
                cats = _seq(traj, "cat_ids")[:n]
                times = _seq(traj, "abs_time_ids")[:n]
                gaps = _seq(traj, "gap_ids")[:n]
                self.length_counts[min(int(n), 64)] += 1
                previous_name: Optional[str] = None
                for idx in range(n):
                    cat_name = name_by_id.get(int(cats[idx]))
                    if not cat_name:
                        continue
                    self.category_counts[cat_name] += 1
                    if idx == 0:
                        self.start_category_counts[cat_name] += 1
                    if previous_name:
                        self.category_transition_counts[previous_name][cat_name] += 1
                    if int(times[idx]) >= SPECIAL_OFFSET:
                        self.time_by_category[cat_name][int(times[idx])] += 1
                        self.global_time_counts[int(times[idx])] += 1
                    if int(gaps[idx]) >= SPECIAL_OFFSET:
                        self.gap_by_category[cat_name][int(gaps[idx])] += 1
                        self.global_gap_counts[int(gaps[idx])] += 1
                    previous_name = cat_name

    def sample_length(self, rng: np.random.RandomState, max_len: int) -> int:
        ids = [int(x) for x in sorted(self.length_counts) if int(x) > 0]
        if not ids:
            return min(16, int(max_len))
        weights = _counter_weights(self.length_counts, ids, alpha=0.25)
        return min(int(_sample_weighted(ids, weights, rng)), int(max_len))

    def sample_category(
        self,
        env: Mapping[str, Any],
        previous_name: Optional[str],
        rng: np.random.RandomState,
    ) -> Tuple[str, int]:
        _, id_by_name = _category_maps(env)
        names = sorted(id_by_name)
        if not names:
            return "", 0
        if previous_name and previous_name in self.category_transition_counts:
            counts = self.category_transition_counts[previous_name]
            fallback = self.category_counts
        else:
            counts = self.start_category_counts or self.category_counts
            fallback = self.category_counts
        weights = _counter_weights(counts, names, fallback=fallback, alpha=0.05)
        name = str(_sample_weighted(names, weights, rng))
        return name, int(id_by_name.get(name, 0))

    def sample_time_gap(
        self, env: Mapping[str, Any], category_name: str, rng: np.random.RandomState
    ) -> Tuple[int, int]:
        time_ids = [int(x) for x in env.get("time_vocab", {}).get("abs_time_ids", [])]
        gap_ids = [int(x) for x in env.get("gap_vocab", {}).get("gap_ids", [])]
        if not time_ids:
            time_ids = list(range(SPECIAL_OFFSET, 99))
        if not gap_ids:
            gap_ids = list(range(SPECIAL_OFFSET, 12))
        time_weights = _counter_weights(
            self.time_by_category.get(category_name, Counter()),
            time_ids,
            fallback=self.global_time_counts,
            alpha=0.1,
        )
        gap_weights = _counter_weights(
            self.gap_by_category.get(category_name, Counter()),
            gap_ids,
            fallback=self.global_gap_counts,
            alpha=0.1,
        )
        return int(_sample_weighted(time_ids, time_weights, rng)), int(
            _sample_weighted(gap_ids, gap_weights, rng)
        )


def _timestamps_from_abs_time(
    abs_time_ids: Sequence[int], trace_idx: int, base_epoch: int = 1736899200
) -> List[int]:
    base = int(base_epoch) + (int(trace_idx) % 14) * 86400
    out: List[int] = []
    last = base
    for tid in abs_time_ids:
        minute = max(0, int(tid) - SPECIAL_OFFSET) * 15
        ts = base + minute * 60
        if out and ts <= last:
            ts = last + 60
        out.append(int(ts))
        last = ts
    return out
