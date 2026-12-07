from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch


POI_FEATURE_NAMES = [
    "lat_scaled",
    "lon_scaled",
    "log_poi_popularity",
    "log_region_poi_count",
    "log_region_category_supply",
    "log_city_category_supply",
    "region_category_share",
    "normalized_center_distance",
    "local_accessibility_score",
    "same_category_accessibility_score",
    "macro_accessibility_score",
    "static_affordance_score",
]

CELL_FEATURE_NAMES = [
    "centroid_lat_scaled",
    "centroid_lon_scaled",
    "log_poi_count",
    "category_entropy",
    "log_cell_popularity",
    "log_origin_mass",
    "log_destination_mass",
    "accessibility_score",
]

PAIR_FEATURE_NAMES = [
    "rank_frac",
    "inv_rank",
    "pop_logit",
    "flow_logit",
    "repeat_logit",
    "distance_logit",
    "category_match",
    "category_time_logit",
    "same_cell",
    "visited_before",
]

SUPPORT_LOGIT_NAMES = ["pop", "flow", "repeat", "dist", "cat_time"]

LAW_PROFILE_FEATURE_NAMES = [
    "log_num_pois",
    "log_num_cells",
    "pop_top_5pct_visit_share",
    "pop_gini",
    "mean_log_poi_popularity",
    "flow_origin_coverage",
]


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(out):
        return float(default)
    return out


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def static_affordance(row: Mapping[str, Any]) -> float:
    score = 0.0
    score += 0.70 * math.log1p(_as_float(row.get("region_category_supply")))
    score += 0.35 * math.log1p(_as_float(row.get("region_poi_count")))
    score += 0.25 * math.log1p(_as_float(row.get("city_category_supply")))
    score += 0.60 * _as_float(row.get("region_category_share"))
    score += 0.35 * _as_float(row.get("local_density_score"))
    score += 0.35 * _as_float(row.get("macro_accessibility_score"))
    score += 0.25 * _as_float(row.get("local_accessibility_score"))
    score += 0.15 * _as_float(row.get("same_category_accessibility_score"))
    score += 0.60 * math.log1p(_as_float(row.get("proxy_supply_v2_weight")))
    score -= 0.12 * _as_float(row.get("normalized_center_distance"))
    return float(score)


def _gini(values: Sequence[float]) -> float:
    vals = sorted(float(v) for v in values if float(v) >= 0.0)
    if not vals:
        return 0.0
    total = float(sum(vals))
    if total <= 0.0:
        return 0.0
    n = float(len(vals))
    weighted = sum((idx + 1) * value for idx, value in enumerate(vals))
    return float((2.0 * weighted) / (n * total) - (n + 1.0) / n)


def _law_profile(
    poi_lookup: Mapping[int, Mapping[str, Any]],
    cell_lookup: Mapping[int, Mapping[str, Any]],
    popularity: Mapping[int, float],
    flow_rank: Mapping[int, Mapping[int, int]],
) -> List[float]:
    counts = [float(v) for v in popularity.values() if float(v) > 0.0]
    if counts:
        top_k = max(1, int(math.ceil(0.05 * len(counts))))
        top_share = float(sum(sorted(counts, reverse=True)[:top_k]) / max(1.0, sum(counts)))
        mean_log_pop = float(sum(math.log1p(v) for v in counts) / max(1, len(counts)))
    else:
        top_share = 0.0
        mean_log_pop = 0.0
    num_cells = max(1, len(cell_lookup))
    return [
        math.log1p(float(len(poi_lookup))),
        math.log1p(float(num_cells)),
        top_share,
        _gini(counts),
        mean_log_pop,
        float(len(flow_rank) / num_cells),
    ]


@dataclass
class CityMemory:
    city: str
    env: Mapping[str, Any]
    poi_lookup: Dict[int, Mapping[str, Any]]
    cell_lookup: Dict[int, Mapping[str, Any]]
    poi_popularity: Dict[int, float]
    flow_rank_by_origin: Dict[int, Dict[int, int]]
    category_time: Dict[str, float]
    city_center: Tuple[float, float]
    law_profile: List[float]

    @classmethod
    def from_env(cls, env: Mapping[str, Any]) -> "CityMemory":
        city = str(env.get("city", env.get("metadata", {}).get("city", ""))).lower()
        poi_rows = list(env.get("poi_context", env.get("pois", [])))
        cell_rows = list(env.get("regions", []))
        poi_lookup = {_as_int(row.get("micro_id", row.get("poi_id"))): row for row in poi_rows}
        cell_lookup = {_as_int(row.get("macro_id", row.get("region_id"))): row for row in cell_rows}
        popularity: Dict[int, float] = {}
        for key, value in env.get("poi_popularity", env.get("poi_visit_counts", {})).items():
            if isinstance(value, Mapping):
                popularity[_as_int(key)] = _as_float(value.get("count", value.get("prob", 0.0)))
            else:
                popularity[_as_int(key)] = _as_float(value)
        flow_rank: Dict[int, Dict[int, int]] = {}
        for src, vals in env.get("cell_flow_by_origin", {}).items():
            flow_rank[_as_int(src)] = {_as_int(dst): idx for idx, dst in enumerate(vals)}
        category_time = {
            str(key): _as_float(
                value.get("prob", value.get("count", 0.0)) if isinstance(value, Mapping) else value
            )
            for key, value in env.get("category_time_support", {}).items()
        }
        center = env.get("city_center", {})
        if isinstance(center, Mapping):
            city_center = (_as_float(center.get("lat")), _as_float(center.get("lon")))
        else:
            lats = [_as_float(row.get("lat")) for row in poi_rows]
            lons = [_as_float(row.get("lon")) for row in poi_rows]
            city_center = (
                sum(lats) / max(1, len(lats)),
                sum(lons) / max(1, len(lons)),
            )
        law_profile = _law_profile(
            poi_lookup=poi_lookup,
            cell_lookup=cell_lookup,
            popularity=popularity,
            flow_rank=flow_rank,
        )
        return cls(
            city,
            env,
            poi_lookup,
            cell_lookup,
            popularity,
            flow_rank,
            category_time,
            city_center,
            law_profile,
        )

    def poi_features(self, micro_id: int) -> List[float]:
        row = self.poi_lookup.get(int(micro_id), {})
        lat = _as_float(row.get("lat"))
        lon = _as_float(row.get("lon"))
        return [
            lat / 90.0,
            lon / 180.0,
            math.log1p(self.poi_popularity.get(int(micro_id), 0.0)),
            math.log1p(_as_float(row.get("region_poi_count"))),
            math.log1p(_as_float(row.get("region_category_supply"))),
            math.log1p(_as_float(row.get("city_category_supply"))),
            _as_float(row.get("region_category_share")),
            _as_float(row.get("normalized_center_distance")),
            _as_float(row.get("local_accessibility_score")),
            _as_float(row.get("same_category_accessibility_score")),
            _as_float(row.get("macro_accessibility_score")),
            static_affordance(row),
        ]

    def cell_features(self, macro_id: int) -> List[float]:
        row = self.cell_lookup.get(int(macro_id), {})
        lat = _as_float(row.get("center_lat", row.get("centroid_lat")))
        lon = _as_float(row.get("center_lon", row.get("centroid_lon")))
        origin_mass = len(self.flow_rank_by_origin.get(int(macro_id), {}))
        dest_mass = sum(1 for ranks in self.flow_rank_by_origin.values() if int(macro_id) in ranks)
        return [
            lat / 90.0,
            lon / 180.0,
            math.log1p(_as_float(row.get("num_pois", row.get("poi_count")))),
            _as_float(row.get("category_entropy")),
            math.log1p(_as_float(row.get("cell_popularity"))),
            math.log1p(float(origin_mass)),
            math.log1p(float(dest_mass)),
            _as_float(row.get("accessibility_score", row.get("macro_accessibility_score"))),
        ]

    def category_of(self, micro_id: int) -> int:
        return _as_int(self.poi_lookup.get(int(micro_id), {}).get("category_id", 0))

    def macro_of(self, micro_id: int) -> int:
        return _as_int(self.poi_lookup.get(int(micro_id), {}).get("macro_id", 0))

    def distance_logit(self, previous_poi: Optional[int], micro_id: int) -> float:
        if previous_poi is None or int(previous_poi) not in self.poi_lookup:
            return 0.0
        prev = self.poi_lookup[int(previous_poi)]
        row = self.poi_lookup.get(int(micro_id), {})
        dlat = _as_float(row.get("lat")) - _as_float(prev.get("lat"))
        dlon = _as_float(row.get("lon")) - _as_float(prev.get("lon"))
        return float(-math.sqrt(dlat * dlat + dlon * dlon) * 100.0)

    def flow_logit(self, previous_macro: Optional[int], macro_id: int) -> float:
        if previous_macro is None:
            return 0.0
        rank = self.flow_rank_by_origin.get(int(previous_macro), {}).get(int(macro_id))
        return 0.0 if rank is None else float(1.0 / math.log2(float(rank) + 2.0))

    def category_time_logit(self, cat_id: int, abs_time_id: int, gap_id: int) -> float:
        val = self.category_time.get(f"{int(cat_id)}:{int(abs_time_id)}:{int(gap_id)}", 0.0)
        return float(math.log1p(val))

    def pair_features(
        self,
        candidates: Sequence[int],
        previous_poi: Optional[int],
        previous_macro: Optional[int],
        intent_category: Optional[int],
        abs_time_id: int,
        gap_id: int,
        visited_pois: Sequence[int],
    ) -> List[List[float]]:
        visited_counts = Counter(int(pid) for pid in visited_pois)
        rows: List[List[float]] = []
        k = max(1, len(candidates))
        for rank, pid in enumerate(candidates):
            pid = int(pid)
            macro_id = self.macro_of(pid)
            cat_id = self.category_of(pid)
            pop = math.log1p(self.poi_popularity.get(pid, 0.0))
            flow = self.flow_logit(previous_macro, macro_id)
            repeat = math.log1p(float(visited_counts.get(pid, 0)))
            dist = self.distance_logit(previous_poi, pid)
            rows.append(
                [
                    float(rank / max(1, k - 1)),
                    float(1.0 / (rank + 1.0)),
                    pop,
                    flow,
                    repeat,
                    dist,
                    float(
                        intent_category is not None
                        and int(intent_category) > 0
                        and cat_id == int(intent_category)
                    ),
                    self.category_time_logit(cat_id, abs_time_id, gap_id),
                    float(
                        previous_macro is not None
                        and int(previous_macro) > 0
                        and macro_id == int(previous_macro)
                    ),
                    float(pid in visited_counts),
                ]
            )
        return rows

    def law_profile_features(self) -> List[float]:
        return list(self.law_profile)

    def event_tensors(
        self,
        micro_ids: Sequence[int],
        macro_ids: Sequence[int],
        cat_ids: Sequence[int],
        abs_time_ids: Sequence[int],
        gap_ids: Sequence[int],
        max_len: int,
    ) -> Dict[str, torch.Tensor]:
        items = list(zip(micro_ids, macro_ids, cat_ids, abs_time_ids, gap_ids))[-int(max_len) :]
        pad = int(max_len) - len(items)
        poi = [[0.0] * len(POI_FEATURE_NAMES) for _ in range(pad)]
        cell = [[0.0] * len(CELL_FEATURE_NAMES) for _ in range(pad)]
        cats = [0 for _ in range(pad)]
        times = [0 for _ in range(pad)]
        gaps = [0 for _ in range(pad)]
        mask = [0 for _ in range(pad)]
        for micro, macro, cat, abs_time, gap in items:
            poi.append(self.poi_features(int(micro)))
            cell.append(self.cell_features(int(macro)))
            cats.append(int(cat))
            times.append(int(abs_time))
            gaps.append(int(gap))
            mask.append(1)
        return {
            "poi_features": torch.tensor(poi, dtype=torch.float32),
            "cell_features": torch.tensor(cell, dtype=torch.float32),
            "cat_ids": torch.tensor(cats, dtype=torch.long),
            "abs_time_ids": torch.tensor(times, dtype=torch.long),
            "gap_ids": torch.tensor(gaps, dtype=torch.long),
            "prefix_mask": torch.tensor(mask, dtype=torch.bool),
        }
