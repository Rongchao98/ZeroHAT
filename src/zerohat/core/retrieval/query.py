from __future__ import annotations


from pathlib import Path


from typing import Any, Dict, List, Mapping, Optional, Sequence


import numpy as np


from ...utils import load_pickle


from ..candidate_retriever import _dedupe, _retrieval_cache


def _take(ids: Sequence[int], previous_poi: Optional[int], limit: int) -> List[int]:
    prev = int(previous_poi) if previous_poi is not None else -1
    out: List[int] = []
    for pid in ids:
        val = int(pid)
        if val == prev:
            continue
        out.append(val)
        if len(out) >= int(limit):
            break
    return out


def _nearby_cells(env: Mapping[str, Any], previous_macro: Optional[int], limit: int) -> List[int]:
    if previous_macro is None or int(previous_macro) <= 0:
        return []
    cache = _retrieval_cache(env)
    return [
        int(x) for x in cache.get("macro_neighbors", {}).get(int(previous_macro), [])[: int(limit)]
    ]


def _top_cells(env: Mapping[str, Any], limit: int) -> List[int]:
    rows = list(env.get("regions", []))
    scored = []
    for row in rows:
        macro_id = int(row.get("macro_id", row.get("region_id", 0)))
        score = float(row.get("num_pois", row.get("poi_count", 0.0))) + float(
            row.get("category_entropy", 0.0)
        )
        scored.append((score, macro_id))
    scored.sort(reverse=True)
    return [int(mid) for _, mid in scored[: int(limit)] if int(mid) > 0]


def retrieve_cells(
    env: Mapping[str, Any],
    previous_macro: Optional[int],
    intent_category: Optional[int],
    limit: int = 12,
) -> List[int]:
    cells: List[int] = []
    if previous_macro is not None and int(previous_macro) > 0:
        cells.append(int(previous_macro))
        if intent_category is not None and int(intent_category) > 0:
            cells.extend(
                int(x)
                for x in env.get("cell_flow_by_origin_category", {}).get(
                    f"{int(previous_macro)}:{int(intent_category)}",
                    [],
                )
            )
        cells.extend(
            int(x) for x in env.get("cell_flow_by_origin", {}).get(str(int(previous_macro)), [])
        )
    cells.extend(_nearby_cells(env, previous_macro, max(0, int(limit) - len(cells))))
    cells.extend(_top_cells(env, max(0, int(limit) - len(cells))))
    return _dedupe(cells, int(limit))


def retrieve_pois(
    env: Mapping[str, Any],
    previous_poi: Optional[int] = None,
    previous_macro: Optional[int] = None,
    intent_category: Optional[int] = None,
    visited_pois: Sequence[int] = (),
    k_total: int = 128,
    k_cells: int = 12,
    k_repeat: int = 16,
    k_per_cell: int = 24,
    k_category: int = 48,
    k_nearby: int = 32,
    k_global: int = 32,
) -> List[int]:
    metadata = env.get("metadata", {})
    if bool(metadata.get("paper_facing", False)) and bool(
        metadata.get("uses_poi_transition_support", False)
    ):
        raise RuntimeError(
            "paper-facing ZeroHAT mode attempted to use POI-level transition support"
        )
    cache = _retrieval_cache(env)
    candidates: List[int] = []
    if visited_pois:
        candidates.extend(list(reversed([int(x) for x in visited_pois]))[: int(k_repeat)])
    cells = retrieve_cells(
        env, previous_macro=previous_macro, intent_category=intent_category, limit=int(k_cells)
    )
    for cell_id in cells:
        pool = cache["ids_by_macro"].get(int(cell_id), [])
        candidates.extend(_take(pool, previous_poi, int(k_per_cell)))
    if intent_category is not None and int(intent_category) > 0:
        pool = cache["ids_by_category"].get(int(intent_category), [])
        candidates.extend(_take(pool, previous_poi, int(k_category)))
    if previous_poi is not None and int(previous_poi) in cache["lookup"]:
        prev = cache["lookup"][int(previous_poi)]
        d2 = (cache["lats"] - float(prev["lat"])) ** 2 + (cache["lons"] - float(prev["lon"])) ** 2
        idxs = np.argsort(d2)[: int(k_nearby) + 1]
        candidates.extend(
            int(cache["ids"][idx]) for idx in idxs if int(cache["ids"][idx]) != int(previous_poi)
        )
    candidates.extend(_take(cache["top_supply"], previous_poi, int(k_global)))
    if not candidates:
        candidates.extend(
            int(row["micro_id"])
            for row in env.get("poi_context", env.get("pois", []))[: int(k_total)]
        )
    return _dedupe(candidates, int(k_total))


def load_support_environment(support_root: Path, support_mode: str, city: str) -> Dict[str, Any]:
    return load_pickle(Path(support_root) / support_mode / city.lower() / "city_environment.pkl")
