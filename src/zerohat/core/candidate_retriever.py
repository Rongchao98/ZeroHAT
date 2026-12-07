from __future__ import annotations


from typing import Any, Dict, List, Mapping, Sequence


import numpy as np


def _dedupe(ids: Sequence[int], limit: int) -> List[int]:
    out: List[int] = []
    seen = set()
    for pid in ids:
        val = int(pid)
        if val in seen:
            continue
        seen.add(val)
        out.append(val)
        if len(out) >= int(limit):
            break
    return out


def _retrieval_cache(env: Mapping[str, Any]) -> Dict[str, Any]:
    if isinstance(env, dict) and "_retrieval_cache" in env:
        return env["_retrieval_cache"]
    rows = list(env.get("poi_context", env.get("pois", [])))
    ids = np.asarray([int(row["micro_id"]) for row in rows], dtype=np.int64)
    lats = np.asarray([float(row["lat"]) for row in rows], dtype=np.float64)
    lons = np.asarray([float(row["lon"]) for row in rows], dtype=np.float64)
    lookup = {int(row["micro_id"]): row for row in rows}
    visit_counts = {int(k): int(v) for k, v in env.get("poi_visit_counts", {}).items()}
    static_scores = {int(row["micro_id"]): _static_affordance_score(row) for row in rows}
    top_supply_rows = sorted(
        rows,
        key=lambda r: (static_scores.get(int(r["micro_id"]), 0.0), -int(r["micro_id"])),
        reverse=True,
    )
    ids_by_category: Dict[int, List[int]] = {}
    ids_by_macro: Dict[int, List[int]] = {}
    for row in rows:
        pid = int(row["micro_id"])
        ids_by_category.setdefault(int(row.get("category_id", 0)), []).append(pid)
        ids_by_macro.setdefault(int(row.get("macro_id", 0)), []).append(pid)
    for pool in ids_by_category.values():
        pool.sort(
            key=lambda pid: (
                -int(visit_counts.get(int(pid), 0)),
                -float(static_scores.get(int(pid), 0.0)),
                int(pid),
            )
        )
    for pool in ids_by_macro.values():
        pool.sort(
            key=lambda pid: (
                -int(visit_counts.get(int(pid), 0)),
                -float(static_scores.get(int(pid), 0.0)),
                int(pid),
            )
        )
    macro_neighbors: Dict[int, List[int]] = {}
    for edge in env.get("region_edges", []):
        src = int(edge["src_macro_id"])
        dst = int(edge["dst_macro_id"])
        dist = float(edge.get("distance_km", 0.0))
        macro_neighbors.setdefault(src, []).append((dist, dst))
    macro_neighbors = {
        src: [dst for _, dst in sorted(vals, key=lambda x: x[0])]
        for src, vals in macro_neighbors.items()
    }
    cache = {
        "rows": rows,
        "ids": ids,
        "lats": lats,
        "lons": lons,
        "lookup": lookup,
        "top_supply": [int(row["micro_id"]) for row in top_supply_rows],
        "visit_counts": visit_counts,
        "static_scores": static_scores,
        "ids_by_category": ids_by_category,
        "ids_by_macro": ids_by_macro,
        "macro_neighbors": macro_neighbors,
    }
    if isinstance(env, dict):
        env["_retrieval_cache"] = cache
    return cache


def _static_affordance_score(row: Mapping[str, Any]) -> float:
    score = 0.0
    score += 0.70 * np.log1p(float(row.get("region_category_supply", 0.0)))
    score += 0.35 * np.log1p(float(row.get("region_poi_count", 0.0)))
    score += 0.25 * np.log1p(float(row.get("city_category_supply", 0.0)))
    score += 0.60 * float(row.get("region_category_share", 0.0))
    score += 0.35 * float(row.get("local_density_score", 0.0))
    score += 0.20 * float(row.get("same_category_neighbor_share", 0.0))
    score -= 0.08 * float(row.get("mean_knn_distance_deg", 0.0))
    score += 0.35 * float(row.get("macro_accessibility_score", 0.0))
    score += 0.25 * float(row.get("local_accessibility_score", 0.0))
    score += 0.15 * float(row.get("same_category_accessibility_score", 0.0))
    score += 0.10 * float(row.get("macro_category_entropy_score", 0.0))
    score += 0.60 * np.log1p(float(row.get("proxy_supply_v2_weight", 0.0)))
    score += 0.25 * np.log1p(float(row.get("proxy_region_supply", 0.0)))
    score += 0.10 * float(row.get("proxy_region_category_entropy", 0.0))
    score += 0.15 * np.log1p(float(row.get("proxy_region_attractiveness", 0.0)))
    score -= 0.12 * float(row.get("normalized_center_distance", 0.0))
    return float(score)
