from __future__ import annotations


from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


import numpy as np


from ..candidate_retriever import _dedupe, _retrieval_cache


from ..retrieval.query import retrieve_pois


def _seq(traj: Mapping[str, Any], key: str) -> List[int]:
    return [int(x) for x in traj.get(key, [])]


def _take(ids: Iterable[int], previous_poi: Optional[int], limit: int) -> List[int]:
    prev = int(previous_poi) if previous_poi is not None else -1
    out: List[int] = []
    seen = set()
    for pid in ids:
        val = int(pid)
        if val == prev or val in seen:
            continue
        seen.add(val)
        out.append(val)
        if len(out) >= int(limit):
            break
    return out


def _nearby_macro_ids(env: Mapping[str, Any], macro: Optional[int], limit: int) -> List[int]:
    if macro is None or int(macro) <= 0:
        return []
    return [
        int(x) for x in _retrieval_cache(env)["macro_neighbors"].get(int(macro), [])[: int(limit)]
    ]


def _nearest_pois(env: Mapping[str, Any], previous_poi: Optional[int], limit: int) -> List[int]:
    if previous_poi is None:
        return []
    cache = _retrieval_cache(env)
    prev = cache["lookup"].get(int(previous_poi))
    if not prev:
        return []
    d2 = (cache["lats"] - float(prev["lat"])) ** 2 + (cache["lons"] - float(prev["lon"])) ** 2
    take_n = min(len(d2), int(limit) + 1)
    if take_n <= 0:
        return []
    if len(d2) <= take_n:
        order = np.argsort(d2)
    else:
        part = np.argpartition(d2, take_n - 1)[:take_n]
        order = part[np.argsort(d2[part])]
    return _take((int(cache["ids"][idx]) for idx in order), previous_poi, int(limit))


def _cell_pois(
    env: Mapping[str, Any],
    macros: Sequence[int],
    intent_category: Optional[int],
    previous_poi: Optional[int],
    limit: int,
) -> List[int]:
    cache = _retrieval_cache(env)
    lists: List[List[int]] = []
    if intent_category is not None and int(intent_category) > 0:
        for macro in macros:
            ids = [
                int(pid)
                for pid in cache["ids_by_macro"].get(int(macro), [])
                if int(cache["lookup"].get(int(pid), {}).get("category_id", 0))
                == int(intent_category)
            ]
            if ids:
                lists.append(_take(ids, previous_poi, int(limit)))
    for macro in macros:
        ids = cache["ids_by_macro"].get(int(macro), [])
        if ids:
            lists.append(_take(ids, previous_poi, int(limit)))
    return _round_robin(lists, int(limit))


def _flow_macros(
    env: Mapping[str, Any],
    previous_macro: Optional[int],
    intent_category: Optional[int],
    limit: int,
) -> List[int]:
    if previous_macro is None or int(previous_macro) <= 0:
        return []
    out: List[int] = []
    if intent_category is not None and int(intent_category) > 0:
        out.extend(
            int(x)
            for x in env.get("cell_flow_by_origin_category", {}).get(
                f"{int(previous_macro)}:{int(intent_category)}",
                [],
            )
        )
    out.extend(int(x) for x in env.get("cell_flow_by_origin", {}).get(str(int(previous_macro)), []))
    return _dedupe(out, int(limit))


def _category_pois(
    env: Mapping[str, Any], intent_category: Optional[int], previous_poi: Optional[int], limit: int
) -> List[int]:
    if intent_category is None or int(intent_category) <= 0:
        return []
    return _take(
        _retrieval_cache(env)["ids_by_category"].get(int(intent_category), []),
        previous_poi,
        int(limit),
    )


def _global_pois(env: Mapping[str, Any], previous_poi: Optional[int], limit: int) -> List[int]:
    return _take(_retrieval_cache(env)["top_supply"], previous_poi, int(limit))


def _stratified_global(
    env: Mapping[str, Any], previous_poi: Optional[int], limit: int
) -> List[int]:
    pool = _take(_retrieval_cache(env)["top_supply"], previous_poi, 10**9)
    if len(pool) <= int(limit):
        return pool
    head_n = max(1, int(limit) // 2)
    tail_n = int(limit) - head_n
    out = list(pool[:head_n])
    if tail_n > 0:
        idxs = np.linspace(head_n, len(pool) - 1, num=tail_n, dtype=np.int64)
        out.extend(int(pool[int(idx)]) for idx in idxs)
    return _dedupe(out, int(limit))


def _round_robin(lists: Sequence[Sequence[int]], limit: int) -> List[int]:
    out: List[int] = []
    seen = set()
    max_len = max((len(x) for x in lists), default=0)
    for idx in range(max_len):
        for lst in lists:
            if idx >= len(lst):
                continue
            pid = int(lst[idx])
            if pid in seen:
                continue
            seen.add(pid)
            out.append(pid)
            if len(out) >= int(limit):
                return out
    return out


def mixture_candidates(
    env: Mapping[str, Any],
    previous_poi: Optional[int],
    previous_macro: Optional[int],
    intent_category: Optional[int],
    visited_pois: Sequence[int],
    k_total: int,
    preset: str,
) -> Tuple[List[int], Dict[str, List[int]]]:
    if preset != "supply_heavy":
        raise ValueError("Only the final supply-heavy candidate pool is included")
    budgets = {
        "repeat": 16,
        "same_macro": 32,
        "neighbor_macro": 32,
        "flow_macro": 24,
        "nearby_last": 32,
        "category": 56,
        "global": 48,
        "explore": 16,
    }

    neighbor_macros = _nearby_macro_ids(env, previous_macro, 8)
    flow_macros = _flow_macros(env, previous_macro, intent_category, 8)
    sources = {
        "repeat": _take(reversed([int(x) for x in visited_pois]), previous_poi, budgets["repeat"]),
        "same_macro": _cell_pois(
            env,
            [int(previous_macro)] if previous_macro is not None else [],
            intent_category,
            previous_poi,
            budgets["same_macro"],
        ),
        "neighbor_macro": _cell_pois(
            env, neighbor_macros, intent_category, previous_poi, budgets["neighbor_macro"]
        ),
        "flow_macro": _cell_pois(
            env, flow_macros, intent_category, previous_poi, budgets["flow_macro"]
        ),
        "nearby_last": _nearest_pois(env, previous_poi, budgets["nearby_last"]),
        "category": _category_pois(env, intent_category, previous_poi, budgets["category"]),
        "global": _global_pois(env, previous_poi, budgets["global"]),
        "explore": _stratified_global(env, previous_poi, budgets["explore"]),
    }
    ordered = [
        sources["repeat"],
        sources["same_macro"],
        sources["nearby_last"],
        sources["neighbor_macro"],
        sources["flow_macro"],
        sources["category"],
        sources["global"],
        sources["explore"],
    ]
    candidates = _round_robin(ordered, int(k_total))
    if len(candidates) < int(k_total):
        candidates = _dedupe(
            candidates + _global_pois(env, previous_poi, int(k_total)), int(k_total)
        )
    return candidates, sources


def hybrid_candidates(
    env: Mapping[str, Any],
    previous_poi: Optional[int],
    previous_macro: Optional[int],
    intent_category: Optional[int],
    visited_pois: Sequence[int],
    k_total: int,
    current_head: int,
    preset: str = "supply_heavy",
) -> Tuple[List[int], Dict[str, List[int]]]:
    head = retrieve_pois(
        env,
        previous_poi=previous_poi,
        previous_macro=previous_macro,
        intent_category=intent_category,
        visited_pois=visited_pois,
        k_total=max(0, int(current_head)),
    )
    tail, sources = mixture_candidates(
        env,
        previous_poi=previous_poi,
        previous_macro=previous_macro,
        intent_category=intent_category,
        visited_pois=visited_pois,
        k_total=int(k_total),
        preset=preset,
    )
    sources = dict(sources)
    sources["current_head"] = list(head)
    return _dedupe(list(head) + list(tail), int(k_total)), sources


def candidates_for_mode(
    env: Mapping[str, Any],
    candidate_mode: str,
    previous_poi: Optional[int],
    previous_macro: Optional[int],
    intent_category: Optional[int],
    visited_pois: Sequence[int],
    k_total: int,
) -> Tuple[List[int], Dict[str, List[int]]]:
    if candidate_mode != "hybrid_64_supply_heavy":
        raise ValueError("Only the final hybrid_64_supply_heavy candidate construction is included")
    return hybrid_candidates(
        env,
        previous_poi,
        previous_macro,
        intent_category,
        visited_pois,
        int(k_total),
        64,
        "supply_heavy",
    )
