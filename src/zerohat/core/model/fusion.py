from __future__ import annotations


import math


from typing import Any, Dict, List, Mapping, Sequence, Tuple


def _seq(traj: Mapping[str, Any], key: str) -> List[int]:
    return [int(x) for x in traj.get(key, [])]


def _valid_len(trajs: Sequence[Mapping[str, Any]]) -> int:
    sizes: List[int] = []
    for traj in trajs:
        sizes.extend(
            [
                len(_seq(traj, "micro_ids") or _seq(traj, "poi_ids")),
                len(_seq(traj, "macro_ids")),
                len(_seq(traj, "cat_ids")),
            ]
        )
    return min([x for x in sizes if x > 0], default=0)


def _soft_weights(weights: Mapping[str, float], temperature: float) -> Dict[str, float]:
    if not weights:
        return {}
    temp = max(float(temperature), 1e-6)
    max_w = max(float(v) for v in weights.values())
    raw = {name: math.exp((float(value) - max_w) / temp) for name, value in weights.items()}
    total = sum(raw.values())
    return {name: float(value / max(total, 1e-12)) for name, value in raw.items()}


def ensemble_trace(
    base: Mapping[str, Any],
    variants: Mapping[str, Mapping[str, Any]],
    weights: Mapping[str, float],
    *,
    base_weight: float,
    margin: float,
) -> Tuple[Dict[str, Any], int, int, int]:
    names = list(weights)
    n = _valid_len([base] + [variants[name] for name in names])
    base_micro = (_seq(base, "micro_ids") or _seq(base, "poi_ids"))[:n]
    base_macro = _seq(base, "macro_ids")[:n]
    base_cat = _seq(base, "cat_ids")[:n]
    variant_micro = {
        name: (_seq(variants[name], "micro_ids") or _seq(variants[name], "poi_ids"))[:n]
        for name in names
    }
    variant_macro = {name: _seq(variants[name], "macro_ids")[:n] for name in names}
    variant_cat = {name: _seq(variants[name], "cat_ids")[:n] for name in names}

    out_micro: List[int] = []
    out_macro: List[int] = []
    out_cat: List[int] = []
    eligible = 0
    replaced = 0
    decisive = 0
    for idx in range(n):
        base_poi = int(base_micro[idx])
        votes: Dict[int, float] = {base_poi: float(base_weight)}
        meta: Dict[int, Tuple[int, int]] = {base_poi: (int(base_macro[idx]), int(base_cat[idx]))}
        any_changed = False
        for name in names:
            poi = int(variant_micro[name][idx])
            votes[poi] = votes.get(poi, 0.0) + float(weights[name])
            meta.setdefault(poi, (int(variant_macro[name][idx]), int(variant_cat[name][idx])))
            any_changed = any_changed or poi != base_poi
        if any_changed:
            eligible += 1
        best_poi, best_vote = max(votes.items(), key=lambda item: (item[1], item[0] == base_poi))
        base_vote = float(votes.get(base_poi, 0.0))
        use_best = int(best_poi) != base_poi and float(best_vote - base_vote) >= float(margin)
        if use_best:
            decisive += 1
            chosen = int(best_poi)
            replaced += 1
        else:
            chosen = base_poi
        out_m, out_c = meta.get(chosen, (int(base_macro[idx]), int(base_cat[idx])))
        out_micro.append(int(chosen))
        out_macro.append(int(out_m))
        out_cat.append(int(out_c))

    out = dict(base)
    out["micro_ids"] = out_micro
    out["poi_ids"] = list(out_micro)
    out["macro_ids"] = out_macro
    out["cat_ids"] = out_cat
    meta = dict(out.get("metadata", {}))
    meta["postprocess"] = "source_calibrated_variant_ensemble_v1"
    meta["ensemble_base_weight"] = float(base_weight)
    meta["ensemble_margin"] = float(margin)
    out["metadata"] = meta
    return out, eligible, decisive, replaced
