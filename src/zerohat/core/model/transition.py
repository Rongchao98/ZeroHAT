from __future__ import annotations


import hashlib


import math


import random


import time


from collections import Counter


from pathlib import Path


from typing import Any, Dict, List, Mapping, Sequence, Tuple


from ...utils import ensure_dir, load_pickle, save_json, save_pickle


def _seq(traj: Mapping[str, Any], key: str) -> List[int]:
    return [int(x) for x in traj.get(key, [])]


def _valid_len(base: Mapping[str, Any], intervention: Mapping[str, Any]) -> int:
    sizes = [
        len(_seq(base, "micro_ids") or _seq(base, "poi_ids")),
        len(_seq(base, "macro_ids")),
        len(_seq(base, "cat_ids")),
        len(_seq(intervention, "micro_ids") or _seq(intervention, "poi_ids")),
        len(_seq(intervention, "macro_ids")),
        len(_seq(intervention, "cat_ids")),
    ]
    return min([x for x in sizes if x > 0], default=0)


def _stable_seed_offset(*parts: str) -> int:
    digest = hashlib.sha256("::".join(parts).encode("utf-8")).hexdigest()
    return int(digest[:12], 16) % 1_000_000


def _allowed(
    constraint: str,
    base_macro: int,
    base_cat: int,
    int_macro: int,
    int_cat: int,
) -> bool:
    if constraint == "any":
        return True
    same_cell = int(base_macro) == int(int_macro)
    same_cat = int(base_cat) == int(int_cat)
    if constraint == "same_cat":
        return same_cat
    if constraint == "same_cell":
        return same_cell
    if constraint == "same_cell_cat":
        return same_cell and same_cat
    if constraint == "same_cell_or_cat":
        return same_cell or same_cat
    return False


class TransitionStats:
    def __init__(self, samples: Sequence[Mapping[str, Any]]) -> None:
        self.poi: Counter[int] = Counter()
        self.transition: Counter[tuple[int, int]] = Counter()
        self.outgoing: Counter[int] = Counter()
        for traj in samples:
            micro = _seq(traj, "micro_ids") or _seq(traj, "poi_ids")
            micro = [int(x) for x in micro]
            self.poi.update(micro)
            for prev, target in zip(micro[:-1], micro[1:]):
                prev_i = int(prev)
                target_i = int(target)
                self.transition[(prev_i, target_i)] += 1
                self.outgoing[prev_i] += 1

    def score(
        self,
        prev: int | None,
        poi: int,
        next_hint: int | None,
        *,
        backward_weight: float,
        forward_weight: float,
        pop_weight: float,
    ) -> float:
        prev_i = int(prev) if prev is not None else 0
        poi_i = int(poi)
        back = math.log1p(float(self.transition.get((prev_i, poi_i), 0)))
        pop = math.log1p(float(self.poi.get(poi_i, 0)))
        if next_hint is None:
            forward = 0.0
        else:
            forward = math.log1p(float(self.transition.get((poi_i, int(next_hint)), 0)))
        return float(backward_weight * back + forward_weight * forward + pop_weight * pop)


def blend_trace(
    base: Mapping[str, Any],
    intervention: Mapping[str, Any],
    base_stats: TransitionStats,
    teacher_stats: TransitionStats,
    rng: random.Random,
    constraint: str,
    margin: float,
    prob: float,
    backward_weight: float,
    forward_weight: float,
    pop_weight: float,
) -> Tuple[Dict[str, Any], int, int, int, float]:
    n = _valid_len(base, intervention)
    base_micro = (_seq(base, "micro_ids") or _seq(base, "poi_ids"))[:n]
    base_macro = _seq(base, "macro_ids")[:n]
    base_cat = _seq(base, "cat_ids")[:n]
    int_micro = (_seq(intervention, "micro_ids") or _seq(intervention, "poi_ids"))[:n]
    int_macro = _seq(intervention, "macro_ids")[:n]
    int_cat = _seq(intervention, "cat_ids")[:n]

    out_micro: List[int] = []
    out_macro: List[int] = []
    out_cat: List[int] = []
    eligible = 0
    positive = 0
    replaced = 0
    score_delta_sum = 0.0

    for idx in range(n):
        base_poi = int(base_micro[idx])
        teacher_poi = int(int_micro[idx])
        prev_out = int(out_micro[-1]) if out_micro else None
        next_base = int(base_micro[idx + 1]) if idx + 1 < n else None
        can_consider = teacher_poi != base_poi and _allowed(
            constraint,
            base_macro=int(base_macro[idx]),
            base_cat=int(base_cat[idx]),
            int_macro=int(int_macro[idx]),
            int_cat=int(int_cat[idx]),
        )
        chosen = base_poi
        chosen_macro = int(base_macro[idx])
        chosen_cat = int(base_cat[idx])
        if can_consider:
            eligible += 1
            teacher_score = teacher_stats.score(
                prev_out,
                teacher_poi,
                next_base,
                backward_weight=float(backward_weight),
                forward_weight=float(forward_weight),
                pop_weight=float(pop_weight),
            )
            base_score = base_stats.score(
                prev_out,
                base_poi,
                next_base,
                backward_weight=float(backward_weight),
                forward_weight=float(forward_weight),
                pop_weight=float(pop_weight),
            )
            delta = float(teacher_score - base_score)
            score_delta_sum += delta
            use_teacher = delta >= float(margin)
            if use_teacher:
                positive += 1
            if use_teacher and rng.random() < float(prob):
                chosen = teacher_poi
                chosen_macro = int(int_macro[idx])
                chosen_cat = int(int_cat[idx])
                replaced += 1
        out_micro.append(int(chosen))
        out_macro.append(int(chosen_macro))
        out_cat.append(int(chosen_cat))

    out = dict(base)
    out["micro_ids"] = out_micro
    out["poi_ids"] = list(out_micro)
    out["macro_ids"] = out_macro
    out["cat_ids"] = out_cat
    meta = dict(out.get("metadata", {}))
    meta["postprocess"] = "transition_utility_gate_v1"
    meta["transition_constraint"] = str(constraint)
    meta["transition_margin"] = float(margin)
    meta["transition_prob"] = float(prob)
    meta["transition_backward_weight"] = float(backward_weight)
    meta["transition_forward_weight"] = float(forward_weight)
    meta["transition_pop_weight"] = float(pop_weight)
    out["metadata"] = meta
    return out, eligible, positive, replaced, score_delta_sum


def run_policy(
    *,
    base_dir: Path,
    intervention_dir: Path,
    out_dir: Path,
    cities: Sequence[str],
    name: str,
    constraint: str,
    margin: float,
    prob: float,
    backward_weight: float,
    forward_weight: float,
    pop_weight: float,
    seed: int,
) -> Dict[str, Any]:
    out_dir = ensure_dir(out_dir)
    rows = []
    for city in [c.lower() for c in cities]:
        city_start = time.perf_counter()
        rng = random.Random(int(seed) + _stable_seed_offset(str(name), str(city)))
        base_samples = load_pickle(base_dir / f"{city}.pkl")
        int_samples = load_pickle(intervention_dir / f"{city}.pkl")
        n = min(len(base_samples), len(int_samples))
        base_stats = TransitionStats(base_samples[:n])
        teacher_stats = TransitionStats(int_samples[:n])
        out_samples = []
        eligible = 0
        positive = 0
        replaced = 0
        events = 0
        score_delta_sum = 0.0
        for base, intervention in zip(base_samples[:n], int_samples[:n]):
            item, item_eligible, item_positive, item_replaced, item_delta = blend_trace(
                base,
                intervention,
                base_stats=base_stats,
                teacher_stats=teacher_stats,
                rng=rng,
                constraint=constraint,
                margin=float(margin),
                prob=float(prob),
                backward_weight=float(backward_weight),
                forward_weight=float(forward_weight),
                pop_weight=float(pop_weight),
            )
            out_samples.append(item)
            eligible += int(item_eligible)
            positive += int(item_positive)
            replaced += int(item_replaced)
            score_delta_sum += float(item_delta)
            events += len(item.get("micro_ids", []))
        save_pickle(out_samples, out_dir / f"{city}.pkl")
        elapsed_sec = max(1e-9, time.perf_counter() - city_start)
        row = {
            "city": city,
            "samples": n,
            "events": int(events),
            "elapsed_sec": float(elapsed_sec),
            "events_per_sec": float(events / elapsed_sec),
            "eligible_rate": float(eligible / max(1, events)),
            "positive_rate": float(positive / max(1, events)),
            "replacement_rate": float(replaced / max(1, events)),
            "replacement_of_eligible": float(replaced / max(1, eligible)),
            "positive_of_eligible": float(positive / max(1, eligible)),
            "mean_score_delta_eligible": float(score_delta_sum / max(1, eligible)),
        }
        rows.append(row)
        print(
            f"[transition-utility-gate] {name}/{city} eligible={row['eligible_rate']:.4f} "
            f"positive={row['positive_rate']:.4f} replacement={row['replacement_rate']:.4f}",
            flush=True,
        )
    manifest = {
        "schema": "transition_utility_gate_v1",
        "name": str(name),
        "constraint": str(constraint),
        "margin": float(margin),
        "prob": float(prob),
        "backward_weight": float(backward_weight),
        "forward_weight": float(forward_weight),
        "pop_weight": float(pop_weight),
        "base_dir": str(base_dir),
        "intervention_dir": str(intervention_dir),
        "rows": rows,
    }
    save_json(manifest, out_dir / "manifest.json")
    return manifest
