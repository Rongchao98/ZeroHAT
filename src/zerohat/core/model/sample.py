from __future__ import annotations


import math


import time


from collections import Counter


from pathlib import Path


from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


import torch


from torch.nn import functional as F


from ...utils import sample_index


from ..source_prior import SourceBehaviorPrior, _timestamps_from_abs_time


from .candidate_pool import candidates_for_mode


from .env_memory import PAIR_FEATURE_NAMES, POI_FEATURE_NAMES, CityMemory, static_affordance


from .policy import ACTION_FEATURE_NAMES, ROLE_NAMES, ZeroHATPolicy


def _mode_recent_tiebreak(values: Sequence[int]) -> Optional[int]:
    if not values:
        return None
    counts = Counter(int(v) for v in values)
    best_count = max(counts.values())
    best = {poi for poi, count in counts.items() if count == best_count}
    for poi in reversed(values):
        if int(poi) in best:
            return int(poi)
    return int(values[-1])


def _structure_prior_scores(
    memory: CityMemory,
    candidates: Sequence[int],
    prefix: Mapping[str, Sequence[int]],
    intent_category: Optional[int],
) -> List[float]:
    by_cellcat: Dict[Tuple[int, int], List[int]] = {}
    by_cat: Dict[int, List[int]] = {}
    anchor: Dict[Tuple[int, int], int] = {}
    for poi, macro, cat in zip(prefix["micro_ids"], prefix["macro_ids"], prefix["cat_ids"]):
        poi_i = int(poi)
        macro_i = int(macro)
        cat_i = int(cat)
        key = (macro_i, cat_i)
        by_cellcat.setdefault(key, []).append(poi_i)
        by_cat.setdefault(cat_i, []).append(poi_i)
        anchor.setdefault(key, poi_i)

    out: List[float] = []
    for pid in candidates:
        pid_i = int(pid)
        macro_i = memory.macro_of(pid_i)
        cat_i = memory.category_of(pid_i)
        key = (macro_i, cat_i)
        cellcat_values = by_cellcat.get(key, [])
        cat_values = by_cat.get(cat_i, [])
        score = 0.0
        if cellcat_values:
            score += 1.50 * float(int(cellcat_values[-1]) == pid_i)
            score += 1.20 * float(_mode_recent_tiebreak(cellcat_values) == pid_i)
            score += 1.00 * float(anchor.get(key) == pid_i)
            score += min(1.0, math.log1p(float(len(cellcat_values))) / 2.0)
        if cat_values:
            score += 0.55 * float(int(cat_values[-1]) == pid_i)
            score += 0.40 * float(_mode_recent_tiebreak(cat_values) == pid_i)
            score += 0.20 * min(1.0, math.log1p(float(len(cat_values))) / 3.0)
        if (
            intent_category is not None
            and int(intent_category) > 0
            and cat_i == int(intent_category)
        ):
            score += 0.25
        out.append(float(score))
    return out


def _last_seen_inv(values: Sequence[int], target: int) -> float:
    target = int(target)
    for offset, value in enumerate(reversed(values), start=1):
        if int(value) == target:
            return 1.0 / float(offset)
    return 0.0


def _row_float(row: Mapping[str, Any], key: str, default: float = 0.0) -> float:
    try:
        value = float(row.get(key, default))
    except (TypeError, ValueError):
        return float(default)
    return float(value) if math.isfinite(value) else float(default)


def _zscore(values: Sequence[float]) -> List[float]:
    vals = [float(v) if math.isfinite(float(v)) else 0.0 for v in values]
    if not vals:
        return []
    mu = sum(vals) / float(len(vals))
    var = sum((v - mu) ** 2 for v in vals) / float(len(vals))
    sd = math.sqrt(var)
    if sd <= 1e-8:
        return [0.0 for _ in vals]
    return [float((v - mu) / sd) for v in vals]


def _category_maps(env: Mapping[str, Any]) -> Tuple[Dict[int, str], Dict[str, int]]:
    name_by_id = {
        int(k): str(v)
        for k, v in env.get("category_map", {}).get("local_category_name_by_id", {}).items()
    }
    id_by_name = {str(v): int(k) for k, v in name_by_id.items()}
    return name_by_id, id_by_name


def _normalize_positive(weights: Sequence[float]) -> List[float]:
    vals = [max(0.0, float(v)) if math.isfinite(float(v)) else 0.0 for v in weights]
    total = float(sum(vals))
    if total <= 0.0:
        return [1.0 / max(1, len(vals)) for _ in vals]
    return [float(v / total) for v in vals]


def _target_category_supply_by_name(env: Mapping[str, Any]) -> Dict[str, float]:
    name_by_id, _ = _category_maps(env)
    supply: Dict[str, float] = {}
    for row in env.get("poi_context", env.get("pois", [])):
        cat = int(row.get("category_id", 0) or 0)
        name = name_by_id.get(cat)
        if not name:
            continue
        supply[name] = supply.get(name, 0.0) + 1.0
    return supply


def _sample_name_from_scores(scores: Mapping[str, float], rng) -> Optional[str]:
    names = sorted(scores)
    if not names:
        return None
    weights = _normalize_positive([float(scores.get(name, 0.0)) for name in names])
    return str(names[sample_index(weights, rng)])


def _sample_activity_category(
    prior: SourceBehaviorPrior,
    env: Mapping[str, Any],
    previous_name: Optional[str],
    rng,
    group_confidence: Optional[Mapping[str, float]],
    target_category_supply: Mapping[str, float],
    *,
    scale: float,
) -> Tuple[str, int, str]:
    if float(scale) <= 0.0 or not group_confidence:
        name, cat = prior.sample_category(env, previous_name, rng)
        return name, cat, "base"
    _, id_by_name = _category_maps(env)
    names = sorted(id_by_name)
    if not names:
        return "", 0, "base"
    road = max(0.0, float(group_confidence.get("road", 0.0)))
    osm = max(0.0, float(group_confidence.get("osm", 0.0)))
    census = max(0.0, float(group_confidence.get("census", 0.0)))
    routine_p = min(0.35, float(scale) * (0.10 + 0.20 * road))
    explore_p = min(0.30, float(scale) * (0.08 + 0.18 * osm))
    supply_p = min(0.30, float(scale) * (0.08 + 0.18 * census))
    draw = float(rng.rand())
    if previous_name and previous_name in id_by_name and draw < routine_p:
        return str(previous_name), int(id_by_name[previous_name]), "routine"
    draw -= routine_p
    if draw < explore_p and len(names) > 1:
        counts = prior.category_counts
        scores = {
            name: float(counts.get(name, 0.0)) + 0.1 for name in names if name != previous_name
        }
        picked = _sample_name_from_scores(scores, rng)
        if picked is not None:
            return picked, int(id_by_name.get(picked, 0)), "explore"
    draw -= explore_p
    if draw < supply_p:
        scores = {
            name: math.sqrt(float(target_category_supply.get(name, 0.0)) + 1.0)
            * (float(prior.category_counts.get(name, 0.0)) + 0.1)
            for name in names
        }
        picked = _sample_name_from_scores(scores, rng)
        if picked is not None:
            return picked, int(id_by_name.get(picked, 0)), "supply"
    name, cat = prior.sample_category(env, previous_name, rng)
    return name, cat, "base"


def _sample_activity_time_gap(
    prior: SourceBehaviorPrior,
    env: Mapping[str, Any],
    category_name: str,
    rng,
    activity_mode: str,
) -> Tuple[int, int]:
    if activity_mode == "routine":
        a_time, a_gap = prior.sample_time_gap(env, category_name, rng)
        b_time, b_gap = prior.sample_time_gap(env, category_name, rng)
        return int(a_time), int(min(a_gap, b_gap))
    if activity_mode == "explore":
        a_time, a_gap = prior.sample_time_gap(env, category_name, rng)
        b_time, b_gap = prior.sample_time_gap(env, category_name, rng)
        return int(a_time), int(max(a_gap, b_gap))
    return prior.sample_time_gap(env, category_name, rng)


def _public_context_candidate_bias(
    memory: CityMemory,
    candidates: Sequence[int],
    intent_category: Optional[int],
    group_confidence: Optional[Mapping[str, float]],
    *,
    scale: float,
    clip: float,
) -> Tuple[List[float], Dict[str, float]]:
    if not candidates or not group_confidence or float(scale) <= 0.0:
        return [0.0 for _ in candidates], {
            "public_context_bias_mean": 0.0,
            "public_context_bias_abs_mean": 0.0,
            "public_context_bias_max_abs": 0.0,
            "public_context_bias_clip_rate": 0.0,
        }

    road_raw: List[float] = []
    osm_raw: List[float] = []
    census_raw: List[float] = []
    for pid in candidates:
        row = memory.poi_lookup.get(int(pid), {})
        road_raw.append(
            0.45 * _row_float(row, "local_accessibility_score")
            + 0.45 * _row_float(row, "macro_accessibility_score")
            + 0.30 * math.log1p(max(0.0, _row_float(row, "region_poi_count")))
            - 0.20 * _row_float(row, "normalized_center_distance")
        )
        osm_raw.append(
            0.45 * math.log1p(max(0.0, _row_float(row, "region_category_supply")))
            + 0.30 * math.log1p(max(0.0, _row_float(row, "city_category_supply")))
            + 0.45 * _row_float(row, "region_category_share")
            + 0.20 * _row_float(row, "same_category_accessibility_score")
        )
        cat = int(row.get("category_id", 0) or 0)
        census_raw.append(
            0.70
            * float(
                intent_category is not None
                and int(intent_category) > 0
                and cat == int(intent_category)
            )
            + 0.15 * static_affordance(row)
            + 0.15 * math.log1p(max(0.0, memory.poi_popularity.get(int(pid), 0.0)))
        )

    components = {
        "road": _zscore(road_raw),
        "osm": _zscore(osm_raw),
        "census": _zscore(census_raw),
    }
    weights = {group: max(0.0, float(group_confidence.get(group, 0.0))) for group in components}
    denom = max(1e-6, sum(weights.values()))
    raw_bias: List[float] = []
    for idx in range(len(candidates)):
        value = sum(weights[group] * components[group][idx] for group in components) / denom
        raw_bias.append(float(scale) * float(value))
    limit = max(0.0, float(clip))
    clipped: List[float] = []
    clipped_n = 0
    for value in raw_bias:
        if limit > 0.0 and abs(value) > limit:
            clipped_n += 1
            value = max(-limit, min(limit, value))
        clipped.append(float(value))
    diagnostics = {
        "public_context_bias_mean": float(sum(clipped) / max(1, len(clipped))),
        "public_context_bias_abs_mean": float(sum(abs(v) for v in clipped) / max(1, len(clipped))),
        "public_context_bias_max_abs": float(max([abs(v) for v in clipped], default=0.0)),
        "public_context_bias_clip_rate": float(clipped_n / max(1, len(clipped))),
        "public_context_conf_census": float(group_confidence.get("census", 0.0)),
        "public_context_conf_road": float(group_confidence.get("road", 0.0)),
        "public_context_conf_osm": float(group_confidence.get("osm", 0.0)),
    }
    return clipped, diagnostics


def _candidate_action_features(
    memory: CityMemory,
    candidates: Sequence[int],
    prefix: Mapping[str, Sequence[int]],
    intent_category: Optional[int],
) -> List[List[float]]:
    by_cellcat: Dict[Tuple[int, int], List[int]] = {}
    by_cat: Dict[int, List[int]] = {}
    anchor: Dict[Tuple[int, int], int] = {}
    visit_counts: Dict[int, int] = {}
    prefix_micro = [int(x) for x in prefix["micro_ids"]]
    for poi, macro, cat in zip(prefix["micro_ids"], prefix["macro_ids"], prefix["cat_ids"]):
        poi_i = int(poi)
        macro_i = int(macro)
        cat_i = int(cat)
        key = (macro_i, cat_i)
        by_cellcat.setdefault(key, []).append(poi_i)
        by_cat.setdefault(cat_i, []).append(poi_i)
        anchor.setdefault(key, poi_i)
        visit_counts[poi_i] = visit_counts.get(poi_i, 0) + 1

    previous_poi = int(prefix_micro[-1]) if prefix_micro else None
    out: List[List[float]] = []
    for pid in candidates:
        pid_i = int(pid)
        macro_i = memory.macro_of(pid_i)
        cat_i = memory.category_of(pid_i)
        key = (macro_i, cat_i)
        cellcat_values = by_cellcat.get(key, [])
        cat_values = by_cat.get(cat_i, [])
        freq_cellcat = _mode_recent_tiebreak(cellcat_values)
        freq_cat = _mode_recent_tiebreak(cat_values)
        values = [
            float(bool(cellcat_values) and int(cellcat_values[-1]) == pid_i),
            float(freq_cellcat is not None and int(freq_cellcat) == pid_i),
            float(anchor.get(key) == pid_i),
            float(bool(cat_values) and int(cat_values[-1]) == pid_i),
            float(freq_cat is not None and int(freq_cat) == pid_i),
            min(1.0, math.log1p(float(len(cellcat_values))) / 3.0),
            min(1.0, math.log1p(float(len(cat_values))) / 5.0),
            min(1.0, math.log1p(float(visit_counts.get(pid_i, 0))) / 3.0),
            _last_seen_inv(prefix_micro, pid_i),
            float(previous_poi is not None and int(previous_poi) == pid_i),
            float(
                intent_category is not None
                and int(intent_category) > 0
                and cat_i == int(intent_category)
            ),
            float(pid_i in visit_counts),
        ]
        if len(values) != len(ACTION_FEATURE_NAMES):
            raise RuntimeError("candidate action feature length mismatch")
        out.append(values)
    return out


def _role_candidate_map(
    memory: CityMemory, prefix: Mapping[str, Sequence[int]], macro: int, cat: int
) -> Dict[str, int]:
    by_cellcat: Dict[Tuple[int, int], List[int]] = {}
    by_cat: Dict[int, List[int]] = {}
    anchor: Dict[Tuple[int, int], int] = {}
    for poi, cell, cate in zip(prefix["micro_ids"], prefix["macro_ids"], prefix["cat_ids"]):
        poi_i = int(poi)
        key = (int(cell), int(cate))
        by_cellcat.setdefault(key, []).append(poi_i)
        by_cat.setdefault(int(cate), []).append(poi_i)
        anchor.setdefault(key, poi_i)

    out: Dict[str, int] = {}
    key = (int(macro), int(cat))
    cellcat_values = by_cellcat.get(key, [])
    cat_values = by_cat.get(int(cat), [])
    if cellcat_values:
        out["recent_cellcat"] = int(cellcat_values[-1])
        freq = _mode_recent_tiebreak(cellcat_values)
        if freq is not None:
            out["freq_cellcat"] = int(freq)
    if key in anchor:
        out["anchor_cellcat"] = int(anchor[key])
    if cat_values:
        out["recent_cat"] = int(cat_values[-1])
        freq = _mode_recent_tiebreak(cat_values)
        if freq is not None:
            out["freq_cat"] = int(freq)
    return out


def _select_role_action(
    role_logits: torch.Tensor,
    role_candidates: Mapping[str, int],
    threshold: float,
    keep_margin: float,
) -> Tuple[str, float, float]:
    role_probs = F.softmax(role_logits, dim=-1).detach().float().cpu().tolist()
    keep_prob = float(role_probs[0])
    best_role = "keep"
    best_prob = 0.0
    for role in ROLE_NAMES[1:]:
        if role not in role_candidates:
            continue
        idx = ROLE_NAMES.index(role)
        prob = float(role_probs[idx])
        if prob > best_prob:
            best_role = role
            best_prob = prob
    margin = float(best_prob - keep_prob)
    if best_role == "keep" or best_prob < float(threshold) or margin < float(keep_margin):
        return "keep", keep_prob, 0.0
    return best_role, best_prob, margin


def _load_checkpoint(path: Path, device: torch.device) -> Tuple[ZeroHATPolicy, Dict[str, Any]]:
    ckpt = torch.load(Path(path), map_location=device, weights_only=True)
    cfg = dict(ckpt["model_config"])
    metadata = dict(ckpt.get("metadata", {}))
    backend = cfg.get("backbone_backend", metadata.get("backbone_backend"))
    if backend not in {"gru_fallback", "mamba_ssm"}:
        raise ValueError("Checkpoint must record an explicit encoder backend")
    model = ZeroHATPolicy(
        d_model=int(cfg["d_model"]),
        n_layers=int(cfg.get("n_layers", 4)),
        dropout=float(cfg.get("dropout", 0.1)),
        num_options=int(cfg.get("num_options", 8)),
        max_cat_id=int(cfg.get("max_cat_id", 4096)),
        max_time_id=int(cfg.get("max_time_id", 256)),
        max_gap_id=int(cfg.get("max_gap_id", 128)),
        law_energy_mode=str(cfg.get("law_energy_mode", "support_fusion")),
        law_energy_scale=float(cfg.get("law_energy_scale", 1.0)),
        law_distance_d0=float(cfg.get("law_distance_d0", 1.0e-3)),
        num_roles=int(cfg.get("num_roles", 6)),
        transition_prior_mode=str(cfg.get("transition_prior_mode", "none")),
        transition_prior_scale=float(cfg.get("transition_prior_scale", 0.0)),
        transition_prior_normalize=bool(cfg.get("transition_prior_normalize", True)),
        transition_alpha_mode=str(cfg.get("transition_alpha_mode", "fixed")),
        transition_alpha_init=float(cfg.get("transition_alpha_init", -2.0)),
        structure_prior_mode=str(cfg.get("structure_prior_mode", "none")),
        structure_prior_scale=float(cfg.get("structure_prior_scale", 0.0)),
        structure_alpha_mode=str(cfg.get("structure_alpha_mode", "fixed")),
        structure_alpha_init=float(cfg.get("structure_alpha_init", -2.0)),
        action_prior_mode=str(cfg.get("action_prior_mode", "none")),
        action_prior_scale=float(cfg.get("action_prior_scale", 0.0)),
        action_alpha_mode=str(cfg.get("action_alpha_mode", "fixed")),
        action_alpha_init=float(cfg.get("action_alpha_init", -2.0)),
        city_context_dim=int(cfg.get("city_context_dim", 0)),
        encoder_backend=backend,
        city_context_mode=str(cfg.get("city_context_mode", "none")),
    )
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model, ckpt


def _retrieve_candidates(
    env: Mapping[str, Any],
    candidate_mode: str,
    previous_poi: Optional[int],
    previous_macro: Optional[int],
    intent_cat: int,
    visited: Sequence[int],
    k_total: int,
) -> List[int]:
    candidates, _ = candidates_for_mode(
        env,
        candidate_mode=str(candidate_mode),
        previous_poi=previous_poi,
        previous_macro=previous_macro,
        intent_category=intent_cat,
        visited_pois=visited,
        k_total=int(k_total),
    )
    return candidates


def _device_batch(
    batch: Mapping[str, torch.Tensor], device: torch.device
) -> Dict[str, torch.Tensor]:
    return {key: value.unsqueeze(0).to(device) for key, value in batch.items()}


def _build_step_batch(
    memory: CityMemory,
    prefix: Mapping[str, Sequence[int]],
    candidates: Sequence[int],
    previous_poi: Optional[int],
    previous_macro: Optional[int],
    intent_cat: int,
    abs_time: int,
    gap: int,
    visited: Sequence[int],
    max_len: int,
    k_total: int,
    city_context_features: Optional[Sequence[float]] = None,
) -> Dict[str, torch.Tensor]:
    batch = memory.event_tensors(
        prefix["micro_ids"],
        prefix["macro_ids"],
        prefix["cat_ids"],
        prefix["abs_time_ids"],
        prefix["gap_ids"],
        max_len=max_len,
    )
    candidates = [int(pid) for pid in candidates[: int(k_total)]]
    pad = int(k_total) - len(candidates)
    cand_poi = [memory.poi_features(pid) for pid in candidates] + [
        [0.0] * len(POI_FEATURE_NAMES) for _ in range(pad)
    ]
    pair = memory.pair_features(
        candidates,
        previous_poi=previous_poi,
        previous_macro=previous_macro,
        intent_category=intent_cat,
        abs_time_id=abs_time,
        gap_id=gap,
        visited_pois=visited,
    ) + [[0.0] * len(PAIR_FEATURE_NAMES) for _ in range(pad)]
    structure_prior = _structure_prior_scores(memory, candidates, prefix, intent_cat) + [
        0.0 for _ in range(pad)
    ]
    candidate_action_features = _candidate_action_features(
        memory, candidates, prefix, intent_cat
    ) + [[0.0] * len(ACTION_FEATURE_NAMES) for _ in range(pad)]
    batch.update(
        {
            "candidate_poi_features": torch.tensor(cand_poi, dtype=torch.float32),
            "pair_features": torch.tensor(pair, dtype=torch.float32),
            "structure_prior_features": torch.tensor(structure_prior, dtype=torch.float32),
            "candidate_action_features": torch.tensor(
                candidate_action_features, dtype=torch.float32
            ),
            "city_law_features": torch.tensor(memory.law_profile_features(), dtype=torch.float32),
            "candidate_mask": torch.tensor(
                [True] * len(candidates) + [False] * pad, dtype=torch.bool
            ),
        }
    )
    if city_context_features is not None:
        batch["city_context_features"] = torch.tensor(
            [float(v) for v in city_context_features], dtype=torch.float32
        )
    return batch


def _sample_poi(
    model: ZeroHATPolicy,
    memory: CityMemory,
    prefix: Mapping[str, Sequence[int]],
    candidates: Sequence[int],
    previous_poi: Optional[int],
    previous_macro: Optional[int],
    intent_cat: int,
    abs_time: int,
    gap: int,
    visited: Sequence[int],
    max_len: int,
    k_total: int,
    city_context_features: Optional[Sequence[float]],
    public_context_group_confidence: Optional[Mapping[str, float]],
    public_context_bias_scale: float,
    public_context_bias_clip: float,
    temperature: float,
    device: torch.device,
    rng,
    action_decode_mode: str,
    action_decode_threshold: float,
    action_decode_keep_margin: float,
    action_decode_enabled: bool,
) -> Tuple[int, Dict[str, float]]:
    if not candidates:
        return 0, {}
    batch = _device_batch(
        _build_step_batch(
            memory,
            prefix,
            candidates,
            previous_poi,
            previous_macro,
            intent_cat,
            abs_time,
            gap,
            visited,
            max_len,
            k_total,
            city_context_features=city_context_features,
        ),
        device,
    )
    with torch.no_grad():
        out = model(batch)
        logits = out["poi_logits"][0, : len(candidates)] / max(float(temperature), 1e-6)
        context_bias, context_bias_diag = _public_context_candidate_bias(
            memory,
            candidates,
            intent_cat,
            public_context_group_confidence,
            scale=float(public_context_bias_scale),
            clip=float(public_context_bias_clip),
        )
        if context_bias:
            logits = logits + torch.tensor(context_bias, dtype=logits.dtype, device=logits.device)
        probs = F.softmax(logits, dim=0).detach().cpu().numpy()
        weights = out["support_weights"][0].detach().cpu().numpy()
        transition_prior = out.get("transition_prior_logits")
        transition_mean = 0.0
        if transition_prior is not None:
            transition_mean = float(
                transition_prior[0, : len(candidates)].detach().float().mean().cpu()
            )
        transition_alpha = out.get("transition_alpha")
        alpha_value = 0.0
        if transition_alpha is not None:
            alpha_value = float(transition_alpha[0].detach().float().cpu())
        structure_alpha = out.get("structure_alpha")
        structure_alpha_value = 0.0
        if structure_alpha is not None:
            structure_alpha_value = float(structure_alpha[0].detach().float().cpu())
        action_alpha = out.get("action_alpha")
        action_alpha_value = 0.0
        if action_alpha is not None:
            action_alpha_value = float(action_alpha[0].detach().float().cpu())
        action_prior = out.get("action_prior_logits")
        action_prior_mean = 0.0
        if action_prior is not None:
            action_prior_mean = float(
                action_prior[0, : len(candidates)].detach().float().mean().cpu()
            )
    idx = sample_index(probs, rng)
    base_poi = int(candidates[int(idx)])
    final_poi = int(base_poi)
    action_name = "keep"
    action_prob = 0.0
    action_margin = 0.0
    replacement = 0.0
    if str(action_decode_mode) == "role_threshold" and bool(action_decode_enabled):
        row = memory.poi_lookup.get(base_poi, {})
        base_macro = int(row.get("macro_id", previous_macro or 0))
        base_cat = int(row.get("category_id", intent_cat))
        role_candidates = _role_candidate_map(memory, prefix, base_macro, base_cat)
        action_name, action_prob, action_margin = _select_role_action(
            out["role_logits"][0],
            role_candidates,
            threshold=float(action_decode_threshold),
            keep_margin=float(action_decode_keep_margin),
        )
        candidate = role_candidates.get(action_name)
        if (
            candidate is not None
            and int(candidate) != base_poi
            and int(candidate) in memory.poi_lookup
        ):
            final_poi = int(candidate)
            replacement = 1.0
    diagnostics = {
        "w_pop": float(weights[0]),
        "w_flow": float(weights[1]),
        "w_repeat": float(weights[2]),
        "w_dist": float(weights[3]),
        "w_cat_time": float(weights[4]),
        "transition_prior_mean": float(transition_mean),
        "transition_alpha": float(alpha_value),
        "structure_alpha": float(structure_alpha_value),
        "action_alpha": float(action_alpha_value),
        "action_prior_mean": float(action_prior_mean),
        "action_decode_replacement": float(replacement),
        "action_decode_prob": float(action_prob),
        "action_decode_margin": float(action_margin),
        "action_decode_role": float(ROLE_NAMES.index(action_name)),
    }
    diagnostics.update(context_bias_diag)
    return int(final_poi), diagnostics


def sample_city(
    city: str,
    env: Mapping[str, Any],
    prior: SourceBehaviorPrior,
    model: ZeroHATPolicy,
    num_samples: int,
    max_len: int,
    k_total: int,
    temperature: float,
    device: torch.device,
    rng,
    candidate_mode: str,
    city_context_features: Optional[Sequence[float]] = None,
    public_context_group_confidence: Optional[Mapping[str, float]] = None,
    public_context_bias_scale: float = 0.0,
    public_context_bias_clip: float = 0.0,
    public_context_activity_scale: float = 0.0,
    action_decode_mode: str = "none",
    action_decode_threshold: float = 0.5,
    action_decode_keep_margin: float = 0.0,
    action_decode_max_per_trace: int = 0,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    city = city.lower()
    metadata = env.get("metadata", {})
    if bool(metadata.get("paper_facing", False)) and (
        bool(metadata.get("uses_poi_transition_support", False))
        or bool(metadata.get("uses_cell_to_poi_transition_support", False))
    ):
        raise RuntimeError(f"{city} paper-facing support contains forbidden transition support")
    memory = CityMemory.from_env(env)
    samples: List[Dict[str, Any]] = []
    event_total = 0
    candidate_empty = 0
    fallback_total = 0
    candidate_total = 0
    macro_consistent = 0
    cat_consistent = 0
    weight_sums: Dict[str, float] = {}
    weight_n = 0
    t0 = time.perf_counter()
    poi_rows = list(env.get("poi_context", env.get("pois", [])))
    fallback_pois = [int(row["micro_id"]) for row in poi_rows[: int(k_total)]]
    target_category_supply = _target_category_supply_by_name(env)
    activity_mode_counts: Dict[str, int] = {}
    for trace_idx in range(int(num_samples)):
        length = prior.sample_length(rng, max_len=max_len)
        macro_ids: List[int] = []
        micro_ids: List[int] = []
        cat_ids: List[int] = []
        abs_time_ids: List[int] = []
        gap_ids: List[int] = []
        visited: List[int] = []
        previous_poi: Optional[int] = None
        previous_macro: Optional[int] = None
        previous_intent_name: Optional[str] = None
        trace_replacements = 0
        for _ in range(length):
            intent_name, intent_cat, activity_mode = _sample_activity_category(
                prior,
                env,
                previous_intent_name,
                rng,
                public_context_group_confidence,
                target_category_supply,
                scale=float(public_context_activity_scale),
            )
            activity_mode_counts[activity_mode] = activity_mode_counts.get(activity_mode, 0) + 1
            abs_time, gap = _sample_activity_time_gap(prior, env, intent_name, rng, activity_mode)
            candidates = _retrieve_candidates(
                env,
                candidate_mode,
                previous_poi=previous_poi,
                previous_macro=previous_macro,
                intent_cat=intent_cat,
                visited=visited,
                k_total=int(k_total),
            )
            if not candidates:
                candidate_empty += 1
                fallback_total += 1
                candidates = fallback_pois
            candidate_total += len(candidates)
            prefix = {
                "macro_ids": macro_ids,
                "micro_ids": micro_ids,
                "cat_ids": cat_ids,
                "abs_time_ids": abs_time_ids,
                "gap_ids": gap_ids,
            }
            poi, diag = _sample_poi(
                model,
                memory,
                prefix,
                candidates,
                previous_poi,
                previous_macro,
                intent_cat,
                abs_time,
                gap,
                visited,
                max_len,
                k_total,
                city_context_features,
                public_context_group_confidence,
                public_context_bias_scale,
                public_context_bias_clip,
                temperature,
                device,
                rng,
                action_decode_mode,
                action_decode_threshold,
                action_decode_keep_margin,
                action_decode_max_per_trace <= 0
                or trace_replacements < int(action_decode_max_per_trace),
            )
            row = memory.poi_lookup.get(int(poi))
            if not row:
                fallback_total += 1
                continue
            macro = int(row.get("macro_id", 0))
            cat = int(row.get("category_id", intent_cat))
            macro_ids.append(macro)
            micro_ids.append(int(poi))
            cat_ids.append(cat)
            abs_time_ids.append(int(abs_time))
            gap_ids.append(int(gap))
            macro_consistent += int(macro == int(row.get("macro_id", 0)))
            cat_consistent += int(cat == int(row.get("category_id", cat)))
            for key, value in diag.items():
                weight_sums[key] = weight_sums.get(key, 0.0) + float(value)
            weight_n += int(bool(diag))
            trace_replacements += int(float(diag.get("action_decode_replacement", 0.0)) > 0.0)
            if previous_poi is not None:
                visited.append(int(previous_poi))
            previous_poi = int(poi)
            previous_macro = int(macro)
            previous_intent_name = intent_name
        timestamps = _timestamps_from_abs_time(abs_time_ids, trace_idx)
        event_total += len(micro_ids)
        samples.append(
            {
                "caid": f"zerohat_{city}_{trace_idx:08d}",
                "macro_ids": macro_ids,
                "micro_ids": micro_ids,
                "poi_ids": list(micro_ids),
                "cat_ids": cat_ids,
                "abs_time_ids": abs_time_ids,
                "gap_ids": gap_ids,
                "timestamps": timestamps,
                "date": "2025-01-15",
                "metadata": {
                    "model": "zerohat",
                    "decoder": "dot_pointer_no_cross_attention",
                    "support_mode": metadata.get("support_mode", "popularity_cell_flow"),
                    "uses_poi_transition_support": False,
                    "uses_cell_to_poi_transition_support": False,
                },
            }
        )
    elapsed = time.perf_counter() - t0
    summary = {
        "city": city,
        "model": "zerohat",
        "candidate_mode": str(candidate_mode),
        "samples": int(len(samples)),
        "events": int(event_total),
        "elapsed_sec": float(elapsed),
        "sampling_tps": float(len(samples) / max(elapsed, 1e-9)),
        "events_per_sec": float(event_total / max(elapsed, 1e-9)),
        "candidate_empty_rate": float(candidate_empty / max(1, event_total)),
        "fallback_rate": float(fallback_total / max(1, event_total)),
        "average_candidate_count": float(candidate_total / max(1, event_total)),
        "macro_poi_consistency": float(macro_consistent / max(1, event_total)),
        "category_poi_consistency": float(cat_consistent / max(1, event_total)),
        "support_weight_mean": {
            key: float(value / max(1, weight_n)) for key, value in weight_sums.items()
        },
        "transition_prior_mode": str(model.transition_prior_mode),
        "transition_prior_scale": float(model.transition_prior_scale),
        "transition_alpha_mode": str(model.transition_alpha_mode),
        "structure_prior_mode": str(model.structure_prior_mode),
        "structure_prior_scale": float(model.structure_prior_scale),
        "structure_alpha_mode": str(model.structure_alpha_mode),
        "action_prior_mode": str(model.action_prior_mode),
        "action_prior_scale": float(model.action_prior_scale),
        "action_alpha_mode": str(model.action_alpha_mode),
        "action_decode_mode": str(action_decode_mode),
        "action_decode_threshold": float(action_decode_threshold),
        "action_decode_keep_margin": float(action_decode_keep_margin),
        "action_decode_max_per_trace": int(action_decode_max_per_trace),
        "action_decode_replacement_rate": float(
            weight_sums.get("action_decode_replacement", 0.0) / max(1, event_total)
        ),
        "public_context_bias_scale": float(public_context_bias_scale),
        "public_context_bias_clip": float(public_context_bias_clip),
        "public_context_bias_abs_mean": float(
            weight_sums.get("public_context_bias_abs_mean", 0.0) / max(1, weight_n)
        ),
        "public_context_bias_max_abs_mean": float(
            weight_sums.get("public_context_bias_max_abs", 0.0) / max(1, weight_n)
        ),
        "public_context_bias_clip_rate": float(
            weight_sums.get("public_context_bias_clip_rate", 0.0) / max(1, weight_n)
        ),
        "public_context_activity_scale": float(public_context_activity_scale),
        "public_context_activity_mode_rate": {
            key: float(value / max(1, event_total))
            for key, value in sorted(activity_mode_counts.items())
        },
        "uses_poi_transition_support": False,
        "uses_cell_to_poi_transition_support": False,
        "paper_facing": bool(metadata.get("paper_facing", False)),
    }
    return samples, summary
