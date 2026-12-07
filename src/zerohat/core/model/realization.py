from __future__ import annotations


import math


import time


from pathlib import Path


from typing import Any, Dict, List, Mapping, Sequence, Tuple


from ...utils import ensure_dir, load_json, load_pickle, save_json, save_pickle


from .fusion import _soft_weights, ensemble_trace


def _profile_rows(path: Path) -> Dict[str, Dict[str, float]]:
    data = load_json(Path(path))
    raw = data.get("normalized_profiles", data.get("profiles", data))
    return {
        str(city).lower(): {str(key): float(value) for key, value in dict(profile).items()}
        for city, profile in dict(raw).items()
    }


def _load_group_profiles(specs: Sequence[str]) -> Dict[str, Dict[str, Dict[str, float]]]:
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for spec in specs:
        parts = str(spec).split("=", 1)
        if len(parts) != 2:
            raise ValueError(f"Profile spec must be group=path, got {spec!r}")
        out[str(parts[0]).lower()] = _profile_rows(Path(parts[1]))
    if not out:
        raise ValueError("At least one --profile_jsons group=path spec is required")
    return out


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
    return float(max(0.0, min(1.0, 1.0 - ent / max(max_ent, 1e-12))))


def _group_confidence(
    *,
    city: str,
    source_cities: Sequence[str],
    groups: Mapping[str, Mapping[str, Mapping[str, float]]],
    sim_temperature: float,
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
    city = str(city).lower()
    sources = [str(source).lower() for source in source_cities]
    conf: Dict[str, float] = {}
    sims_out: Dict[str, Dict[str, float]] = {}
    for group, profiles in groups.items():
        if city not in profiles:
            conf[group] = 0.0
            sims_out[group] = {}
            continue
        sims: Dict[str, float] = {}
        for source in sources:
            if source not in profiles:
                continue
            sims[source] = _cosine(profiles[city], profiles[source])
        if not sims:
            conf[group] = 0.0
            sims_out[group] = {}
            continue
        temp = max(float(sim_temperature), 1e-6)
        mx = max(sims.values())
        raw = {source: math.exp((value - mx) / temp) for source, value in sims.items()}
        total = sum(raw.values())
        weights = {source: float(value / max(total, 1e-12)) for source, value in raw.items()}
        conf[group] = _entropy_confidence(weights)
        sims_out[group] = sims
    return conf, sims_out


def _head_scores(mode: str, conf: Mapping[str, float]) -> Dict[str, float]:
    if mode != "expanded_semantic":
        raise ValueError("Only the final ZeroHAT realization mode is included")
    road = max(0.0, float(conf.get("road", 0.0)))
    osm = max(0.0, float(conf.get("osm", 0.0)))
    census = max(0.0, float(conf.get("census", 0.0)))
    return {
        "t50_any_m0": 0.12,
        "t50_cellorcat_m0": 0.12 + 0.25 * road,
        "t50_cat_m0": 0.25 + 0.55 * osm + 0.35 * census,
        "t50_cc_m0": 0.12 + 0.20 * road + 0.20 * osm,
        "t65_any_m0": 0.10,
        "t65_cellorcat_m0": 0.10 + 0.20 * road,
        "t65_cat_m0": 0.22 + 0.45 * osm + 0.30 * census,
        "t65_cc_m0": 0.10 + 0.16 * road + 0.18 * osm,
    }


def run_policy(
    *,
    base_dir: Path,
    variant_dirs: Mapping[str, Path],
    groups: Mapping[str, Mapping[str, Mapping[str, float]]],
    source_cities: Sequence[str],
    cities: Sequence[str],
    out_dir: Path,
    policy: Mapping[str, Any],
    sim_temperature: float,
) -> Dict[str, Any]:
    out_dir = ensure_dir(out_dir)
    rows: List[Dict[str, Any]] = []
    context_rows: List[Dict[str, Any]] = []
    for city in [str(c).lower() for c in cities]:
        t0 = time.perf_counter()
        conf, sims = _group_confidence(
            city=city,
            source_cities=source_cities,
            groups=groups,
            sim_temperature=float(sim_temperature),
        )
        scores = _head_scores(str(policy["mode"]), conf)
        selected = [name for name in scores if name in variant_dirs]
        if not selected:
            raise ValueError(
                f"No selected structural heads exist in variant specs: {sorted(scores)}"
            )
        weights = _soft_weights(
            {name: scores[name] for name in selected}, float(policy["temperature"])
        )
        base_samples = load_pickle(base_dir / f"{city}.pkl")
        variant_samples = {
            name: load_pickle(variant_dirs[name] / f"{city}.pkl") for name in selected
        }
        n = min([len(base_samples)] + [len(samples) for samples in variant_samples.values()])
        out_samples = []
        eligible = 0
        decisive = 0
        replaced = 0
        events = 0
        for idx in range(n):
            item, item_eligible, item_decisive, item_replaced = ensemble_trace(
                base_samples[idx],
                {name: samples[idx] for name, samples in variant_samples.items()},
                weights,
                base_weight=float(policy["base_weight"]),
                margin=float(policy["margin"]),
            )
            meta = dict(item.get("metadata", {}))
            meta["postprocess"] = "public_context_structural_heads_v1"
            meta["public_context_structural_policy"] = str(policy["name"])
            meta["public_context_head_weights"] = {
                name: float(weights.get(name, 0.0)) for name in selected
            }
            item["metadata"] = meta
            out_samples.append(item)
            eligible += int(item_eligible)
            decisive += int(item_decisive)
            replaced += int(item_replaced)
            events += len(item.get("micro_ids", []))
        save_pickle(out_samples, out_dir / f"{city}.pkl")
        elapsed = max(1e-9, time.perf_counter() - t0)
        rows.append(
            {
                "city": city,
                "samples": int(n),
                "events": int(events),
                "elapsed_sec": float(elapsed),
                "events_per_sec": float(events / elapsed),
                "eligible_rate": float(eligible / max(1, events)),
                "decisive_rate": float(decisive / max(1, events)),
                "replacement_rate": float(replaced / max(1, events)),
                "replacement_of_eligible": float(replaced / max(1, eligible)),
            }
        )
        context_rows.append(
            {
                "city": city,
                "confidence": conf,
                "source_similarities": sims,
                "head_scores": scores,
                "head_weights": {name: float(weights.get(name, 0.0)) for name in selected},
            }
        )
        print(
            f"[public-context-structural-heads] {policy['name']}/{city} "
            f"conf={conf} weights={context_rows[-1]['head_weights']} replacement={rows[-1]['replacement_rate']:.4f}",
            flush=True,
        )
    manifest = {
        "schema": "public_context_structural_heads_v1",
        "policy": dict(policy),
        "source_cities": [str(c).lower() for c in source_cities],
        "base_dir": str(base_dir),
        "variant_dirs": {name: str(path) for name, path in sorted(variant_dirs.items())},
        "rows": rows,
        "city_context": context_rows,
    }
    save_json(manifest, out_dir / "manifest.json")
    return manifest
