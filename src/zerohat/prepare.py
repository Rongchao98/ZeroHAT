"""Convert portable, user-supplied JSON into the runtime's indexed format."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from .utils import haversine_km, save_json, save_pickle

SEQUENCE_FIELDS = ("macro_ids", "micro_ids", "cat_ids", "abs_time_ids", "gap_ids")
GROUPS = ("census", "road", "osm")


def region_name(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", value):
        raise ValueError(f"Use a lowercase region name containing letters, digits or _: {value!r}")
    return value


def _number(value, label, lower, upper):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric")
    if not math.isfinite(value) or not lower <= value <= upper:
        raise ValueError(f"{label} is outside [{lower}, {upper}]")
    return float(value)


def validate_context(context):
    if (
        not isinstance(context, dict)
        or not isinstance(context.get("pois"), list)
        or not context["pois"]
    ):
        raise ValueError("context.json needs a nonempty pois list")
    seen = set()
    cells = set()
    for poi in context["pois"]:
        for key in ("id", "cell_id", "category"):
            if not isinstance(poi.get(key), str) or not poi[key]:
                raise ValueError(f"POI {key} must be a nonempty string")
        if poi["id"] in seen:
            raise ValueError(f"Duplicate POI: {poi['id']}")
        seen.add(poi["id"])
        cells.add(poi["cell_id"])
        _number(poi.get("latitude"), "latitude", -90, 90)
        _number(poi.get("longitude"), "longitude", -180, 180)
        _number(poi.get("popularity", 0), "popularity", 0, 1e15)
    flows = context.get("cell_flows", [])
    if not isinstance(flows, list):
        raise ValueError("cell_flows must be a list")
    for edge in flows:
        if edge.get("origin") not in cells or edge.get("destination") not in cells:
            raise ValueError("Every flow endpoint must match a POI cell_id")
        _number(edge.get("weight"), "flow weight", 0, 1e15)
    profiles = context.get("profiles", {})
    if not isinstance(profiles, dict) or set(profiles) - set(GROUPS):
        raise ValueError(f"profiles may contain only {GROUPS}")
    for group, features in profiles.items():
        if not isinstance(features, dict):
            raise ValueError(f"profiles.{group} must be a feature dictionary")
        for key, value in features.items():
            _number(value, f"profiles.{group}.{key}", -1e15, 1e15)
    provenance = context.get("provenance")
    if not isinstance(provenance, dict) or not isinstance(provenance.get("catalog"), str):
        raise ValueError("context.json must document provenance.catalog")
    if flows and not provenance.get("cell_flows"):
        raise ValueError("Document provenance.cell_flows when providing OD")
    if any(p.get("popularity", 0) > 0 for p in context["pois"]) and not provenance.get(
        "popularity"
    ):
        raise ValueError("Document provenance.popularity when providing popularity")


def build_environment(region, context, category_ids):
    validate_context(context)
    pois = context["pois"]
    poi_ids = {p["id"]: i + 3 for i, p in enumerate(pois)}
    cell_ids = {c: i + 3 for i, c in enumerate(sorted({p["cell_id"] for p in pois}))}
    by_cell = defaultdict(list)
    category_counts = Counter(p["category"] for p in pois)
    for poi in pois:
        by_cell[poi["cell_id"]].append(poi)
    center = {
        "lat": sum(p["latitude"] for p in pois) / len(pois),
        "lon": sum(p["longitude"] for p in pois) / len(pois),
    }
    rows = []
    regions = []
    for cell, members in by_cell.items():
        cats = Counter(p["category"] for p in members)
        lat = sum(p["latitude"] for p in members) / len(members)
        lon = sum(p["longitude"] for p in members) / len(members)
        regions.append(
            {
                "macro_id": cell_ids[cell],
                "region_id": cell_ids[cell],
                "center_lat": lat,
                "center_lon": lon,
                "num_pois": len(members),
                "category_entropy": -sum(
                    (n / len(members)) * math.log(n / len(members)) for n in cats.values()
                ),
            }
        )
        for p in members:
            rows.append(
                {
                    "micro_id": poi_ids[p["id"]],
                    "macro_id": cell_ids[cell],
                    "category_id": category_ids[p["category"]],
                    "lat": p["latitude"],
                    "lon": p["longitude"],
                    "region_poi_count": len(members),
                    "region_category_supply": cats[p["category"]],
                    "city_category_supply": category_counts[p["category"]],
                    "region_category_share": cats[p["category"]] / len(members),
                }
            )
    weights = defaultdict(Counter)
    for edge in context.get("cell_flows", []):
        if edge["weight"] > 0:
            weights[cell_ids[edge["origin"]]][cell_ids[edge["destination"]]] += edge["weight"]
    # The original retriever consumes destination ranks, not OD magnitudes.
    flows = {
        str(src): [dst for dst, _ in sorted(counts.items(), key=lambda x: (-x[1], x[0]))]
        for src, counts in weights.items()
    }
    neighbors = []
    for a in regions:
        nearest = sorted(
            (
                (
                    haversine_km(
                        a["center_lat"], a["center_lon"], b["center_lat"], b["center_lon"]
                    ),
                    b,
                )
                for b in regions
                if a is not b
            ),
            key=lambda pair: (pair[0], pair[1]["macro_id"]),
        )[:8]
        neighbors.extend(
            {"src_macro_id": a["macro_id"], "dst_macro_id": b["macro_id"], "distance_km": d}
            for d, b in nearest
        )
    popularity = {str(poi_ids[p["id"]]): p.get("popularity", 0) for p in pois}
    env = {
        "city": region,
        "poi_context": rows,
        "regions": regions,
        "city_center": center,
        "category_map": {"local_category_name_by_id": {str(i): c for c, i in category_ids.items()}},
        "poi_popularity": popularity,
        "poi_visit_counts": popularity,
        "cell_flow_by_origin": flows,
        "cell_flow_by_origin_category": {},
        "region_edges": neighbors,
        "time_vocab": {"abs_time_ids": list(range(3, 99))},
        "gap_vocab": {"gap_ids": list(range(3, 99))},
        "metadata": {
            "paper_facing": True,
            "city": region,
            "uses_poi_transition_support": False,
            "uses_cell_to_poi_transition_support": False,
            "context_provenance": context["provenance"],
        },
    }
    mapping = {
        "poi_ids": poi_ids,
        "cell_ids": cell_ids,
        "category_ids": category_ids,
        "time_bin_minutes": 15,
        "special_offset": 3,
    }
    return env, mapping


def encode_trace(trace, context, mapping):
    events = trace.get("events")
    if not isinstance(events, list) or len(events) < 2:
        raise ValueError("Each source HAT requires at least two events")
    lookup = {p["id"]: p for p in context["pois"]}
    result = {key: [] for key in SEQUENCE_FIELDS}
    previous = None
    for event in events:
        pid = event.get("poi_id")
        if pid not in lookup:
            raise ValueError(f"Unknown POI in trace: {pid!r}")
        minute = event.get("minute")
        if isinstance(minute, bool) or not isinstance(minute, int) or not 0 <= minute < 1440:
            raise ValueError("minute must be an integer in [0, 1439]")
        if previous is not None and minute < previous:
            raise ValueError("Daily HAT events must have nondecreasing minutes; split at midnight")
        poi = lookup[pid]
        result["micro_ids"].append(mapping["poi_ids"][pid])
        result["macro_ids"].append(mapping["cell_ids"][poi["cell_id"]])
        result["cat_ids"].append(mapping["category_ids"][poi["category"]])
        result["abs_time_ids"].append(3 + minute // 15)
        result["gap_ids"].append(3 + (minute - previous) // 15 if previous is not None else 3)
        previous = minute
    return result


def prepare_dataset(input_dir, output_dir, sources, targets):
    sources = [region_name(x) for x in sources]
    targets = [region_name(x) for x in targets]
    if not sources or not targets or len(set(sources + targets)) != len(sources + targets):
        raise ValueError("Provide distinct, nonempty source and target region lists")
    input_dir, output_dir = Path(input_dir).resolve(), Path(output_dir).resolve()
    if (
        output_dir == input_dir
        or output_dir in input_dir.parents
        or input_dir in output_dir.parents
    ):
        raise ValueError("Input and output directories must not overlap")
    if output_dir.exists():
        raise ValueError(f"Output already exists; choose a new directory: {output_dir}")
    contexts = {}
    for region in sources + targets:
        contexts[region] = json.loads((input_dir / region / "context.json").read_text())
        validate_context(contexts[region])
    categories = {
        name: i + 3
        for i, name in enumerate(
            sorted({p["category"] for c in contexts.values() for p in c["pois"]})
        )
    }
    staged = {}
    for region, context in contexts.items():
        env, mapping = build_environment(region, context, categories)
        splits = {}
        if region in sources:
            for split in ("train", "val"):
                path = input_dir / region / f"{split}.jsonl"
                traces = [
                    encode_trace(json.loads(line), context, mapping)
                    for line in path.read_text().splitlines()
                    if line.strip()
                ]
                if not traces:
                    raise ValueError(f"Empty source split: {path}")
                splits[split] = traces
        staged[region] = env, mapping, splits
    for region, (env, mapping, splits) in staged.items():
        save_pickle(
            env, output_dir / "supports/popularity_cell_flow" / region / "city_environment.pkl"
        )
        save_json(mapping, output_dir / "mappings" / f"{region}.json")
        for split, traces in splits.items():
            save_pickle(traces, output_dir / "processed" / region / f"{split}.pkl")
        if splits:
            save_pickle(
                {
                    "cat_vocab_size": max(categories.values()) + 1,
                    "abs_time_vocab_size": 99,
                    "gap_vocab_size": 99,
                },
                output_dir / "processed" / region / "vocab.pkl",
            )
    for group in GROUPS:
        keys = set().union(*(c.get("profiles", {}).get(group, {}) for c in contexts.values()))
        profiles = {
            r: {k: c.get("profiles", {}).get(group, {}).get(k, 0.0) for k in sorted(keys)}
            for r, c in contexts.items()
        }
        save_json(
            {"profiles": profiles}, output_dir / "profiles" / group / "public_city_profiles.json"
        )
    manifest = {
        "sources": sources,
        "targets": targets,
        "format_version": 1,
        "time_bin_minutes": 15,
        "target_hats_loaded": False,
        "provenance": {r: c["provenance"] for r, c in contexts.items()},
    }
    save_json(manifest, output_dir / "dataset.json")
    return manifest
