# Adapting Your Data

All files are UTF-8 JSON/JSONL. The toy input contains 10 fictional training HATs and two fictional validation HATs per source region, and no target HATs. It is a format demonstration, not a subset of the sensitive dataset.

## Source HATs

One line in `train.jsonl` or `val.jsonl` represents one individual's daily trace:

```json
{"events": [{"poi_id": "home_1", "minute": 480}, {"poi_id": "office_2", "minute": 540}, {"poi_id": "home_1", "minute": 1080}]}
```

- `poi_id` is a string matching a POI in the same region's `context.json`.
- `minute` is an integer from 0 to 1439, in nondecreasing order. Split multi-day traces at midnight. At least two activities are needed.
- User identifiers and dates are unnecessary and are not copied into the prepared records.
- Split source data before conversion, preferably by user to avoid overlap across training and validation. Never put target individual HATs into source splits.

## Region Context

```json
{
  "provenance": {
    "catalog": "Describe the authorized POI catalog and version",
    "cell_flows": "Describe the independent aggregate OD source and period",
    "popularity": "Describe the authorized aggregate popularity source"
  },
  "pois": [
    {"id": "home_1", "cell_id": "west", "category": "home", "latitude": 10.0, "longitude": 20.0, "popularity": 8},
    {"id": "office_2", "cell_id": "east", "category": "work", "latitude": 10.1, "longitude": 20.1, "popularity": 5}
  ],
  "cell_flows": [{"origin": "west", "destination": "east", "weight": 12}]
}
```

| Field | Requirement |
| --- | --- |
| `pois` | Nonempty catalog; string IDs unique within each region. |
| `cell_id` | Your chosen coarse spatial partition; use comparable granularity across regions. |
| `category` | Shared category names/taxonomy across all regions. |
| `latitude`, `longitude` | Finite geographic coordinates in degrees. |
| `popularity` | Optional nonnegative aggregate weight, default 0 (not estimated from target HATs). |
| `cell_flows` | Optional, default `[]`; nonnegative weights with endpoints in the catalog's cells. Duplicate edges are summed. |
| `provenance` | Required catalog source; flow/popularity sources required when supplied. |
| `profiles` | Optional `census`, `road`, `osm` dictionaries of comparable numerical region features. |

The runtime uses OD **destination rankings**, obtained by sorting aggregate weights, rather than the original OD count magnitudes. Missing OD stays missing; no target-trajectory fallback is computed. Category-conditioned target flows and POI-level transition tables are not created by the adapter.

`profiles` supplies region-level context for final realization. Use the same feature definitions and normalization across regions, fitted on source regions or externally fixed scales. Omitted groups have zero confidence, not fabricated Census/road/OSM observations. This fallback permits adaptation but need not match performance with complete context. Toy profile values are fictional.

## Indexed Runtime Format

`zerohat prepare` writes the following outside the input directory:

```text
prepared/
  dataset.json
  processed/<source>/{train.pkl,val.pkl,vocab.pkl}
  supports/popularity_cell_flow/<region>/city_environment.pkl
  mappings/<region>.json
  profiles/{census,road,osm}/public_city_profiles.json
```

Each runtime HAT has equal-length `micro_ids` (POIs), `macro_ids` (cells), `cat_ids`, `abs_time_ids`, and `gap_ids` lists. IDs 0/1/2 are reserved; actual IDs start at 3. Categories use one shared mapping; POI and cell IDs are region-local. Time/gap bins are 15 minutes: `abs_time_id = 3 + minute // 15`; `gap_id = 3 + elapsed_minutes // 15`, with the first gap ID set to 3. Only source splits are written. Preserve mappings alongside the model; changing the category vocabulary requires retraining.

Generation saves readable JSONL with original POI IDs, cell IDs, category names, `minute_bin_start`, `gap_bin_start_minutes` and synthetic `timestamp` values. Timestamps use an arbitrary base date and are monotonized by the original sampler; time/gap bins are model outputs and may not exactly agree with timestamp differences. They are not original observation dates. Indexed pickle files are for trusted local use only: never load untrusted pickle files or model checkpoints.

## Privacy Boundary

Removing identifiers does not anonymize mobility traces. Do not publish actual traces, derived samples, contextual aggregates, weights, logs, or prepared pickle files without appropriate authorization and privacy review. The package excludes all experiment data and learned artifacts. The adapter records declared provenance, but cannot independently certify that a user-supplied aggregate is public or privacy-safe.
