import copy
import json
import pickle
import tempfile
import unittest
from pathlib import Path

from zerohat.prepare import (
    build_environment,
    encode_trace,
    prepare_dataset,
    region_name,
    validate_context,
)

EXAMPLES = Path(__file__).resolve().parents[1] / "examples/toy"


class DataInterfaceTests(unittest.TestCase):
    def setUp(self):
        self.context = json.loads((EXAMPLES / "source_a/context.json").read_text())
        self.categories = {"food": 3, "home": 4, "work": 5}
        self.env, self.mapping = build_environment("source_a", self.context, self.categories)

    def test_aligned_sequences_and_time_encoding(self):
        trace = encode_trace(
            {"events": [{"poi_id": "a_home", "minute": 480}, {"poi_id": "a_work", "minute": 540}]},
            self.context,
            self.mapping,
        )
        self.assertEqual({len(v) for v in trace.values()}, {2})
        self.assertEqual(trace["abs_time_ids"], [35, 39])
        self.assertEqual(trace["gap_ids"], [3, 7])

    def test_duplicate_poi_rejected(self):
        self.context["pois"].append(self.context["pois"][0])
        with self.assertRaisesRegex(ValueError, "Duplicate POI"):
            validate_context(self.context)

    def test_invalid_coordinates_and_popularity(self):
        for field, value in (
            ("latitude", 91),
            ("longitude", float("nan")),
            ("popularity", -1),
            ("popularity", True),
        ):
            with self.subTest(field=field, value=value):
                context = copy.deepcopy(self.context)
                context["pois"][0][field] = value
                with self.assertRaises(ValueError):
                    validate_context(context)

    def test_unknown_flow_cell_rejected(self):
        self.context["cell_flows"][0]["origin"] = "unknown"
        with self.assertRaises(ValueError):
            validate_context(self.context)

    def test_missing_provenance_rejected(self):
        self.context.pop("provenance")
        with self.assertRaisesRegex(ValueError, "provenance"):
            validate_context(self.context)

    def test_no_od_or_popularity_is_not_inferred_from_hats(self):
        self.context.pop("cell_flows")
        for poi in self.context["pois"]:
            poi.pop("popularity")
        env, _ = build_environment("source_a", self.context, self.categories)
        self.assertEqual(env["cell_flow_by_origin"], {})
        self.assertEqual(set(env["poi_popularity"].values()), {0})

    def test_invalid_event_rejected(self):
        for events in (
            [{"poi_id": "unknown", "minute": 480}] * 2,
            [{"poi_id": "a_home", "minute": 600}, {"poi_id": "a_work", "minute": 500}],
            [{"poi_id": "a_home", "minute": True}] * 2,
        ):
            with self.subTest(events=events), self.assertRaises(ValueError):
                encode_trace({"events": events}, self.context, self.mapping)

    def test_invalid_region_name_rejected(self):
        for name in ("../target", "/tmp/target", "Source A", "source/a"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                region_name(name)

    def test_shared_taxonomy_and_no_target_splits(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "prepared"
            result = prepare_dataset(EXAMPLES, output, ["source_a", "source_b"], ["target"])
            self.assertFalse(result["target_hats_loaded"])
            self.assertFalse((output / "processed/target").exists())
            mappings = [
                json.loads((output / f"mappings/{r}.json").read_text())
                for r in ("source_a", "source_b", "target")
            ]
            self.assertTrue(all(m["category_ids"] == mappings[0]["category_ids"] for m in mappings))
            with (output / "processed/source_a/train.pkl").open("rb") as handle:
                records = pickle.load(handle)
            self.assertEqual(len(records), 10)
            self.assertTrue(all("trace_id" not in t and "user_id" not in t for t in records))
            with self.assertRaisesRegex(ValueError, "already exists"):
                prepare_dataset(EXAMPLES, output, ["source_a", "source_b"], ["target"])

    def test_target_hats_are_never_opened(self):
        with tempfile.TemporaryDirectory() as folder:
            inputs = Path(folder) / "input"
            for region in ("source_a", "source_b", "target"):
                dest = inputs / region
                dest.mkdir(parents=True)
                for source in (EXAMPLES / region).iterdir():
                    (dest / source.name).write_text(source.read_text())
            (inputs / "target/train.jsonl").write_text("THIS IS NOT VALID JSON")
            prepare_dataset(inputs, Path(folder) / "output", ["source_a", "source_b"], ["target"])

    def test_overlapping_regions_rejected(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            self.assertRaisesRegex(ValueError, "distinct"),
        ):
            prepare_dataset(EXAMPLES, Path(folder) / "output", ["source_a"], ["source_a"])

    def test_input_output_overlap_rejected(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            prepare_dataset(EXAMPLES, EXAMPLES / "output", ["source_a"], ["target"])


if __name__ == "__main__":
    unittest.main()
