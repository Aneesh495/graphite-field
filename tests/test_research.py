from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from graphite_field.core import FieldError, canonical, digest
from graphite_field.corpus import duplicate_targets, make_suite, manifest, suite, validate_manifest
from graphite_field.evidence import save_report, verify_demo
from graphite_field.operator import demo


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workspace = TemporaryDirectory()
        cls.there = Path(cls.workspace.name)
        cls.report = demo(cls.there)

    @classmethod
    def tearDownClass(cls):
        cls.workspace.cleanup()

    def test_frozen_suite(self):
        rows = suite()["rows"]
        self.assertEqual(suite(), make_suite())
        self.assertEqual(len(rows), 320)
        self.assertEqual(len({row["prompt"] for row in rows}), 320)
        self.assertEqual(sum(row["drawn_text_probe"] for row in rows), 32)

    def test_manifest_split(self):
        self.assertEqual(len(manifest()["rows"]), 168)
        self.assertEqual(len(duplicate_targets(manifest())), 2)

    def test_independent_demo(self):
        self.assertEqual(verify_demo(self.there), self.report["changed_pixels"])

    def test_portable_demo_checks_pinned_pixels_and_exposes_drift(self):
        report = verify_demo(self.there, portable=True)
        self.assertEqual(report["captured_changed_pixels"], self.report["changed_pixels"])
        self.assertEqual(report["local_changed_pixels_outside_region"], 0)
        self.assertEqual(report["raster_drift_pixels"], {"before": 0, "after": 0, "alpha-control": 0})

    def test_attributed_quickdraw_input_rejects_rehashed_duplicates(self):
        import gzip
        from graphite_field.quickdraw import DATA, MANIFEST, load_subset, resources
        manifest, rows = load_subset()
        self.assertEqual(manifest["license"], "CC-BY-4.0")
        self.assertEqual(len(rows), 512)
        self.assertEqual(len(manifest["per_category"]), 8)
        rows[1] = deepcopy(rows[0])
        payload = canonical(rows)
        wrong = resources() | {DATA: gzip.compress(payload),
                               MANIFEST: canonical(manifest | {"payload_sha256": digest(payload)})}
        with self.assertRaisesRegex(FieldError, "duplicated"):
            load_subset(wrong)

    def test_leak_with_recomputed_manifest_digest(self):
        forged = manifest()
        forged["rows"][-1]["author_group"] = forged["rows"][0]["author_group"]
        self.assertNotEqual(digest(canonical(forged)), digest(canonical(manifest())))
        with self.assertRaisesRegex(FieldError, "multiple splits"):
            validate_manifest(forged)

    def test_out_of_range_pressure_with_recomputed_hash(self):
        data = self.there / "original.json"
        valid = data.read_bytes()
        try:
            import json
            content = json.loads(valid)
            content["strokes"][0]["pressure"] = 1.11
            invalid = canonical(content)
            data.write_bytes(invalid)
            report = deepcopy(self.report)
            report["sha256"]["original.json"] = digest(invalid)
            report["original_drawing"] = digest(invalid)
            save_report(self.there / "demo.json", report)
            with self.assertRaisesRegex(FieldError, "pressure"):
                verify_demo(self.there)
        finally:
            data.write_bytes(valid)
            save_report(self.there / "demo.json", self.report)

    def test_pixel_counter_with_recomputed_report_digest(self):
        report = deepcopy(self.report)
        report["changed_pixels"] += 1
        try:
            save_report(self.there / "demo.json", report)
            self.assertNotEqual(digest(canonical(report)), digest(canonical(self.report)))
            with self.assertRaisesRegex(FieldError, "counters"):
                verify_demo(self.there)
        finally:
            save_report(self.there / "demo.json", self.report)

    def test_replacement_stroke_claim_with_recomputed_hash(self):
        report = deepcopy(self.report)
        report["replacement_ids"][0] = "invented-detail-stroke"
        try:
            save_report(self.there / "demo.json", report)
            self.assertNotEqual(digest(canonical(report)), digest(canonical(self.report)))
            with self.assertRaisesRegex(FieldError, "mark IDs"):
                verify_demo(self.there)
        finally:
            save_report(self.there / "demo.json", self.report)

    def test_procedural_marks_claimed_as_learned(self):
        import json
        from types import SimpleNamespace
        paths = [self.there / name for name in ("original.json", "edited.json")]
        untouched = [path.read_bytes() for path in paths]
        fake_engine = "learned:" + "a" * 64
        report = deepcopy(self.report)
        report["engine"] = fake_engine
        try:
            for path, original in zip(paths, untouched):
                altered = canonical(json.loads(original) | {"engine": fake_engine})
                path.write_bytes(altered)
                report[path.stem + "_drawing"] = digest(altered)
                report["sha256"][path.name] = digest(altered)
            save_report(self.there / "demo.json", report)
            with self.assertRaisesRegex(FieldError, "Learned marks are absent"):
                verify_demo(self.there, SimpleNamespace(identity=fake_engine))
        finally:
            for path, original in zip(paths, untouched):
                path.write_bytes(original)
            save_report(self.there / "demo.json", self.report)

    def test_forged_checkpoint_lineage(self):
        try:
            import torch
            from graphite_field.net import Planner, WindowDecoder, load_checkpoint
        except ModuleNotFoundError:
            self.skipTest("PyTorch optional extra")
        with TemporaryDirectory() as location:
            path = Path(location) / "forged.pt"
            torch.save({"meta": {"format": 2, "data_version": 1, "dataset": "a" * 64},
                        "planner": Planner().state_dict(), "decoder": WindowDecoder().state_dict()}, path)
            digest(path.read_bytes())
            with self.assertRaisesRegex(FieldError, "corpus or format mismatch"):
                load_checkpoint(path)

    def test_predicted_mask_contour_emits_serializable_marks(self):
        try:
            import torch
            from graphite_field.net import guide_contour
        except ModuleNotFoundError:
            self.skipTest("PyTorch optional extra")
        mask = torch.zeros(24, 24)
        mask[4:20, 5:19] = .9
        guides = guide_contour([[23] * 14 for _ in range(7)], mask.numpy())
        self.assertEqual(len(guides), 7)
        self.assertTrue(all(type(component) is float for path in guides
                            for point in path for component in point))
        self.assertIsInstance(canonical(guides), bytes)
