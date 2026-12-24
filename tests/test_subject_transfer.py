"""Independent oracle for subject-disjoint silhouette transfer."""
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys
import unittest

from graphite_field.corpus import duplicate_targets, manifest
from graphite_field.geometry import mask

ROOT = Path(__file__).resolve().parents[1]


class SubjectTransferTests(unittest.TestCase):
    def test_two_resolution_subject_holdout_matches_set_oracle(self):
        run = subprocess.run([sys.executable, "-m", "graphite_field", "audit-subject-transfer"],
                             cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stderr)
        report = json.loads(run.stdout)
        value = manifest()
        excluded = duplicate_targets(value)
        train = [r for r in value["rows"] if r["split"] == "train"]
        test = [r for r in value["rows"] if r["split"] == "test" and
                r["target_sha256"] not in excluded]
        self.assertEqual(report["format"], "graphite-subject-transfer-v1")
        self.assertEqual(report["included_test_recipes"], len(test))
        self.assertEqual({r["side"] for r in report["resolutions"]}, {24, 48})
        for resolution in report["resolutions"]:
            side = resolution["side"]
            bits = {r["id"]: {i for i, val in enumerate(mask(
                r["subject"], r["orientation"], r["variant"], side).tobytes()) if val > 127}
                for r in value["rows"]}
            indexed = {r["id"]: r for r in resolution["rows"]}
            self.assertEqual(set(indexed), {r["id"] for r in test})
            sums = {key: [] for key in ("seen_nearest", "unseen_nearest", "seen_majority",
                                        "unseen_majority")}
            for row in test:
                available = [t for t in train if t["orientation"] == row["orientation"]]
                same = [t for t in available if t["subject"] == row["subject"]]
                other = [t for t in available if t["subject"] != row["subject"]]
                ref = bits[row["id"]]
                def iou(a):
                    return Fraction(len(ref & a), len(ref | a))
                def majority(items):
                    return {i for i in range(side*side)
                            if 2*sum(i in bits[t["id"]] for t in items) > len(items)}
                near = min(available, key=lambda t: (-iou(bits[t["id"]]), t["id"]))
                far = min(other, key=lambda t: (-iou(bits[t["id"]]), t["id"]))
                observed = indexed[row["id"]]
                self.assertEqual(observed["seen_nearest_train_id"], near["id"])
                self.assertEqual(observed["unseen_nearest_train_id"], far["id"])
                self.assertNotEqual(far["subject"], row["subject"])
                scores = dict(seen_nearest=bits[near["id"]], unseen_nearest=bits[far["id"]],
                              seen_majority=majority(same), unseen_majority=majority(other))
                for name, bitmap in scores.items():
                    self.assertEqual(observed[name+"_intersection"], len(ref & bitmap))
                    self.assertEqual(observed[name+"_union"], len(ref | bitmap))
                    sums[name].append(iou(bitmap))
            for name, vals in sums.items():
                self.assertAlmostEqual(resolution["mean_iou"][name],
                                       float(sum(vals)/len(vals)), places=6)
