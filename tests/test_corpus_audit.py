"""Independent pixel-set oracle for the finite synthetic mask audit."""

from fractions import Fraction
from pathlib import Path
import json
import subprocess
import sys
import unittest

from graphite_field.corpus import duplicate_targets, manifest
from graphite_field.geometry import mask

ROOT = Path(__file__).resolve().parents[1]


def pixels(row):
    return {i for i, value in enumerate(mask(row["subject"], row["orientation"], row["variant"]).tobytes())
            if value > 127}


def score(a, b):
    return Fraction(len(a & b), len(a | b))


class CorpusAuditTests(unittest.TestCase):
    def test_command_matches_independent_recipe_weighted_oracle(self):
        result = subprocess.run([sys.executable, "-m", "graphite_field", "audit-corpus"],
                                cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        audit = json.loads(result.stdout)
        value = manifest()
        hashes = duplicate_targets(value)
        training = [r for r in value["rows"] if r["split"] == "train"]
        bits = {r["id"]: pixels(r) for r in value["rows"]}
        self.assertEqual(audit["training_recipes"], len(training))
        self.assertEqual(audit["mask_side"], 24)
        self.assertEqual(audit["population"], "frozen-recipe-uniform")
        self.assertEqual(len(audit["held_out"]), 72)
        indexed = {r["id"]: r for r in audit["held_out"]}
        self.assertEqual(len(indexed), 72)

        def majority(rows):
            return {i for i in range(24 * 24)
                    if 2 * sum(i in bits[t["id"]] for t in rows) > len(rows)}

        global_prediction = majority(training)
        for split in ("validation", "test"):
            stats = audit["splits"][split]
            held = [r for r in value["rows"] if r["split"] == split]
            included = [r for r in held if r["target_sha256"] not in hashes]
            self.assertEqual(stats["recipes"], len(held))
            self.assertEqual(stats["excluded_full_target"], len(held) - len(included))
            self.assertEqual(stats["included"], len(included))
            local, global_scores, conditioned_scores, tie_counts = [], [], [], []
            for r in held:
                reference = bits[r["id"]]
                matched = [t for t in training if
                           (t["subject"], t["orientation"]) == (r["subject"], r["orientation"])]
                nearest = min(matched, key=lambda t: (-score(reference, bits[t["id"]]), t["id"]))
                observed = indexed[r["id"]]
                self.assertEqual(observed["nearest_train_id"], nearest["id"])
                ties = sorted(t["id"] for t in matched if score(reference, bits[t["id"]]) == score(reference, bits[nearest["id"]]))
                self.assertEqual(observed["nearest_tied_ids"], ties)
                self.assertEqual(observed["full_target_duplicate"], r["target_sha256"] in hashes)
                self.assertEqual(observed["nearest_intersection"], len(reference & bits[nearest["id"]]))
                self.assertEqual(observed["nearest_union"], len(reference | bits[nearest["id"]]))
                self.assertEqual(observed["conditioned_prediction_intersection"], len(reference & majority(matched)))
                self.assertEqual(observed["conditioned_prediction_union"], len(reference | majority(matched)))
                if r["target_sha256"] not in hashes:
                    local.append(score(reference, bits[nearest["id"]]))
                    tie_counts.append(len(ties))
                    global_scores.append(score(reference, global_prediction))
                    conditioned_scores.append(score(reference, majority(matched)))
            self.assertEqual(stats["nearest_tied_recipes"], sum(n>1 for n in tie_counts))
            self.assertEqual(stats["nearest_max_tie_size"], max(tie_counts, default=0))
            self.assertEqual(stats["exact_mask"], sum(x == 1 for x in local))
            self.assertEqual(stats["at_least_95pct_iou"], sum(x >= Fraction(95, 100) for x in local))
            self.assertAlmostEqual(stats["global_majority_mean_iou"],
                                   float(sum(global_scores) / len(global_scores)), places=6)
            self.assertAlmostEqual(stats["conditioned_majority_mean_iou"],
                                   float(sum(conditioned_scores) / len(conditioned_scores)), places=6)
            self.assertGreater(stats["conditioned_majority_mean_iou"], stats["global_majority_mean_iou"])

    def test_equal_score_tie_selects_stable_recipe_id(self):
        from graphite_field.corpus_audit import nearest_mask
        import numpy as np
        ref = np.array([True, False, True])
        a = np.array([True, True, False])
        b = np.array([False, True, True])
        self.assertEqual(nearest_mask(ref, [("z", a), ("a", b)]), ("a", 1, 3))

    def test_majority_uses_training_only_and_strict_ties(self):
        import numpy as np
        from graphite_field.corpus_audit import majority_mask
        result = majority_mask([np.array([True, True, False]), np.array([False, True, False])])
        np.testing.assert_array_equal(result, [False, True, False])

    def test_exact_ratio_ties_keep_all_equal_neighbors(self):
        from graphite_field.corpus_audit import nearest_mask_detail
        import numpy as np
        ref = np.array([True, True, False, False])
        a = np.array([True, False, False, False])
        b = np.array([True, True, True, True])
        c = np.array([False, False, True, False])
        for pairs in [[("z",b),("a",a),("c",c)], [("a",a),("c",c),("z",b)]]:
            self.assertEqual(nearest_mask_detail(ref,pairs), ("a",1,2,["a","z"]))
