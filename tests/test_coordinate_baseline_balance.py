"""Synthetic paired contrasts and actual evaluator wiring."""
import itertools
from fractions import Fraction
import unittest
import numpy as np
from graphite_field.coordinate_metrics import coordinate_baseline_balance


class CoordinateBaselineBalanceTests(unittest.TestCase):
    def test_paired_reversal_and_padding(self):
        y = np.zeros((4, 1, 1, 10), dtype=np.int64)
        a = y.copy()
        b = y.copy()
        mask = np.zeros_like(y, dtype=bool)
        mask[0] = True
        mask[1:3, :, :, 0] = True
        b[0] = 1
        a[1:3, :, :, 0] = 2
        a[3] = 900
        result = coordinate_baseline_balance(a, b, y, mask)
        self.assertEqual(result["scene_token_counts"], [10, 1, 1])
        self.assertEqual(result["scene_absolute_error_deltas"], [-10, 2, 2])
        self.assertEqual(result["pooled_token_mae_delta"], -0.5)
        self.assertEqual(result["equal_scene_mae_delta"], 1.0)
        self.assertTrue(result["strict_direction_reversal"])
        reverse = coordinate_baseline_balance(b, a, y, mask)
        self.assertEqual(reverse["pooled_token_mae_delta"], 0.5)
        self.assertEqual(reverse["equal_scene_mae_delta"], -1.0)
        self.assertTrue(reverse["strict_direction_reversal"])

    def test_literal_fraction_oracle_for_unequal_group_sizes(self):
        for sizes in itertools.product(range(1, 4), repeat=3):
            for differences in itertools.product(range(-2, 3), repeat=3):
                y = np.zeros((3, 1, 1, 3), dtype=np.int64)
                a, b = y.copy(), y.copy()
                active = np.zeros_like(y, dtype=bool)
                rows = []
                for i, (n, d) in enumerate(zip(sizes, differences, strict=True)):
                    active[i, 0, 0, :n] = True
                    a[i, 0, 0, :n] = max(d, 0)
                    b[i, 0, 0, :n] = max(-d, 0)
                    rows.extend([d] * n)
                pooled = Fraction(sum(rows), len(rows))
                equal = Fraction(sum(differences), 3)
                result = coordinate_baseline_balance(a, b, y, active)
                self.assertEqual(result["pooled_token_mae_delta"], float(pooled))
                self.assertEqual(result["equal_scene_mae_delta"], float(equal))
                self.assertEqual(result["strict_direction_reversal"], pooled * equal < 0)

    def test_actual_evaluator_reports_pooled_and_balanced_baseline_contrast(self):
        try:
            import torch
            from graphite_field.train import config_samples, targets, evaluate
            from graphite_field.net import Planner, WindowDecoder, PAD
        except ModuleNotFoundError:
            self.skipTest("PyTorch optional extra")
        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(2)
            torch.manual_seed(112)
            train = targets(config_samples("train", 2, 81))
            validation = targets(config_samples("validation", 3, 219))
            report = evaluate(Planner(), WindowDecoder(True), validation,
                              train[1].mean(0) > .5,
                              torch.mode(train[4], dim=0).values.clamp_max(PAD - 1))
        finally:
            torch.set_num_threads(threads)
        compare = report["coordinate_baseline_balance"]
        self.assertEqual(compare["active_tokens"], report["coordinate_tokens"])
        self.assertEqual(compare["nonempty_scenes"], 3)
        self.assertAlmostEqual(compare["pooled_token_mae_delta"],
                               report["coordinate_bin_mae"] - report["marginal_coordinate_bin_mae"],
                               places=5)
        exact = sum((Fraction(d, n) for d, n in zip(compare["scene_absolute_error_deltas"],
                                                    compare["scene_token_counts"], strict=True)), Fraction()) / 3
        self.assertEqual(compare["equal_scene_mae_delta"], float(exact))
