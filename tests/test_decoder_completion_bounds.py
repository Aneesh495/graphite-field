import itertools
import unittest
from fractions import Fraction

import numpy as np

from graphite_field.decoder_selection import decoder_completion_bounds


class DecoderCompletionTests(unittest.TestCase):
    def test_sharp_equal_scene_bounds_match_all_completions(self):
        y = np.array([0, 2, 1, 2]).reshape(2, 1, 1, 2)
        a = np.array([0, 2, 1, 99]).reshape(y.shape)
        b = np.array([2, 99, 0, 99]).reshape(y.shape)
        active = np.array([1, 1, 1, 0], dtype=bool).reshape(y.shape)
        ma = np.array([1, 1, 0, 0], dtype=bool).reshape(y.shape)
        mb = np.array([1, 0, 1, 0], dtype=bool).reshape(y.shape)
        totals = []
        for x, z in itertools.product(range(3), repeat=2):
            totals.append((Fraction(-2-abs(z-2), 2) + abs(x-1)-1) / 2)
        r = decoder_completion_bounds(a, b, y, active, ma, mb, 0, 2)
        self.assertEqual(Fraction(r["lower_exact"]), min(totals))
        self.assertEqual(Fraction(r["upper_exact"]), max(totals))
        self.assertEqual(r["missing_predictions"], 2)
        self.assertEqual(r["active_scenes"], 2)
        self.assertEqual(r["strict_direction"], -1)

    def test_missing_is_not_zero_and_range_is_checked(self):
        y = np.zeros((1,1,1,2), dtype=np.int64)
        active = np.ones_like(y, dtype=bool)
        known = np.array([True, False]).reshape(y.shape)
        a = y.copy()
        b = np.ones_like(y)
        r = decoder_completion_bounds(a,b,y,active,known,known,0,2)
        self.assertEqual((r["lower_exact"],r["upper_exact"],r["strict_direction"]),("-3/2","1/2",0))
        full = decoder_completion_bounds(a,b,y,active,active,active,0,2)
        self.assertEqual((full["lower_exact"],full["upper_exact"],full["strict_direction"]),("-1","-1",-1))
        with self.assertRaises(ValueError):
            decoder_completion_bounds(a,b*3,y,active,active,active,0,2)
        with self.assertRaises(ValueError):
            decoder_completion_bounds(a,b,y,active,active,active,2,1)
