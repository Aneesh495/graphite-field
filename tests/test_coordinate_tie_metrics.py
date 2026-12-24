import itertools
import unittest
import numpy as np

from graphite_field.coordinate_metrics import argmax_tie_mae


class CoordinateTieTests(unittest.TestCase):
    def test_every_tie_choice_matches_exact_bin_error(self):
        logits=np.array([[3,3,0,3],[0,2,2,1],[0,1,4,2]],float)
        truth=np.array([3,0,1])
        stats=argmax_tie_mae(logits,truth)
        maxima=[np.flatnonzero(row==row.max()) for row in logits]
        errors=[np.mean(np.abs(np.array(chosen)-truth)) for chosen in itertools.product(*maxima)]
        self.assertAlmostEqual(stats["min_mae"],min(errors))
        self.assertAlmostEqual(stats["max_mae"],max(errors))
        self.assertAlmostEqual(stats["uniform_expected_mae"],np.mean(errors))
        self.assertAlmostEqual(stats["tie_fraction"],2/3)

    def test_unique_logits_and_invalid_observations(self):
        stats=argmax_tie_mae([[0.,1.,2.],[2.,1.,0.]],[1,0])
        self.assertEqual(stats,dict(min_mae=.5,max_mae=.5,uniform_expected_mae=.5,tie_fraction=0.))
        for logits,truth in (([[float("nan"),0.]],[0]), ([[1.,0.]],[2]), ([[1.,0.]],[True])):
            with self.assertRaises(ValueError):
                argmax_tie_mae(logits,truth)
