import itertools
import importlib.util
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

    def test_argmax_requires_an_ordered_real_numeric_domain(self):
        for logits in (np.array([[1+2j, 1+3j]]), np.array([[1, 2]], dtype=object),
                       np.array([["1", "2"]]), np.array([[True, False]])):
            with self.assertRaises(ValueError):
                argmax_tie_mae(logits, [0])
        self.assertEqual(argmax_tie_mae([[4,4]],[0])["uniform_expected_mae"], .5)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional learning dependencies not installed")
    def test_real_teacher_forced_evaluation_includes_only_active_coordinates(self):
        import torch
        from graphite_field.net import Planner, WindowDecoder, MASK, WINDOWS, FIELDS
        from graphite_field.train import config_samples, evaluate, targets

        planner,decoder=Planner(),WindowDecoder()
        with torch.no_grad():
            for param in list(planner.parameters())+list(decoder.parameters()):
                param.zero_()
        data=targets(config_samples("test",1,47))
        stats=evaluate(planner,decoder,data,torch.ones(MASK*MASK,dtype=torch.bool),
                       torch.zeros((3,WINDOWS,FIELDS),dtype=torch.long))
        ties=stats["coordinate_bin_argmax_ties"]
        self.assertGreater(stats["coordinate_tokens"],0)
        self.assertEqual(ties["tie_fraction"],1.)
        self.assertEqual(ties["min_mae"],0.)
        self.assertLessEqual(stats["coordinate_bin_mae"],ties["max_mae"])
