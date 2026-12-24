import importlib.util
import math
import unittest
import numpy as np

from graphite_field.coordinate_metrics import coordinate_group_rmse


class CoordinateGroupTests(unittest.TestCase):
    def test_rare_scene_cannot_hide_under_active_token_pooling(self):
        actual=np.zeros((2,3,10,4),dtype=np.int64)
        predicted=actual.copy()
        active=np.zeros_like(actual,dtype=bool)
        active[0].flat[:100]=True
        active[1,2,0,0]=True
        predicted[1,2,0,0]=10
        predicted[1,1,9,3]=100000  # padding is never part of the metric
        stats=coordinate_group_rmse(predicted,actual,active)
        self.assertAlmostEqual(stats["pooled_token_rmse"],10/math.sqrt(101))
        self.assertAlmostEqual(stats["balanced_scene_rmse"],10/math.sqrt(2))
        self.assertEqual(stats["worst_scene"],{"index":1,"tokens":1,"rmse":10.0})
        self.assertEqual(stats["active_tokens"],101)
        self.assertEqual(sum(row["tokens"] for row in stats["decoder_layers"]),101)

    def test_equal_error_and_no_active_tokens(self):
        actual=np.zeros((3,3,2,2),dtype=np.int64)
        active=np.zeros_like(actual,dtype=bool)
        active[0,:,:,:]=True
        active[1,1,0,0]=True
        stats=coordinate_group_rmse(actual+2,actual,active)
        self.assertEqual(stats["pooled_token_rmse"],2)
        self.assertEqual(stats["balanced_scene_rmse"],2)
        self.assertEqual(stats["scenes_with_tokens"],2)
        self.assertEqual(stats["scenes_total"],3)
        with self.assertRaises(ValueError):
            coordinate_group_rmse(actual,actual,np.zeros_like(active))
        with self.assertRaises(ValueError):
            coordinate_group_rmse(actual,actual,active.astype(int))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional learning dependencies not installed")
    def test_evaluate_keeps_actual_active_token_support(self):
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
        groups=stats["coordinate_group_rmse"]
        self.assertEqual(groups["active_tokens"],stats["coordinate_tokens"])
        self.assertEqual(groups["scenes_total"],stats["samples"])
        self.assertGreaterEqual(groups["pooled_token_rmse"]+1e-6,stats["coordinate_bin_mae"])
