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


    def test_sparse_and_dense_maxima_match_literal_error_arrays(self):
        rng = np.random.default_rng(331)
        for rows in [1, 5, 31]:
            for bins in [1, 3, 17, 129]:
                for density in [1, 2, bins]:
                    logits = rng.integers(-10, 0, size=(rows, bins))
                    for row in logits:
                        row[rng.choice(bins, min(density, bins), replace=False)] = 5
                    truth = rng.integers(0, bins, rows)
                    all_errors = [np.abs(np.flatnonzero(row == row.max()) - y)
                                  for row, y in zip(logits, truth, strict=True)]
                    actual = argmax_tie_mae(logits, truth)
                    self.assertEqual(actual, {
                        "min_mae": float(np.mean([v.min() for v in all_errors])),
                        "max_mae": float(np.mean([v.max() for v in all_errors])),
                        "uniform_expected_mae": float(np.mean([v.mean() for v in all_errors])),
                        "tie_fraction": float(np.mean([len(v) > 1 for v in all_errors])),
                    })

    def test_paired_native_sparse_decoder_tie_workload(self):
        import time
        import statistics
        rng = np.random.default_rng(312)
        logits = rng.standard_normal((1024, 2048))
        target = rng.integers(0, 2048, 1024)
        for i, row in enumerate(logits):
            if i % 3 == 0:
                row[-2:] = row.max() + 1
        def prior():
            a, y = np.asarray(logits), np.asarray(target)
            if (a.ndim != 2 or y.ndim != 1 or a.shape[0] != y.size or not y.size
                    or a.shape[1] == 0 or a.dtype.kind not in "fiu" or y.dtype.kind not in "iu"
                    or not np.isfinite(a).all() or np.any(y < 0) or np.any(y >= a.shape[1])):
                raise ValueError("Expected finite active logits and matching integer targets")
            ties = a == a.max(axis=1, keepdims=True)
            counts = ties.sum(axis=1)
            errors = np.abs(np.arange(a.shape[1], dtype=np.int64)[None, :] - y.astype(np.int64)[:, None])
            lo = np.where(ties, errors, a.shape[1]).min(axis=1)
            hi = np.where(ties, errors, 0).max(axis=1)
            expected = (errors * ties).sum(axis=1) / counts
            return dict(min_mae=float(lo.mean()), max_mae=float(hi.mean()),
                        uniform_expected_mae=float(expected.mean()), tie_fraction=float((counts > 1).mean()))
        def sparse():
            return argmax_tie_mae(logits, target)
        self.assertEqual(prior(), sparse())
        times = [[], []]
        for rep in range(5):
            values = [None, None]
            for side in ([0, 1] if rep % 2 == 0 else [1, 0]):
                start = time.perf_counter()
                values[side] = (prior, sparse)[side]()
                times[side].append((time.perf_counter() - start) * 1000)
            self.assertEqual(*values)
        print(f"Coordinate tie metrics: {logits.size} dense error entries -> "
              f"{int((logits == logits.max(axis=1, keepdims=True)).sum())} sparse entries, "
              f"paired {statistics.median(times[0]):.3f} -> {statistics.median(times[1]):.3f} ms")
