"""Independent finite-alphabet checks for the production tonal-evidence metric."""
import statistics
import time
import unittest

import numpy as np

from graphite_field.evidence import _tonal_histogram


class TonalHistogramTest(unittest.TestCase):
    def test_exact_bins_and_pair_distance(self):
        rng = np.random.default_rng(82614)
        images = [np.arange(256, dtype=np.uint8), np.zeros((0, 5), dtype=np.uint8)]
        images += [rng.integers(0, 256, (1+i%43, 1+i%59), dtype=np.uint8)
                   for i in range(256)]
        for image in images:
            for view in (image, image[..., ::2]):
                literal = np.array([np.count_nonzero((view >= 16*i) & (view.astype(np.int16) < 16*(i+1)))
                                    for i in range(16)])
                np.testing.assert_array_equal(_tonal_histogram(view), literal)
                np.testing.assert_array_equal(_tonal_histogram(view),
                                              np.histogram(view, bins=16, range=(0, 256))[0])
        with self.assertRaises(ValueError):
            _tonal_histogram(np.array([1.5]))
        pair = rng.integers(0, 256, (2,115,144), dtype=np.uint8)
        def old(a):
            return np.histogram(a, bins=16, range=(0, 256))[0]
        expected = sum(np.abs(old(pair[0])-old(pair[1]))) / (144*115*2)
        measured = sum(np.abs(_tonal_histogram(pair[0])-_tonal_histogram(pair[1]))) / (144*115*2)
        self.assertEqual(expected, measured)
        def timing(fn):
            samples=[]
            for _ in range(5):
                start=time.perf_counter_ns()
                for _ in range(100):
                    fn(pair[0]);fn(pair[1])
                samples.append((time.perf_counter_ns()-start)/1e6)
            return statistics.median(samples)
        print(f"tonal histogram 516 independent views; 100 image pairs median ms original={timing(old):.3f} exact-byte={timing(_tonal_histogram):.3f}")


if __name__ == "__main__":
    unittest.main()
