import unittest
import numpy as np
from graphite_field import texture

class LinearTextureTests(unittest.TestCase):
    def test_true_nonperiodic_shift_and_minimum_support(self):
        rng=np.random.default_rng(625)
        a=rng.normal(size=(12,12))
        b=rng.normal(size=a.shape);b[2:,3:]=a[:-2,:-3]
        got=texture.linear_texture_registration(a,b,max_shift=(5,5),min_overlap=.5)
        self.assertEqual(got["shift_yx"],[-2,-3])
        self.assertAlmostEqual(got["best_correlation"],1)
        self.assertEqual(got["paired_pixels"],90)
        self.assertGreaterEqual(got["paired_pixels"],72)
        self.assertEqual(got["equivalent_peak_count"],1)

    def test_independent_slice_oracle_and_undefined(self):
        rng=np.random.default_rng(929)
        for _ in range(10):
            a,b=rng.normal(size=(2,6,7))
            values=[]
            for dy in range(-2,3):
                for dx in range(-2,3):
                    pairs=[(a[y,x],b[y-dy,x-dx]) for y in range(6) for x in range(7)
                           if 0<=y-dy<6 and 0<=x-dx<7]
                    if len(pairs)>=21:
                        values.append((np.corrcoef(np.array(pairs).T)[0,1],dy,dx,len(pairs)))
            v,dy,dx,n=max(values)
            found=texture.linear_texture_registration(a,b,max_shift=(2,2))
            self.assertAlmostEqual(found["best_correlation"],v,places=12)
            self.assertEqual(found["shift_yx"],[dy,dx])
            self.assertEqual(found["paired_pixels"],n)
        self.assertIsNone(texture.linear_texture_registration(np.ones((3,3)),np.ones((3,3)),max_shift=(1,1)))
        a=np.tile(np.arange(6),(6,1))
        out=texture.linear_texture_registration(a,a,max_shift=(1,1))
        self.assertIsNone(out["shift_yx"])
        self.assertGreater(out["equivalent_peak_count"],1)

    def test_bounds_and_nonfinite_rejected(self):
        a=np.ones((3,3))
        for kw in ({"max_shift":(3,1)},{"max_shift":(-1,1)},{"max_shift":(1,1),"min_overlap":0},{"max_shift":(1,1),"min_overlap":float("nan")}):
            with self.assertRaises(ValueError): texture.linear_texture_registration(a,a,**kw)
        with self.assertRaises(ValueError): texture.linear_texture_registration(a,a*np.nan,max_shift=(1,1))
