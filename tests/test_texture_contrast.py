import unittest
import numpy as np
from graphite_field import texture

class TextureContrastTests(unittest.TestCase):
    def test_brightness_does_not_hide_inversion(self):
        x=np.arange(12.).reshape(3,4)
        r=texture.texture_contrast_response(100+x,200-2*x)
        self.assertAlmostEqual(r["contrast_gain"],-2.)
        self.assertAlmostEqual(r["unexplained_relative_rms"],0.,places=12)
        self.assertAlmostEqual(r["mean_bias"],100-3*x.mean())
        self.assertIsNone(texture.texture_contrast_response(np.ones((2,3)),x[:2,:3])["contrast_gain"])
    def test_least_squares_oracle(self):
        rng=np.random.default_rng(81)
        for _ in range(30):
            x,y=rng.normal(size=(2,4,7))
            r=texture.texture_contrast_response(x,y)
            X=np.column_stack((np.ones(x.size),x.ravel()))
            intercept,slope=np.linalg.lstsq(X,y.ravel(),rcond=None)[0]
            self.assertAlmostEqual(r["contrast_gain"],slope)
            self.assertAlmostEqual(r["unexplained_relative_rms"],np.linalg.norm(y.ravel()-X@[intercept,slope])/np.linalg.norm(x-x.mean()))
        with self.assertRaises(ValueError):texture.texture_contrast_response([1],[2])

    def test_large_integer_offsets_preserve_exact_contrast_and_bias(self):
        base=np.uint64(2**63)
        x=base+np.arange(12,dtype=np.uint64).reshape(3,4)
        y=base+np.uint64(10)+2*np.arange(12,dtype=np.uint64).reshape(3,4)
        r=texture.texture_contrast_response(x,y)
        self.assertAlmostEqual(r["contrast_gain"],2.,places=12)
        self.assertAlmostEqual(r["mean_bias"],15.5,places=12)
        self.assertAlmostEqual(r["unexplained_relative_rms"],0.,places=12)

    def test_independent_contrast_scales_keep_representable_high_gain(self):
        x=np.array([[0.,1e-200,2e-200]])
        y=np.array([[0.,1e100,2e100]])
        r=texture.texture_contrast_response(x,y)
        self.assertTrue(np.isfinite(r["contrast_gain"]))
        self.assertAlmostEqual(r["contrast_gain"]/1e300,1.,places=13)
        self.assertEqual(r["unexplained_relative_rms"],0.)
        self.assertAlmostEqual(r["mean_bias"]/1e100,1.,places=13)

    def test_identical_high_offset_fields_keep_unit_gain(self):
        x=np.array([[2**53,2**53+2,2**53+4]],dtype=np.float64)
        r=texture.texture_contrast_response(x,x.copy())
        self.assertEqual(r["mean_bias"],0.)
        self.assertEqual(r["contrast_gain"],1.)
        self.assertEqual(r["unexplained_relative_rms"],0.)
