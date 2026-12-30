"""Synthetic same-histogram controls, not a human preference or quality claim."""
import unittest
import numpy as np
from graphite_field.texture import radial_power_mass, texture_spectrum_tv

class TextureSpectrumTests(unittest.TestCase):
    def test_equal_histogram_blind_to_spatial_frequency(self):
        y,x=np.mgrid[:16,:24]
        coarse=((x//6)%2)*255
        fine=((x+y)%2)*255
        np.testing.assert_array_equal(np.bincount(coarse.ravel()),np.bincount(fine.ravel()))
        self.assertGreater(texture_spectrum_tv(coarse,fine),.95)
        self.assertAlmostEqual(texture_spectrum_tv(coarse,np.roll(coarse,3,axis=1)),0.,places=12)
    def test_mass_conservation_and_rectangular_transpose(self):
        rng=np.random.default_rng(88)
        for shape in [(1,5),(5,7),(8,9),(17,8),(32,32)]:
            a=rng.normal(size=shape)
            m=radial_power_mass(a)
            self.assertAlmostEqual(float(m.sum()),float(np.var(a)),places=12)
            np.testing.assert_allclose(m,radial_power_mass(a.T),atol=1e-12)
            self.assertAlmostEqual(texture_spectrum_tv(a,2*a+3),0.,places=12)
    def test_degenerate_and_bad_inputs(self):
        self.assertEqual(texture_spectrum_tv(np.ones((3,4)),np.zeros((3,4))),0.)
        self.assertEqual(texture_spectrum_tv(np.ones((3,4)),np.arange(12).reshape(3,4)),1.)
        with self.assertRaises(ValueError):
            texture_spectrum_tv(np.ones((2,3)),np.ones((3,2)))
        with self.assertRaises(ValueError):
            radial_power_mass(np.full((2,3),np.nan))
    def test_extreme_contrast_keeps_normalized_frequency_mass(self):
        pattern=np.array([[0.,1.,0.,1.],[1.,0.,1.,0.]])
        low,high=pattern*1.e-300,pattern*1.e300
        self.assertAlmostEqual(texture_spectrum_tv(low,high),0.0,places=12)
        self.assertEqual(texture_spectrum_tv(low,np.zeros_like(low)),1.0)
        self.assertEqual(texture_spectrum_tv(np.full_like(pattern,1.e308),np.zeros_like(pattern)),0.0)
        np.testing.assert_array_equal(radial_power_mass(np.full_like(pattern,1.e308)),0.0)
        m=radial_power_mass(pattern*1.e150)
        self.assertTrue(np.isfinite(m).all())
        self.assertAlmostEqual(float(m.sum()/1.e300),.25,places=12)
        with self.assertRaisesRegex(ValueError,"representable"):
            radial_power_mass(high)

    def test_prompt_evidence_integrates_metric(self):
        from graphite_field.corpus import suite
        from graphite_field.evidence import prompt_case, aggregate
        from graphite_field.render import Renderer
        row=suite()["rows"][0]
        record,elapsed=prompt_case(row,None,Renderer())
        self.assertIn("texture_spectrum_tv",record)
        self.assertEqual(record["texture_spectrum_tv"],0.)
        self.assertEqual(aggregate([record],[elapsed])["mean_texture_spectrum_tv"],0.)

    def test_integer_anchor_preserves_exact_high_offset_spectral_contrast(self):
        y,x=np.mgrid[:8,:12]
        fine=((x+y)%2).astype(np.int64)
        coarse=((x//3)%2).astype(np.int64)
        for dtype,offset in [(np.int64, 2**62), (np.int64, -(2**62)), (np.uint64, 2**64-3)]:
            a=fine.astype(dtype)+np.array(offset,dtype=dtype)
            b=coarse.astype(dtype)+np.array(offset,dtype=dtype)
            constant=np.full(a.shape,offset,dtype=dtype)
            np.testing.assert_allclose(radial_power_mass(a),radial_power_mass(fine),atol=1e-14,rtol=1e-14)
            self.assertAlmostEqual(float(radial_power_mass(a).sum()),.25,places=12)
            self.assertAlmostEqual(texture_spectrum_tv(a,b),texture_spectrum_tv(fine,coarse),places=12)
            self.assertEqual(texture_spectrum_tv(a,constant),1.)
