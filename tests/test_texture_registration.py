import unittest
import numpy as np
from graphite_field.texture import periodic_texture_registration, texture_spectrum_tv

class TextureRegistrationTests(unittest.TestCase):
    def test_shift_and_spectrum_blindness(self):
        a = np.random.default_rng(12).normal(size=(9,11))
        b = np.roll(a,(2,3),(0,1))
        self.assertAlmostEqual(texture_spectrum_tv(a,b),0.,places=12)
        r = periodic_texture_registration(a,b)
        self.assertEqual(r["shift_yx"],[7,8])
        self.assertEqual(r["equivalent_peak_count"],1)
        self.assertAlmostEqual(r["best_correlation"],1.)
        self.assertLess(r["unshifted_correlation"],.5)

    def test_oracle_and_reflection(self):
        rng = np.random.default_rng(22)
        for shape in [(3,5),(4,6),(7,5)]:
            a = rng.normal(size=shape)
            b = a[::-1,::-1]
            result = periodic_texture_registration(a,b)
            x,y = a-a.mean(),b-b.mean()
            direct = [float(np.sum(x*np.roll(y,(i,j),(0,1)))/np.sqrt(np.sum(x*x)*np.sum(y*y)))
                      for i in range(shape[0]) for j in range(shape[1])]
            self.assertAlmostEqual(result["best_correlation"],max(direct),places=12)
            self.assertEqual(result["shift_yx"],list(divmod(int(np.argmax(direct)),shape[1])))

    def test_ambiguous_and_constant(self):
        a=np.tile([0,1],(4,4))
        r=periodic_texture_registration(a,a)
        self.assertEqual(r["equivalent_peak_count"],16)
        self.assertIsNone(r["shift_yx"])
        self.assertIsNone(periodic_texture_registration(np.ones((3,4)),np.zeros((3,4))))
        with self.assertRaises(ValueError):
            periodic_texture_registration(np.ones((2,3)),np.ones((3,2)))
