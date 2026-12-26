import unittest

import numpy as np

from graphite_field.decoder_selection import decoder_selection_audit


class DecoderSelectionIdentityTests(unittest.TestCase):
    def test_identity_fields_cannot_be_blank_padded_or_scalar_strings(self):
        y=np.zeros((2,1,1,3),dtype=np.int64)
        mask=np.ones_like(y,dtype=bool)
        c={"a":(y,y)}
        for invalid in ("ab", ["a"," "], ["a"," b"], ["a",""]):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    decoder_selection_audit(c,(y,mask,invalid),(y,mask,["h1","h2"]))
        with self.assertRaises(ValueError):
            decoder_selection_audit(c,(y,mask,["a","b"]),(y,mask,["a ","c"]))

    def test_report_names_actual_nonempty_scene_denominator(self):
        y=np.zeros((2,1,1,3),dtype=np.int64)
        mask=np.ones_like(y,dtype=bool)
        mask[1]=False
        p=y.copy();p[1]=999
        r=decoder_selection_audit({"a":(p,p)},(y,mask,["a","b"]),(y,mask,["c","d"]))
        self.assertEqual(r["validation_scenes"],2)
        self.assertEqual(r["validation_scenes_with_tokens"],1)
        self.assertEqual(r["confirmation_scenes_with_tokens"],1)
        self.assertEqual(r["confirmation_scene_mae"],0)
