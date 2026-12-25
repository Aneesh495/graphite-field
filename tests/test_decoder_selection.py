import unittest

import numpy as np

from graphite_field.decoder_selection import decoder_selection_audit


class DecoderSelectionTests(unittest.TestCase):
    def test_selection_is_frozen_and_confirmation_not_reselected(self):
        y = np.zeros((2,1,1,3),dtype=np.int64)
        mask = np.ones_like(y,dtype=bool)
        mask[0,0,0,1:]=False
        a = np.ones_like(y)
        b = np.zeros_like(y)
        report = decoder_selection_audit({"b":(b, a*5),"a":(a,b)},
            (y,mask,["v1","v2"]),(y,mask,["h1","h2"]))
        self.assertEqual(report["selected"],"b")
        self.assertEqual(report["validation_scene_mae"],0)
        self.assertEqual(report["confirmation_scene_mae"],5)

    def test_tie_ids_and_integer_precision(self):
        y = np.full((2,1,1,3),2**63-2,dtype=np.int64)
        mask = np.ones_like(y,dtype=bool)
        cs = {"z":(y+1,y),"a":(y+1,y+1)}
        v=(y,mask,["a","b"]); h=(y,mask,["c","d"])
        self.assertEqual(decoder_selection_audit(cs,v,h)["selected"],"a")
        self.assertEqual(decoder_selection_audit(cs,v,h)["confirmation_scene_mae"],1)
        with self.assertRaises(ValueError):
            decoder_selection_audit(cs,v,(y,mask,["b","d"]))
