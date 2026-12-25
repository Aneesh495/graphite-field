import itertools
import unittest
import numpy as np
from graphite_field.coordinate_metrics import paired_scene_coordinate_audit


class PairedSceneSwapTests(unittest.TestCase):
    def test_replicated_coordinate_tokens_do_not_create_independent_scenes(self):
        y=np.zeros((6,1,1,3),dtype=np.int64)
        a=np.ones_like(y); b=np.zeros_like(y)
        result=paired_scene_coordinate_audit(a,b,y,np.ones_like(y,dtype=bool))
        self.assertEqual(result["scene_error_differences"],[3]*6)
        self.assertEqual(result["scene_swap"],dict(extreme=2,assignments=64,tail_fraction=2/64))
        self.assertEqual(result["independent_token_reference"]["extreme"],2)
        self.assertEqual(result["independent_token_reference"]["assignments"],2**18)

    def test_exact_oracle_padding_and_swap_symmetry(self):
        rng=np.random.default_rng(2235)
        for _ in range(24):
            a=rng.integers(0,12,(4,1,1,3)); b=rng.integers(0,12,a.shape); y=rng.integers(0,12,a.shape)
            mask=np.ones_like(a,dtype=bool);mask[0,0,0,0]=False
            c=paired_scene_coordinate_audit(a,b,y,mask)
            weights=c["scene_error_differences"]
            direct=sum(abs(sum(s*w for s,w in zip(signs,weights,strict=True)))>=abs(sum(weights))
                       for signs in itertools.product((-1,1),repeat=len(weights)))
            self.assertEqual(c["scene_swap"]["extreme"],direct)
            self.assertEqual(c["scene_swap"],paired_scene_coordinate_audit(b,a,y,mask)["scene_swap"])
        with self.assertRaises(ValueError):
            paired_scene_coordinate_audit(a[:1],b[:1],y[:1],mask[:1])
