import unittest
import numpy as np
from graphite_field.coordinate_metrics import coordinate_group_rmse

class IntegerPrecisionTests(unittest.TestCase):
    def test_large_adjacent_integer_coordinates(self):
        for dtype, high in [(np.int64, 2**63-1), (np.uint64, 2**64-1)]:
            p=np.array([high],dtype=dtype).reshape(1,1,1,1)
            y=np.array([high-1],dtype=dtype).reshape(p.shape)
            result=coordinate_group_rmse(p,y,np.ones(p.shape,dtype=bool))
            self.assertEqual(result["pooled_token_rmse"],1)
            self.assertEqual(result["worst_scene"]["rmse"],1)
    def test_mixed_signed_unsigned_and_padding(self):
        p=np.array([2**64-1,0],dtype=np.uint64).reshape(1,1,1,2)
        y=np.array([-1,2],dtype=np.int64).reshape(p.shape)
        result=coordinate_group_rmse(p,y,np.array([True,False]).reshape(p.shape))
        self.assertEqual(result["pooled_token_rmse"],float(2**64))
