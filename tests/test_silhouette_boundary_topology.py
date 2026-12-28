"""Actual decoder contour geometry on the ambiguous digital-grid vertex."""
import importlib.util
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional learning dependencies not installed")
class SilhouetteBoundaryTopologyTests(unittest.TestCase):
    def test_corner_touching_components_do_not_become_one_figure_eight(self):
        from graphite_field.net import MASK, silhouette_boundary

        for cells in (((3, 4), (4, 3)), ((3, 3), (4, 4))):
            mask = np.zeros((MASK, MASK))
            for y, x in cells:
                mask[y, x] = 1
            points = silhouette_boundary(mask)
            self.assertEqual(len(points), 4, "two diagonally touching pixels are separate four-connected loops")
            xs, ys = zip(*points)
            self.assertLessEqual(max(xs)-min(xs), 1 / MASK)
            self.assertLessEqual(max(ys)-min(ys), 1 / MASK)

    def test_edge_connected_shape_and_hole_keep_external_loop(self):
        from graphite_field.net import MASK, silhouette_boundary

        mask = np.zeros((MASK, MASK))
        mask[5:8, 5:8] = 1
        mask[6, 6] = 0
        self.assertEqual(len(silhouette_boundary(mask)), 12)
        mask.fill(0)
        mask[5:7, 5:7] = 1
        self.assertEqual(len(silhouette_boundary(mask)), 8)
        self.assertEqual(silhouette_boundary(np.zeros((MASK, MASK))), [])
