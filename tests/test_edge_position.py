import unittest

import numpy as np
from graphslam.edge.base_edge import BaseEdge
from graphslam.pose.r2 import PoseR2
from graphslam.pose.r3 import PoseR3
from graphslam.pose.se2 import PoseSE2
from graphslam.pose.se3 import PoseSE3
from graphslam.vertex import Vertex

from chimera_fgo.graphslam.edge_position import EdgePosition


class TestEdgePosition(unittest.TestCase):
    def test_position_jacobians(self):
        cases = [
            (PoseR2([0., 2.]), PoseR2([1., 0.])),
            (PoseR3([0., 2., 1.]), PoseR3([1., 0., -1.])),
            (PoseSE2([0., 2.], 0.7), PoseSE2([1., 0.], -0.4)),
            (PoseSE3([0., 2., 1.], [0., 0.6, 0., 0.8]),
             PoseSE3([1., 0., -1.], [0., 0., 0.8, 0.6])),
        ]
        for a, b in cases:
            dim = len(a.position)
            for size in {dim, a.COMPACT_DIMENSIONALITY}:
                with self.subTest(pose=type(a).__name__, size=size):
                    vertices = [Vertex(1, a), Vertex(2, b)]
                    estimate = type(a).identity()
                    edge = EdgePosition([1, 2], np.eye(size), estimate, vertices)
                    self.assertTrue(edge.is_valid())
                    expected = np.zeros(size)
                    expected[:dim] = (estimate - (b - a)).position
                    np.testing.assert_allclose(edge.calc_error(), expected)
                    numeric = BaseEdge.calc_jacobians(edge)
                    actual = edge.calc_jacobians()
                    self.assertEqual(len(actual), 2)
                    for jac, ref in zip(actual, numeric):
                        np.testing.assert_allclose(jac, ref, atol=2e-5)

    def test_invalid_information_size(self):
        vertices = [Vertex(i, PoseSE3.identity()) for i in (1, 2)]
        edge = EdgePosition([1, 2], np.eye(4), PoseSE3.identity(), vertices)
        self.assertFalse(edge.is_valid())
