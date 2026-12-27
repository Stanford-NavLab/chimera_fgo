# Copyright (c) 2020 Jeff Irion and contributors

"""Position-only constraints between two GraphSLAM vertices."""

import numpy as np

from graphslam.edge.base_edge import BaseEdge
from graphslam.edge.edge_odometry import EdgeOdometry


class EdgePosition(BaseEdge):
    """Constrain the position rows of a relative-pose error.

    The information matrix can be position-sized or use the full compact
    pose size, as in PoseGraph.add_factor. The extra rows of the residual
    and both Jacobians in the latter case are zero.
    """

    def is_valid(self):
        if not self._is_valid() or len(self.vertices) != 2:
            return False
        pose = self.vertices[0].pose
        if not isinstance(self.vertices[1].pose, type(pose)) or not isinstance(self.estimate, type(pose)):
            return False
        sizes = (len(pose.position), pose.COMPACT_DIMENSIONALITY)
        return any(self.information.shape == (n, n) for n in sizes)

    def _position_rows(self, values):
        """Apply the same position projection to the error and its derivatives."""
        dim = len(self.estimate.position)
        if self.information.shape[0] == dim:
            return values[:dim]
        result = np.zeros_like(values)
        result[:dim] = values[:dim]
        return result

    def _odometry(self):
        return EdgeOdometry(self.vertex_ids, self.information, self.estimate, self.vertices)

    def calc_error(self):
        return self._position_rows(self._odometry().calc_error())

    def calc_jacobians(self):
        # Include both the relative transform and the vertices' local pose updates.
        return [self._position_rows(j) for j in self._odometry().calc_jacobians()]
