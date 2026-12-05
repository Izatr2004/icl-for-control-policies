"""Regression for fully off-image fits from the silhouette optimizer."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from camera_recovery import RecoveryPose


class TrackerBoundsTest(unittest.TestCase):
    def test_all_impossible_refinements_recover_an_in_frame_coarse_candidate(self):
        tracker=RecoveryPose(bounded=True)
        rgb=np.ones((96,96,3),dtype=np.uint8)*255
        rgb[34:40,36:60]=[255,40,40]
        rgb[40:57,45:51]=[255,40,40]
        outside=SimpleNamespace(x=np.array([600.,-400.,0.]))
        with patch('camera_recovery.least_squares',return_value=outside):
            xy,yaw=tracker.estimate(rgb)
        self.assertTrue(np.isfinite([*xy,yaw]).all())
        self.assertTrue(((tracker.last[:2]>=0)&(tracker.last[:2]<96)).all())
        self.assertEqual(tracker.invalid_evidence_crops,3)
        self.assertEqual(tracker.first_invalid_evidence_frame,1)


if __name__=='__main__':
    unittest.main()
