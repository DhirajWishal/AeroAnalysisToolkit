import unittest

import numpy as np

from source.recommend_airfoils import at_target_lift


class LiftBracketTests(unittest.TestCase):
    def setUp(self):
        self.angles = np.arange(4, dtype=float)
        self.polar = dict(alpha=self.angles, CL=[0.2, 0.4, 0.6, 0.4],
                          CD=[0.01, 0.01, 0.02, 0.03], CM=[-0.05] * 4,
                          analysis_confidence=[0.9, 0.95, 0.85, 0.9])

    def test_uses_first_rising_lift_bracket(self):
        result = at_target_lift(self.polar, self.angles, 0.5, 0.8)
        self.assertAlmostEqual(result["alpha_deg"], 1.5)
        self.assertAlmostEqual(result["CD"], 0.015)
        self.assertEqual(result["confidence"], 0.85)

    def test_cannot_bridge_low_confidence_or_unconverged_samples(self):
        self.assertIsNone(at_target_lift(self.polar, self.angles, 0.5, 0.9))
        # The XFOIL polar omits the unconverged sample at one degree.
        xfoil = {key: np.asarray(self.polar[key])[[0, 2, 3]] for key in ("alpha", "CL", "CD", "CM")}
        self.assertIsNone(at_target_lift(xfoil, self.angles, 0.5, 0.8))
