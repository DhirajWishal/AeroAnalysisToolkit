"""Analytic sanity checks for the full-airframe lattice and force binning."""

import unittest

import aerosandbox as asb
import numpy as np

from .full_airframe import band_loads
from .vortex_ring import RingLattice


class VortexRingTests(unittest.TestCase):
    def test_symmetric_rectangular_wing(self):
        chord, span, speed, density = 0.2, 1.5, 16, 1.225
        foil = asb.Airfoil("naca0008")
        wing = asb.Wing(symmetric=True, xsecs=[
            asb.WingXSec(xyz_le=[0, y, 0], chord=chord, airfoil=foil)
            for y in np.linspace(0, span / 2, 14)
        ])
        lattice = RingLattice.build([wing], 2, 4, span)
        alpha = np.radians(4)
        reference_force = 0.5 * density * speed**2 * chord * span
        loads, drag = lattice.forces(speed, alpha, density)
        lift_axis = np.array([-np.sin(alpha), 0, np.cos(alpha)])
        cl = loads.sum(axis=0) @ lift_axis / reference_force
        aspect_ratio = span / chord
        slope = 2 * np.pi / (1 + 2 / aspect_ratio)
        self.assertAlmostEqual(cl, slope * alpha, delta=0.05)
        self.assertAlmostEqual(drag / reference_force, cl**2 / (np.pi * aspect_ratio), delta=0.001)

        negative_loads, negative_drag = lattice.forces(speed, -alpha, density)
        self.assertAlmostEqual(negative_loads[:, 2].sum(), -loads[:, 2].sum())
        self.assertAlmostEqual(negative_drag, drag)
        zero_loads, zero_drag = lattice.forces(speed, 0, density)
        self.assertAlmostEqual(zero_loads[:, 2].sum(), 0)
        self.assertAlmostEqual(zero_drag, 0)

    def test_thin_airfoil_camber_produces_lift_at_zero_incidence(self):
        coordinates = asb.Airfoil("naca0008").coordinates.copy()
        x = coordinates[:, 0]
        coordinates[:, 1] += 0.12 * x * (1 - x)
        foil = asb.Airfoil(coordinates=coordinates)
        wing = asb.Wing(symmetric=True, xsecs=[
            asb.WingXSec(xyz_le=[0, y, 0], chord=0.2, airfoil=foil)
            for y in np.linspace(0, 0.75, 10)
        ])
        lattice = RingLattice.build([wing], 2, 1, 1.5, strip_theory=True)
        loads, drag = lattice.forces(16, 0, 1.225)
        self.assertGreater(loads[:, 2].sum(), 0)
        self.assertGreater(drag, 0)

    def test_crossing_triangle_load_is_partitioned_by_area(self):
        triangles = np.array([[[0, 0, 0], [1, 0, 0], [0, 2, 0]]])
        edges, loads = band_loads(triangles, np.array([[0, 0, 4]]), 2)
        np.testing.assert_allclose(edges, [0, 1, 2])
        np.testing.assert_allclose(loads[:, 2], [3, 1])


if __name__ == "__main__":
    unittest.main()
