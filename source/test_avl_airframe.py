"""Checks for section polar corrections and AVL's force conventions."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import aerosandbox as asb
import numpy as np
from shapely.geometry import box

from .avl_airframe import (PlanformFit, attached_polar, calibrate_section, profile_drag, profile_polars,
                           qualify_planform_fits, run_grid, write_airframe)
from .screening import ROOT


class PlanformQualificationTest(unittest.TestCase):
    def test_ultra_fine_requires_strictly_less_than_half_percent_difference(self):
        reference = box(0, 0, 100, 1)
        fits = {grid: PlanformFit((), np.empty((0, 3)), box(0, 0, end, 1)) for grid, end in (
            ("coarse", 92), ("medium", 96), ("fine", 99.2), ("ultra-fine", 99.5),
        )}
        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            with self.assertRaisesRegex(ValueError, r"ultra-fine.*0\.5000%"):
                qualify_planform_fits(folder, reference, fits)
            self.assertIn("ultra-fine,0.5,0.5,False", (folder / "planform_fits.csv").read_text())
            fits["ultra-fine"] = PlanformFit((), np.empty((0, 3)), box(0, 0, 99.6, 1))
            result = qualify_planform_fits(folder, reference, fits)
        self.assertEqual(tuple(result), ("coarse", "medium", "fine", "ultra-fine"))
        self.assertAlmostEqual(result["ultra-fine"], 0.4)


def polar_rows(solver, angles):
    return [dict(solver=solver, alpha_deg=alpha, CL=0.08 * (alpha + 0.5), CD=0.01 + 0.001 * alpha**2,
                 Cm=-0.03, confidence=0.95) for alpha in angles]


class SectionPolarTest(unittest.TestCase):
    def test_unconverged_angle_splits_attached_branch(self):
        angles = np.arange(-4, 4.25, 0.25)
        self.assertIsNotNone(attached_polar(polar_rows("XFOIL", angles), "XFOIL"))
        self.assertIsNone(attached_polar(polar_rows("XFOIL", angles[angles != -0.5]), "XFOIL"))

    def test_drag_uses_xfoil_then_neuralfoil_within_polar_coverage(self):
        station = asb.WingXSec(xyz_le=[0, 0.5, 0], airfoil=asb.Airfoil("naca0012"))
        xfoil = attached_polar(polar_rows("XFOIL", np.arange(-2, 2.25, 0.25)), "XFOIL")
        neuralfoil = attached_polar(polar_rows("NeuralFoil", np.arange(-4, 4.25, 0.25)), "NeuralFoil")
        polar = calibrate_section(station, "XFOIL", xfoil, 0)
        polar.neuralfoil_backup = neuralfoil
        profiles = {"Wing": {0: polar}}
        strip = {"Yle": 0.5, "cl": 0.12, "Chord": 1, "Area": 1}
        cd, confidence, fraction = profile_drag([("Wing", strip)], profiles, 0, 1)
        self.assertAlmostEqual(cd, 0.011)
        self.assertIsNone(confidence)
        self.assertEqual(fraction, 1)
        strip["cl"] = 0.28
        cd, confidence, fraction = profile_drag([("Wing", strip)], profiles, 0, 1)
        self.assertAlmostEqual(cd, 0.019)
        self.assertAlmostEqual(confidence, 0.95)
        self.assertEqual(fraction, 0)
        strip["cl"] = 0.75
        self.assertEqual(profile_drag([("Wing", strip)], profiles, 0, 1), (None, None, None))

    def test_retries_xfoil_before_using_neuralfoil_calibration(self):
        station = asb.WingXSec(xyz_le=[0, 0, 0], airfoil=asb.Airfoil("naca0012"))
        wing = asb.Wing(name="Wing", xsecs=[station])
        angles = np.arange(-4, 4.25, 0.25)
        neuralfoil = [dict(**row, reynolds=2e5) for row in polar_rows("NeuralFoil", angles)]
        xfoil = polar_rows("XFOIL", angles)
        with (TemporaryDirectory() as temporary,
              patch("source.avl_airframe.airfoil_sweep", return_value=(neuralfoil, "skipped")) as neuralfoil_run,
              patch("source.avl_airframe.xfoil_sweep", side_effect=[([], "failed"), (xfoil, "converged")]) as xfoil_run):
            profiles, _, calibration = profile_polars([wing], {"n_crit": 9}, Path(temporary), "xfoil", 0, 1)
        self.assertEqual(neuralfoil_run.call_args.kwargs["neuralfoil_model"], "xxxlarge")
        self.assertEqual([call.kwargs["xfoil_panels"] for call in xfoil_run.call_args_list], [494, 279])
        self.assertEqual(profiles["Wing"][0].solver, "XFOIL")
        self.assertEqual(calibration[0]["xfoil_panels"], 279)


@unittest.skipUnless((ROOT / ".tools/avl/avl352.exe").is_file(), "MIT AVL Windows executable is unavailable")
class AVLIntegrationTest(unittest.TestCase):
    def test_section_calibration_changes_lift_slope_and_zero_lift_moment(self):
        foil = asb.Airfoil("naca0012").repanel(n_points_per_side=150)
        stations = [asb.WingXSec(xyz_le=[0, y, 0], chord=0.2, airfoil=foil) for y in (0, 1)]
        wing = asb.Wing(name="Wing", symmetric=True, xsecs=stations)
        polar = attached_polar(polar_rows("XFOIL", np.arange(-4, 4.25, 0.25)), "XFOIL")
        sections = {"Wing": {index: calibrate_section(station, "XFOIL", polar, 0)
                             for index, station in enumerate(stations)}}
        refs = dict(area_m2=0.4, mac_m=0.2, span_m=2, moment_xyz_m=[0.05, 0, 0])
        body = np.array([[0.4, 0, 0], [0.5, 0, 0.001], [0.6, 0, 0]])
        exe = ROOT / ".tools/avl/avl352.exe"
        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            model = write_airframe(folder, "fine", [wing], body, refs, 0, None)
            baseline = run_grid(exe, folder, model, "baseline", (0, 4), 0, False)
            model = write_airframe(folder, "fine", [wing], body, refs, 0, None, sections)
            calibrated = run_grid(exe, folder, model, "calibrated", (0, 4), 0, False)
        baseline_slope = baseline[1][1]["CLtot"] - baseline[0][1]["CLtot"]
        calibrated_slope = calibrated[1][1]["CLtot"] - calibrated[0][1]["CLtot"]
        self.assertLess(calibrated_slope, 0.90 * baseline_slope)
        self.assertLess(abs(calibrated[-1][1]["Alpha"] + 0.5), abs(baseline[-1][1]["Alpha"] + 0.5))
        self.assertAlmostEqual(calibrated[-1][1]["Cmtot"], -0.03, delta=0.01)

    def test_lift_and_induced_drag(self):
        span, area = 2.0, 0.5
        root_chord = 4 * area / (np.pi * span)
        y = np.linspace(0, span / 2, 33)
        chord = root_chord * np.sqrt(np.maximum(1e-4, 1 - (y / (span / 2)) ** 2))
        lines = ["Elliptical reference wing", "0", "0 0 0", f"{area} {area / span} {span}", "0 0 0", "0",
                 "SURFACE", "Wing", "8 1 60 1", "YDUPLICATE", "0"]
        for station, local_chord in zip(y, chord):
            lines.extend(["SECTION", f"{(root_chord-local_chord) / 4:.9g} {station:.9g} 0 {local_chord:.9g} 0"])
        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            model = folder / "elliptical.avl"
            model.write_text("\n".join(lines) + "\n", encoding="ascii")
            cases = run_grid(ROOT / ".tools/avl/avl352.exe", folder, model, "benchmark", (2, 4, 6), 0.446, False)
        coefficients = [totals for name, totals, _ in cases if name != "cruise"]
        cl_slope = (coefficients[-1]["CLtot"] - coefficients[0]["CLtot"]) / np.radians(4)
        aspect = span**2 / area
        self.assertAlmostEqual(cl_slope / (2 * np.pi * aspect / (aspect + 2)), 1, delta=0.08)
        for totals in coefficients:
            expected_induced = totals["CLtot"] ** 2 / (np.pi * aspect)
            self.assertAlmostEqual(totals["CDff"] / expected_induced, 1, delta=0.02)
        self.assertAlmostEqual(cases[-1][1]["CLtot"], 0.446, places=4)
