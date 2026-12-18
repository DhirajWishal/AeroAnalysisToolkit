"""Integration check for AVL's lift and induced-drag conventions."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .avl_airframe import run_grid
from .screening import ROOT


@unittest.skipUnless((ROOT / ".tools/avl/avl352.exe").is_file(), "MIT AVL Windows executable is unavailable")
class EllipticalWingTest(unittest.TestCase):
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
