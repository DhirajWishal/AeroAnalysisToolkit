import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from source.airfoil_target import read_target, shortlist_airfoils
from source.recommend_airfoils import at_target_lift, main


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


class StagedAirfoilTargetTests(unittest.TestCase):
    def test_independent_target_scales_lift_and_reynolds_with_speed(self):
        target = Path(__file__).resolve().parents[1] / "config/skeleton-mh46-no-tail-airfoil-target.json"
        with patch("source.airfoil_target.which", return_value="xfoil"):
            settings = read_target(target)
        cruise, slow = settings.resolved["operating_cases"]
        self.assertIsNone(settings.baseline)
        self.assertEqual(settings.xfoil.cm, (-np.inf, np.inf))
        self.assertAlmostEqual(cruise["lift_N"], slow["lift_N"])
        self.assertAlmostEqual(slow["aircraft_target_CL"] / cruise["aircraft_target_CL"], (16 / 14)**2)
        first, fourth = settings.resolved["sections"][::3]
        self.assertAlmostEqual(fourth["CL"] / first["CL"], (16 / 14)**2)
        self.assertAlmostEqual(fourth["reynolds"] / first["reynolds"], 14 / 16)
        self.assertAlmostEqual(sum(s["weight"] for s in settings.resolved["sections"][:3]), .7)

    def test_shortlist_covers_drag_and_tradeoffs_without_a_reference(self):
        target = Path(__file__).resolve().parents[1] / "config/skeleton-mh46-no-tail-airfoil-target.json"
        with patch("source.airfoil_target.which", return_value="xfoil"):
            settings = read_target(target)
        settings.shortlist_size = settings.alternative_size = 1
        ranked = [
            (.009, Path("drag.dat"), 9, [{"CM": -.12, "alpha_deg": 4}]),
            (.010, Path("tradeoff.dat"), 10, [{"CM": -.04, "alpha_deg": 3}]),
            (.011, Path("moment.dat"), 11, [{"CM": +.01, "alpha_deg": 5}]),
            (.012, Path("incidence.dat"), 12, [{"CM": -.06, "alpha_deg": 2}]),
        ]
        selected = shortlist_airfoils(ranked, settings)
        self.assertCountEqual(selected, ranked)

    def test_confirms_neuralfoil_shortlist_and_baseline_with_xfoil(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("fast", "baseline", "other"):
                (root / f"{name}.dat").touch()
            target = root / "target.json"
            target.write_text(json.dumps({
                "database": ".", "baseline_airfoil": "baseline.dat",
                "flight": {"speed_m_s": 16, "altitude_m": 0, "mass_kg": 3, "reference_area_m2": .4, "n_crit": 9},
                "sections": [{"name": "Midspan", "chord_m": .2, "target_cl": .5, "weight": .04}],
                "requirements": {"thickness_pct": [10, 13], "min_section_cm_c4": 0},
                "neuralfoil": {"alpha_deg": [-6, 12], "alpha_step_deg": .5, "min_confidence": .9,
                               "moment_margin": .015, "shortlist_size": 1, "workers": 2},
                "xfoil": {"executable": "xfoil", "alpha_step_deg": .25, "half_window_deg": 1,
                          "retry_half_window_deg": 2, "workers": 2},
            }), encoding="utf-8")
            output = root / "results"

            def fake_polar(foil, angles, _re, _mach, _n_crit, xfoil):
                drag = {"fast": .009, "baseline": .011, "other": .012}[foil]
                moment = -.01 if foil == "fast" else .01
                # The baseline crossing moves outside the first XFOIL window.
                shift = 1.5 if xfoil is not None and foil == "baseline" else 0
                return dict(alpha=angles, CL=.5 + (angles - shift) / 10,
                            CD=np.full(len(angles), drag), CM=np.full(len(angles), moment))

            with (patch("source.airfoil_target.which", return_value=str(root / "xfoil")),
                  patch("source.recommend_airfoils.read_airfoil", side_effect=lambda p: (p.stem, 11)),
                  patch("source.recommend_airfoils.section_polar", side_effect=fake_polar),
                  redirect_stdout(io.StringIO())):
                self.assertEqual(main(["--target", str(target), "--output", str(output)]), 0)
            manifest = json.loads((output / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["neuralfoil"]["scanned"], 3)
            self.assertEqual(manifest["neuralfoil"]["qualified"], 3)
            self.assertEqual(manifest["xfoil"]["outcomes"], {
                "fast.dat": "pitching moment outside limits", "baseline.dat": "qualified",
            })
            self.assertEqual(manifest["winner"]["airfoil"], "baseline.dat")
            self.assertAlmostEqual(manifest["resolved"]["aircraft_target_CL"], .46907, places=4)
