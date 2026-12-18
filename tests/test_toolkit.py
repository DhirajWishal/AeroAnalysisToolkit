import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from aero_analysis_toolkit import AnalysisOptions, analyze
from examples.make_wing import write_wing


class ToolkitTests(unittest.TestCase):
    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.folder = Path(workspace.name)
        self.model = self.folder / "Reference wing (metres).stl"
        write_wing(self.model)

    def test_python_api_runs_generic_wing_and_writes_reports(self):
        output = self.folder / "Wing report.pdf"
        result = analyze(self.model, output, options=AnalysisOptions(
            stl_units="m", alpha=(-4, 0, 4), lattice_span=1, lattice_chord=4, span_elements=16, jobs=1,
        ))
        self.assertEqual(result.failure_count, 0)
        self.assertEqual(result.pdf_report, output.resolve())
        self.assertEqual(output.read_bytes()[:5], b"%PDF-")
        self.assertEqual(json.loads(result.manifest.read_text(encoding="utf-8")), result.to_dict())
        self.assertIn("planform_fit.png", result.markdown_report.read_text(encoding="utf-8"))
        with (result.output_dir / "full-airframe" / "totals.csv").open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual([float(row["alpha_deg"]) for row in rows], [-4, 0, 4])
        self.assertAlmostEqual(float(rows[1]["CL"]), 0, places=6)
        self.assertGreater(float(rows[-1]["CL"]), 0.2)

    def test_cli_batch_keeps_geometry_for_a_valid_model_when_one_fails(self):
        (self.folder / "Broken.stl").write_text("invalid", encoding="ascii")
        output = self.folder / "batch"
        process = subprocess.run([
            sys.executable, "-m", "aero_analysis_toolkit", "--model", str(self.folder),
            "--output", str(output), "--stl-units", "m", "--geometry-only", "--json",
        ], capture_output=True, text=True, check=False)
        self.assertEqual(process.returncode, 1, process.stderr)
        manifest = json.loads(process.stdout)
        self.assertEqual(manifest["status"], "completed_with_errors")
        self.assertEqual(manifest["stages"]["screening"]["failure_count"], 1)
        self.assertEqual(manifest, json.loads((output / "run.json").read_text(encoding="utf-8")))
        self.assertIn("screening/geometry.csv", manifest["tables"])
        with (output / "screening" / "geometry.csv").open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual([row["model"] for row in rows], [self.model.name])
