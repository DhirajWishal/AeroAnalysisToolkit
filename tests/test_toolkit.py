import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import shapely
import trimesh

from source import AnalysisOptions, analyze, analyze_request
from source.geometry import load_mesh
from source.step_mesh_quality import MESH_LEVELS, compare_projections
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
            sys.executable, "-m", "source", "--model", str(self.folder),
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

    def test_python_request_accepts_inline_config_and_relative_paths(self):
        config = {"stl_units": "m", "speed_m_s": 19, "wing_fit": {"minimum_chord_m": 0.1},
                  "airfoil_folder": "airfoil-database"}
        request = {"models": [self.model.name], "output": "python-json",
                   "options": {"geometry_only": True, "config": config}}
        result = analyze_request(request, base_dir=self.folder)
        self.assertEqual(result.failure_count, 0)
        self.assertEqual(result.output_dir, self.folder.resolve() / "python-json")
        settings = json.loads((result.output_dir / "settings_used.json").read_text(encoding="utf-8"))
        self.assertEqual(settings["speed_m_s"], 19)
        self.assertEqual(settings["airfoil_folder"], str(self.folder.resolve() / "airfoil-database"))
        self.assertEqual(config["wing_fit"], {"minimum_chord_m": 0.1})

    def test_cli_request_file_uses_its_own_directory(self):
        config = self.folder / "settings.json"
        config.write_text(json.dumps({"stl_units": "m", "speed_m_s": 21}), encoding="utf-8")
        request = {"models": self.model.name, "output": "file-json",
                   "options": {"geometry_only": True, "config": config.name}}
        request_path = self.folder / "request.json"
        request_path.write_text(json.dumps(request), encoding="utf-8-sig")
        process = subprocess.run([sys.executable, "-m", "source", "--request", str(request_path)],
                                 capture_output=True, text=True, check=False)
        self.assertEqual(process.returncode, 0, process.stderr)
        manifest = json.loads(process.stdout)
        self.assertEqual(manifest["models"][0]["path"], str(self.model.resolve()))
        self.assertEqual(Path(manifest["output_dir"]), self.folder.resolve() / "file-json")
        self.assertEqual(json.loads(Path(manifest["settings"]).read_text(encoding="utf-8"))["speed_m_s"], 21)

    def test_cli_request_accepts_stdin_and_reports_invalid_json_options(self):
        request = {"models": str(self.model), "output": str(self.folder / "stdin-json"),
                   "options": {"geometry_only": True, "stl_units": "m"}}
        command = [sys.executable, "-m", "source", "--request", "-"]
        process = subprocess.run(command, input=json.dumps(request), capture_output=True, text=True, check=False)
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual(json.loads(process.stdout)["status"], "completed")
        request["options"]["geometry_only"] = "false"
        process = subprocess.run(command, input=json.dumps(request), capture_output=True, text=True, check=False)
        self.assertEqual(process.returncode, 2, process.stderr)
        error = json.loads(process.stdout)
        self.assertEqual(error["status"], "error")
        self.assertIn("options.geometry_only", error["error"])

    def test_step_mesh_limits_reject_exact_boundary_in_each_view(self):
        reference = shapely.box(0, 0, 100, 1)
        for level, limit in MESH_LEVELS.items():
            shorter = shapely.box(0, 0, 100 - limit, 1)
            with self.subTest(level=level):
                measured = list(compare_projections(
                    {"top": reference, "side": reference}, {"top": reference, "side": shorter}, limit,
                ))
                self.assertEqual([row["passed"] for row in measured], [True, False])

    def test_step_mesh_gate_supplies_selected_mesh_and_blocks_failed_analysis(self):
        model = self.folder / "Assembly.step"
        model.touch()
        thickness = [950, 970, 980, 995, 1000, 1000, None, 1000]

        def tessellate(source, requests, freecad, metadata):
            for request in requests:
                path = Path(request["path"])
                if (height := thickness[int(path.stem)]) is not None:
                    trimesh.creation.box(extents=(1000, 1000, height)).export(path)
            return 1000.0

        def downstream(models, config, out, options, project):
            self.assertAlmostEqual(load_mesh(model, config).extents[2], 0.95)
            return [], [], {"analysis": 0}

        options = AnalysisOptions(config={"freecad_python": sys.executable}, mesh_level="coarse")
        with patch("source.step_mesh_quality.tessellate_probes", side_effect=tessellate):
            with patch("source.api.run_stages", side_effect=downstream) as run:
                result = analyze(model, self.folder / "accepted", options=options)
                self.assertEqual(result.stage_failures, {"step-mesh": 0, "analysis": 0})
                run.assert_called_once()
                with (result.output_dir / "step-mesh" / "mesh_acceptance.csv").open(newline="", encoding="utf-8") as stream:
                    rows = [row for row in csv.DictReader(stream) if row["view"] == "side"]
                self.assertEqual([row["tier"] for row in rows], ["coarse", "medium", "fine"])
                for row, expected in zip(rows, (5.0, 3.0, 0.5), strict=True):
                    self.assertAlmostEqual(float(row["difference_pct"]), expected)
                self.assertLess(float(rows[2]["deflection_mm"]), float(rows[1]["deflection_mm"]))
            thickness[:] = [980, 1000] * 6
            with patch("source.api.run_stages") as run:
                result = analyze(model, self.folder / "rejected", options=options)
                self.assertEqual(result.stage_failures, {"step-mesh": 1})
                run.assert_not_called()
        self.assertIn("No converged reference", result.markdown_report.read_text(encoding="utf-8"))
