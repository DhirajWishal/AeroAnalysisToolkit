import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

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
        report = result.markdown_report.read_text(encoding="utf-8")
        self.assertTrue(report.startswith(f"# {self.model.stem} Analysis\n\n## Summary\n\n| Field | Value |"))
        self.assertIn("| Airspeed | 16 m/s |", report.split("\n\n")[2])
        self.assertIn("| AeroAnalysisToolkit | Ran the vortex-ring lattice", report)
        self.assertIn("planform_fit.png", report)
        with (result.output_dir / "full-airframe" / "totals.csv").open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual([float(row["alpha_deg"]) for row in rows], [-4, 0, 4])
        self.assertAlmostEqual(float(rows[1]["CL"]), 0, places=6)
        self.assertGreater(float(rows[-1]["CL"]), 0.2)
        self.assertEqual(result.to_dict()["reports"]["html"], str(result.html_report))
        self.assertTrue(result.html_report.is_file())
        with ZipFile(result.archive) as archive:
            self.assertIsNone(archive.testzip())
            self.assertIn("index.html", archive.namelist())
            self.assertIn("viewer/scene.js", archive.namelist())
            self.assertTrue(archive.read(f"viewer/documents/{output.name}").startswith(b"%PDF-"))
            self.assertEqual(archive.read(f"viewer/inputs/01/{self.model.name}"), self.model.read_bytes())
            run = json.loads(archive.read("viewer/run.js").decode().split("=", 1)[1].strip().removesuffix(";"))
            full = next(group for group in run["groups"] if group["stage"] == "Full-airframe solver")
            self.assertEqual({layer["label"] for layer in full["layers"]},
                             {"CAD surface", "vortex ring lattice", "thin airfoil strips", "refined lattice"})
            self.assertTrue(full["sections"][0]["xy"])
            table = next(file for file in run["files"] if file["name"] == "full-airframe/totals.csv")
            payload = archive.read(f"viewer/data/{table['data']}.js")
            data = json.loads(payload.decode().split("=", 1)[1].strip().removesuffix(";"))
            column = data["headers"].index("alpha_deg")
            self.assertEqual([row[column] for row in data["rows"]], [row["alpha_deg"] for row in rows])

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
        report = (output / "REPORT.md").read_text(encoding="utf-8")
        self.assertTrue(report.startswith("# Batch Analysis\n\n## Summary\n\n| Field | Value |"))
        summary = report.split("\n\n")[2]
        self.assertIn(f"| Model | {self.model.name} |", summary)
        self.assertIn("| Model | Broken.stl |", summary)
        self.assertIn("| Geometry | Unavailable |", summary)

    def test_avl_analysis_and_saved_run_share_the_table_first_report(self):
        def solve(model, folder, config, args):
            folder.mkdir()
            (folder / "references.json").write_text(json.dumps({"span_m": 1.5, "area_m2": 0.3}), encoding="utf-8")
            (folder / "cruise_sensitivity.csv").write_text(
                "grid,case,alpha_deg,CL,Cm,lift_N,drag_est_N,CD_est,LD_est\n"
                "fine,cruise,2,0.45,-0.04,29.42,1.5,0.022945,19.61\n",
                encoding="utf-8",
            )
            (folder / "polar.csv").write_text(
                "case,alpha_deg,CL,Cm,lift_N,CD_induced,drag_est_N,LD_est\n"
                "alpha-00,0,0.2,-0.03,10,0.01,1.1,9.09\n"
                "alpha-01,8,0.8,-0.06,40,0.04,,\n",
                encoding="utf-8",
            )
            (folder / "fine").mkdir()
            (folder / "fine" / "solver.log").write_text("Athena Vortex Lattice Program Version 3.52\n", encoding="ascii")
            (folder / "section_calibration.csv").write_text(
                "surface,station,solver,reynolds\nMain wing,1,XFOIL,230000\nMain wing,2,NeuralFoil,190000\n",
                encoding="utf-8",
            )
            (folder / "section_polars.csv").write_text("station,alpha_deg,CL\n1,0,0.35\n", encoding="utf-8")

        out = self.folder / "avl run"
        options = AnalysisOptions(airframe_solver="avl", config={"avl_cad_fits": {self.model.stem: {}}})
        with patch("source.avl_airframe.analyze", side_effect=solve) as solver:
            result = analyze(self.model, out, options=options)
        solver.assert_called_once()
        self.assertEqual(result.failure_count, 0)
        csv_path = next(out.glob("avl/*/polar.csv"))
        original = csv_path.read_bytes()
        initial_summary = result.markdown_report.read_text(encoding="utf-8").split("\n\n")[2]

        for replay in (False, True):
            if replay:
                result.markdown_report.write_text("Stale report", encoding="utf-8")
                process = subprocess.run([sys.executable, "-m", "source", "--report-from", str(out)],
                                         capture_output=True, text=True, check=False)
                self.assertEqual(process.returncode, 0, process.stderr)
            report = result.markdown_report.read_text(encoding="utf-8")
            self.assertTrue(report.startswith(f"# {self.model.stem} Analysis\n\n## Summary\n\n| Field | Value |"))
            summary = report.split("\n\n")[2]
            self.assertEqual(summary, initial_summary)
            fields = [line.split("|")[1].strip() for line in summary.splitlines()[2:]]
            self.assertEqual(fields, ["Model", "Analysis date and time", "Airspeed", "Altitude", "Assumed mass",
                                      "Geometry", "Required angle of attack", "Lift (N)", "Cl", "Estimated drag (N)",
                                      "Cd", "Cl / Cd", "Cm"])
            self.assertRegex(summary, r"\| Analysis date and time \| \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} UTC \|")
            self.assertIn("| Cl | 0.45000 |\n| Estimated drag (N) | 1.500 |\n| Cd | 0.022945 |\n| Cl / Cd | 19.61 |", summary)
            tools = report.split("## Analysis tools\n\n")[1].split("\n\n")[0]
            self.assertIn("| MIT AVL 3.52 | Solved the angle sweep", tools)
            self.assertIn("| XFOIL | Computed viscous section polars", tools)
            self.assertIn("| NeuralFoil | Computed section polars", tools)
            self.assertNotIn("| FreeCAD |", tools)
            appendix = report.split("## Appendix\n\n")[1]
            self.assertIn("| 8 | 0.80000 | -0.06000 | 40.00 | 0.040000 | — | — |", appendix)
            self.assertIn("| Main wing / XFOIL | 1 | 230,000 |", appendix)
            self.assertNotIn("](avl/", appendix)
            self.assertEqual(csv_path.read_bytes(), original)
            pdf = result.pdf_report.read_bytes()
            self.assertEqual(pdf[:5], b"%PDF-")
            self.assertIn(b"/EmbeddedFiles", pdf)
            self.assertIn(b"(section_polars.csv)", pdf)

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
