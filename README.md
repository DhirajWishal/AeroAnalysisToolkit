# AeroAnalysisToolkit

AeroAnalysisToolkit analyzes aircraft geometry from STEP or STL. Use the command line for batch runs and reports, or call the Python API to drive the same workflow. The built-in aerodynamic solver estimates lift, pitching moment, induced drag, skin friction, and spanwise loading for symmetric lifting geometries.

## Quick start

Install in a Python 3.12 virtual environment from the repository root.

```sh
python -m pip install .
python examples/make_wing.py results/wing.stl
aero-analysis --model results/wing.stl --stl-units m --speed 16 --mass 2 --output results/wing
```

The example is a 1.5 m span rectangular NACA 0012 wing. The command writes PDF and Markdown reports, CAD and solver plots, CSV tables, resolved settings, and an offline results explorer. Use `python -m source` wherever the console script is unavailable.

## Explore and share a run

Open `index.html` in the output directory to explore the results. To share a run, send `results.zip`. Extract the archive and open the extracted `index.html` directly in a browser. The bundle includes the original input files, generated data, reports, and viewer assets. It works without a server or internet connection. For an explicit `.pdf` or `.md` output, look for the browser entry point and ZIP in the sibling `<stem>-files/` directory.

- **Geometry** lets you choose a model and analysis stage, toggle the available CAD, mesh, lattice and wake layers, and switch between surfaces and wireframes. The section inspector shows measured or fitted profiles when saved, and can slice a visible mesh at a chosen X, Y, or Z coordinate. Geometry is displayed in metres. The AVL grids show the lifting-surface panel layout from the saved solver inputs.
- **Data tables** lets you search and sort the complete CSV results, plot numeric columns, and open any row to see its full values.
- **Report** renders the analysis with its figures. **Files** provides the original data, input geometry, settings, solver files, and logs for download.

## Recommend airfoils

Supply the section Reynolds number and target section lift coefficient for each design point. Compute Reynolds number as `speed × local chord / kinematic viscosity`. Use the local lift target from the wing loading when available. The example weights the first point three times as heavily as the second and limits thickness and quarter-chord pitching moment.

```sh
python -m source.recommend_airfoils --point 250000 0.50 --point 120000 0.80 --weights 3 1 --thickness 9 14 --cm -0.10 0.02 --csv results/airfoil-ranking.csv
```

After installation, use `aero-recommend-airfoils` with the same arguments. The first ranked airfoil has the lowest weighted mean section drag coefficient among candidates that meet every constraint. The solver interpolates each target on the first rising lift bracket with two adjacent valid samples. The terminal shows the top ranks and the reasons candidates were excluded. The optional CSV path must be new and receives one row per qualifying airfoil and operating point, including incidence, drag, pitching moment, and NeuralFoil confidence when available. Exit status `1` means no candidate qualified.

The default solver is NeuralFoil. Use `--alpha MIN MAX`, `--alpha-step`, `--mach`, and `--n-crit` to set shared sweep and flow parameters. Use `--min-confidence` to set the NeuralFoil confidence threshold for both samples in a bracket. For an XFOIL check, use `--solver xfoil` and provide the executable via `--xfoil`, `AERO_XFOIL`, or `PATH`. Repeat `--pattern` to screen specific files. Both solvers evaluate two-dimensional sections. Wing loading, trim, and stall still require separate analysis.

```sh
python -m source.recommend_airfoils --point 250000 0.50 --solver xfoil --xfoil .tools/xfoil/xfoil.exe --pattern sd7037.dat --pattern e387.dat --alpha 0 4
```

The checkout includes the coordinates under `data/airfoils/coord_seligFmt`. To refresh the library, extract the [UIUC Selig-format ZIP](https://m-selig.ae.illinois.edu/ads/archives/coord_seligFmt.zip) under `data/airfoils`. Use `--database` or `AERO_AIRFOIL_FOLDER` for another directory, including when running an installed wheel outside the checkout. [UIUC Airfoil Coordinates Database](https://m-selig.ae.illinois.edu/ads/coord_database.html)

For a reproducible two-stage screen, use a JSON target such as the [Skeleton MH46 no-tail target](config/skeleton-mh46-no-tail-airfoil-target.json).

```sh
python -m source.recommend_airfoils --target config/skeleton-mh46-no-tail-airfoil-target.json --output results/skeleton-airfoil-target
```

The target defines flight conditions, wing bands and drag weights. With `operating_cases`, the script estimates each band’s lift by integrating an elliptical span load sized to the specified aircraft weight and load factor. It computes each band’s Reynolds number from speed, altitude and chord. A single-condition target can instead specify local `target_cl` values directly. Database and executable paths resolve relative to the target.

NeuralFoil screens the entire database, and XFOIL confirms lift and drag around the NeuralFoil lift crossings. Candidates qualify by meeting every operating point. Thickness and pitching-moment cutoffs are optional. The shortlist can include additional profiles with lower incidence or smaller quarter-chord moments, alongside the leaders by weighted drag. The Skeleton target omits a reference airfoil and weights cruise drag at 70% and slow-flight drag at 30%.

Set each solver’s `workers` to control its parallelism. The new output directory receives `neuralfoil.csv`, `xfoil.csv`, and `run.json` with per-case results, ranking and rejection reasons.

## Analyze your models

- Pass `--model` more than once or point it at a directory to analyze supported files recursively. Inputs in a run share axes, STL units, and flight conditions.
- Set `--forward` to the CAD axis pointing toward the nose and `--up` to the vertical axis. Defaults are `-x` and `+z`. Use the equals form for negative axes, such as `--forward=-y`. Body coordinates are X aft, Y spanwise, and Z up.
- STL coordinates default to millimetres. Set `--stl-units` to `mm`, `cm`, `m`, `in`, or `ft`. The FreeCAD reader respects STEP's declared units. Configure the Python executable that can import FreeCAD before running STEP analyses.
- The default flight conditions are 16 m/s, sea level, and 3 kg reference mass. Use `--speed`, `--altitude`, `--mass`, and `--alpha` to set the test conditions. The sweep needs three or more strictly increasing angles in degrees.
- Choose a new or empty output directory. An explicit `.pdf` or `.md` path names that report and puts supporting files in a sibling `<stem>-files/` directory. Each run produces both report formats.

Reports open with `<model name> Analysis` and a two-column **Summary** table. It records analysis time in UTC, flight conditions, geometry, and results at the reference lift when available. Batch reports use `Batch Analysis` and repeat the summary fields for each model. The tools table explains how each tool was used. PDFs use black and white for text, links, and tables. Charts retain their colors.

AVL reports include supporting result and geometry tables in an appendix. The PDF also carries the original datasets, including full section polars and strip loads when available, in its attachment panel.

For STEP inputs, `--mesh-level coarse|medium|fine` verifies all three tessellations before using the selected mesh for CAD-based analysis. The toolkit scales the first trial to the STEP bounding dimensions and progressively tightens linear and angular deflection. The reference must change by less than 0.1% in both top and side views over two successive valid refinements. The toolkit then selects the first suitably ordered meshes that fall below 10%, 5%, and 1% projected-area difference, respectively, in both views. The selected deflections and measured differences appear in `step-mesh/mesh_acceptance.csv`. If the search cannot qualify all three levels, analysis stops. Use `--check-meshes-only` to run only this search.

```sh
python analysis.py --model models/Skeleton-1500-Gimbal.step --forward=-y --up=z --check-meshes-only --output results/gimbal-mesh-check
```

| Workflow | Use it for |
| --- | --- |
| `--geometry-only` | Dimensions, projected areas by angle, and mesh diagnostics for STEP or STL. |
| Default vortex-ring lattice | A symmetric reconstruction from the dominant closed wing contours. Use `--minimum-chord` and `--wing-aft-limit` in metres to constrain the fit. |
| `--geometry-fit bwb` | Blended aircraft whose forward contours include the centerbody. This fit also checks for tip endplates. |
| `--tail auto` or `--tail vtail` | Try or require an exposed V-tail fit. Supply model-specific `tail_fit` limits when needed. The default fits the main lifting surface only. |
| `--analysis-scope lifting-surfaces` | Section polars, tip-twist comparisons, and coupled wing and optional V-tail loading. `--wing-baseline` adds these calculations to the full-airframe report. |
| `--vsp-project aircraft.vsp3` | Native OpenVSP geometry and VSPAERO panel analysis, with a STEP or STL file as the CAD reference. Match the native model to the reference axes, origin, and scale. |
| `--vspaero` | Direct panel analysis of a STEP exterior. Supply signed CAD wake-edge lists for each model in `vspaero_cad_wakes`. |
| `--airframe-solver avl` | CAD-derived AVL analysis for the wing, V-tail, endplates, and equivalent-area fuselage layout. Supply a model fit in `avl_cad_fits`. |

The aerodynamic models assume attached flow. The built-in lattice mirrors the fitted sections and uses a straight wake. Its drag estimate combines induced drag and smooth-surface skin friction. Stall, separated flow, base drag, and propulsion require other methods. The built-in equal-lift result is untrimmed. Review the fitted sections, planform overlay, and lattice resolution check before comparing airframes.

## Use from an agent or Python

Submit a complete run as a JSON object. `models` accepts a path or an array of paths. `options` uses the field names from `AnalysisOptions`, and `options.config` accepts either an inline settings object or a configuration file path.

```json
{
  "models": ["results/wing.stl"],
  "output": "results/wing-agent",
  "options": {
    "stl_units": "m",
    "alpha": [-4, 0, 4, 8],
    "config": {"speed_m_s": 16, "mass_kg": 2}
  }
}
```

```sh
aero-analysis --request run-request.json
cat run-request.json | aero-analysis --request -
```

Relative paths resolve from the request file's directory, or from the working directory when reading stdin. Tool paths in a separate config file resolve from that file's directory. From Python, pass a decoded object to `source.analyze_request(request)` and set `base_dir` if the paths should resolve from another directory.

With `--request`, or with regular flags and `--json`, stdout contains the same versioned JSON object as `run.json`. Progress goes to stderr. Exit code **0** means all requested stages completed, **1** means a stage reported failures and available results were retained, and **2** means the command could not complete the run. Check `status` and `stages` before consuming results. The `tables` array lists available CSV paths relative to `output_dir`. Report, settings, and archive paths are absolute. The browser entry point is under `reports.html`. Tables with a `model` column use the model `name` from the manifest.

```python
from source import AnalysisOptions, analyze

result = analyze(
    "results/wing.stl",
    "results/wing-python",
    options=AnalysisOptions(stl_units="m", speed=16, mass=2, alpha=(-4, 0, 4, 8)),
)

for table in result.tables:
    print(table)

print(result.failure_count, result.manifest)
print(result.html_report, result.archive)
```

`analyze()` accepts a file, directory, or iterable of paths and returns an `AnalysisResult`. In a Windows script, protect the entry point with `if __name__ == "__main__":` when using multiprocessing for lifting-surface batches.

| Common table | Data |
| --- | --- |
| `screening/geometry.csv` | Dimensions, silhouette and surface areas, and triangle and edge diagnostics |
| `screening/projections.csv` | Projected frontal area by angle |
| `full-airframe/totals.csv` | Lift, pitching moment, and drag coefficients for the built-in or native panel sweep |
| `full-airframe/spanwise_loads.csv` | Lift by span band, in N and N/m |
| `full-airframe/mesh_check.csv` | Baseline-to-refined lattice comparison |
| `spanwise/totals.csv` | Coupled lifting-line and VLM loads |
| `vspaero/totals.csv` | Qualified direct panel results by angle |
| `avl/*/polar.csv` | Per-model AVL polar |

## Configure external tools

STL screening, the built-in lattice, and the Python lifting-surface solvers use the installed Python dependencies. A JSON file supplied with `--config` or `AnalysisOptions(config=...)` overrides the [bundled defaults](data/defaults.json). An override file can contain just the settings you need. Relative tool paths resolve from the configuration file's directory. Absolute paths and executable names on `PATH` are also supported for executable settings.

| Setting | Purpose |
| --- | --- |
| `freecad_python` | Python executable that can import FreeCAD's Part and Mesh modules. The `AERO_FREECAD_PYTHON` environment variable also sets it. |
| `openvsp` and `openvsp_python` | OpenVSP installation directory and a JSON array containing a compatible Python executable and any launcher arguments. Required for native OpenVSP projects. |
| `vspaero_executable` | VSPAERO executable override. Otherwise the toolkit uses the solver in the OpenVSP installation directory. Direct STEP mesh export in geometry-only mode can run with FreeCAD alone. |
| `avl_executable` | MIT AVL executable for CAD-derived AVL analysis. |
| `xfoil` and `airfoil_folder` | Optional XFOIL executable and directory of `.dat` airfoils for section-polar comparisons. |

See the [TALON example](examples/README.md) for model-specific solver settings and commands. To rebuild the reports and offline explorer from saved AVL artifacts, run `python analysis.py --report-from results/my-avl-run` (or `aero-analysis --report-from results/my-avl-run`). The command uses the data available in that directory without rerunning the solver. To render an existing Markdown report as a new PDF, use `python -m source.pdf_report results/wing/REPORT.md`.
