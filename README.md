# AeroAnalysisToolkit

AeroAnalysisToolkit analyzes aircraft geometry from STEP or STL. Use the command line for batch runs and reports, or call the Python API to drive the same workflow. The built-in aerodynamic solver estimates lift, pitching moment, induced drag, skin friction, and spanwise loading for symmetric lifting geometries.

## Quick start

Install in a Python 3.12 virtual environment from the repository root.

```sh
python -m pip install .
python examples/make_wing.py results/wing.stl
aero-analysis --model results/wing.stl --stl-units m --speed 16 --mass 2 --output results/wing
```

The example is a 1.5 m span rectangular NACA 0012 wing. The command writes PDF and Markdown reports, CAD and solver plots, CSV tables, and resolved settings. Use `python -m aero_analysis_toolkit` wherever the console script is unavailable. To run from a checkout with the pinned dependencies already installed, use the module command at the repository root.

## Analyze your models

- Pass `--model` more than once or point it at a directory to analyze supported files recursively. Inputs in a run share axes, STL units, and flight conditions.
- Set `--forward` to the CAD axis pointing toward the nose and `--up` to the vertical axis. Defaults are `-x` and `+z`. Use the equals form for negative axes, such as `--forward=-y`. Body coordinates are X aft, Y spanwise, and Z up.
- STL coordinates default to millimetres. Set `--stl-units` to `mm`, `cm`, `m`, `in`, or `ft`. The FreeCAD reader respects STEP's declared units. Configure the Python executable that can import FreeCAD before running STEP analyses.
- The default flight conditions are 16 m/s, sea level, and 3 kg reference mass. Use `--speed`, `--altitude`, `--mass`, and `--alpha` to set the test conditions. The sweep needs three or more strictly increasing angles in degrees.
- Choose a new or empty output directory. An explicit `.pdf` or `.md` path names that report and puts supporting files in a sibling `<stem>-files/` directory. Each run produces both report formats.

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

```sh
aero-analysis --model results/wing.stl --stl-units m --output results/wing-agent --json
```

With `--json`, stdout contains the same versioned JSON object as `run.json`. Progress goes to stderr. Exit code **0** means all requested stages completed, **1** means a stage reported failures and available results were retained, and **2** means the command could not complete the run. Check `status` and `stages` before consuming results. The `tables` array lists available CSV paths relative to `output_dir`. Report and settings paths are absolute. Tables with a `model` column use the model `name` from the manifest.

```python
from aero_analysis_toolkit import AnalysisOptions, analyze

result = analyze(
    "results/wing.stl",
    "results/wing-python",
    options=AnalysisOptions(stl_units="m", speed=16, mass=2, alpha=(-4, 0, 4, 8)),
)

for table in result.tables:
    print(table)

print(result.failure_count, result.manifest)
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

STL screening, the built-in lattice, and the Python lifting-surface solvers use the installed Python dependencies. A JSON file supplied with `--config` or `AnalysisOptions(config=...)` overrides the [bundled defaults](source/data/defaults.json). An override file can contain just the settings you need. Relative tool paths resolve from the configuration file's directory. Absolute paths and executable names on `PATH` are also supported for executable settings.

| Setting | Purpose |
| --- | --- |
| `freecad_python` | Python executable that can import FreeCAD's Part and Mesh modules. The `AERO_FREECAD_PYTHON` environment variable also sets it. |
| `openvsp` and `openvsp_python` | OpenVSP installation directory and a JSON array containing a compatible Python executable and any launcher arguments. Required for native OpenVSP projects. |
| `vspaero_executable` | VSPAERO executable override. Otherwise the toolkit uses the solver in the OpenVSP installation directory. Direct STEP mesh export in geometry-only mode can run with FreeCAD alone. |
| `avl_executable` | MIT AVL executable for CAD-derived AVL analysis. |
| `xfoil` and `airfoil_folder` | Optional XFOIL executable and directory of `.dat` airfoils for section-polar comparisons. |

See the [TALON example](examples/README.md) for model-specific solver settings and commands. Regenerate a PDF from an existing report with `python -m source.pdf_report results/wing/REPORT.md`.
