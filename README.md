# TALON preliminary aerodynamic analysis

This Python project generates one report from STEP or STL exports. The report combines CAD measurements, two-dimensional section polars, main-wing predictions, and spanwise loads for the wing and exposed V-tail. The entry point is `analysis.py`. The implementation and solver workers live in `Source/`.

## Run on Windows

Run this command from PowerShell with the Python environment activated.

~~~powershell
python analysis.py --model="Model/Skeleton-Max-Drag.STEP" --speed=16 --output="results/talon-run"
~~~

Only `--model`, `--speed`, and `--output` are required. Repeat `--model` or point it at a directory to process a batch. Output can be an empty or new directory for `REPORT.md`, or a new `.md` file with supporting files written alongside it in a `<name>-files/` directory.

| Option | Default or behavior |
|---|---|
| `--forward` / `--up` | CAD +Z toward the nose and +Y up for the supplied TALON exports. For another orientation, set both axes and use the equals form for negative axes, such as `--forward=-x --up=z`. If a different forward axis is supplied on its own, up defaults to +Z for X or Y forward. |
| `--altitude` / `--mass` | Sea level (0 m) and a 3 kg reference mass. |
| `--stl-units` | Millimetres. FreeCAD reads STEP units from the export. |
| `--alpha` | −6° to +10° in 2° increments. VSPAERO requires a uniform sweep. |
| `--tip-twist-delta` | The AeroBuildup sweep includes −2°, 0°, and +2° cases. Repeat the option to set other cases, or use `--tip-twist-delta=0` for the baseline. |
| `--tail` | `auto` tries the exposed TALON V-tail fit. Use `talon` to require that fit or `none` for main-wing-only spanwise loads. |
| `--wing-aft-limit` / `--minimum-chord` | 0.59 m aft of the nose and 0.10 m minimum chord. Adjust these or the section stations in `settings.json` for a different wing. |
| `--span-elements` | Three elements per fitted CAD interval by default. This gives 126 elements for the supplied wing and V-tail, or 84 for the main wing alone. Supply a positive even total across both sides to override it. |
| `--jobs` | Defaults to the available logical CPU count for the spanwise stage. Set a positive value to override it. Workers are limited by the number of models and the Windows process-pool limit. |

Use `--geometry-only` for CAD checks alone, or `--skip-xfoil --skip-vsp` for an aerodynamic run that uses only the Python solvers. `--skip-refinement` omits the finer STEP mesh pass. Use `python analysis.py --help` for all options.

The full report embeds the screening tables, spanwise lift and mesh checks, and STEP tessellation comparison. The supporting folders contain CSV tables, plots, and solver logs. The section-based fit assumes symmetric lifting surfaces. Its main-wing extraction and optional V-tail fit use the supplied TALON geometry as their starting point.

For example, add `--span-elements=100` to use 100 total elements for both lifting line and spanwise VLM. The minimum is one element per fitted CAD interval on each side, which is 42 for the supplied wing and V-tail or 28 for the main wing alone. The report lists the actual wing and tail counts. The mesh check adds one element per fitted interval and keeps the spanwise VLM chordwise resolution at eight panels per element. The wing-only screening VLM and VSPAERO keep their own mesh settings.

## What each model produces

| Output | How to use it |
|---|---|
| geometry.csv and cad_comparison.png | Compare dimensions, silhouette, triangulated surface area, and edge counts. Open or nonmanifold edges need review before volume meshing. Edge counts alone cannot detect all intersections or sliver faces. |
| projections.csv | Compare whole-CAD area projected perpendicular to the specified flow. A silhouette increase is geometric evidence. Measured drag also depends on pressure, skin friction and separation. |
| wing_stations.csv | Inspect extracted leading edges, chord and twist. Root and rounded-tip stations are extrapolated; confirm those against the CAD before relying on a design decision. |
| airfoil_polars.csv and section_polars.png | Compare NeuralFoil and XFOIL on the same normalized section, Reynolds number, Mach number and Ncrit, which the runner configures for these 2D comparisons. XFOIL emits only converged points. NeuralFoil exposes analysis confidence. The available CAD airfoil library is screened separately at the first fitted wing's mean aerodynamic chord. |
| wing_polars.csv and wing_predictions.png | Compare AeroBuildup, AeroSandbox VLM and VSPAERO. AeroBuildup uses NeuralFoil for the wing section profile drag. The VLM and VSPAERO curves show induced drag. The VSPAERO solver also produces its own profile-drag estimate in the raw file. Use their lift agreement as a cross-check and avoid mixing the two drag definitions. |
| lift_targets.csv | Compare candidates at the same required lift. SciPy interpolates the first rising lift crossing within the sweep and reports the untrimmed moment and predicted wing drag there. Tip-twist deltas distribute linearly from zero at the root to the requested tip value. |
| openvsp/ | Review the reconstructed .vsp3 models, raw VSPAERO polar and solver log. An existing native .vsp3 can be evaluated with --vsp-project and the configured thick/thin set indices. |
| spanwise/spanwise_loads.csv and spanwise/span_loading.png | Compare nonlinear lifting-line and VLM loads by strip in N and N/m. The coupled model includes the exposed V-tail when the fit succeeds. The spanwise results use baseline CAD twist. |
| spanwise/level_lift.csv and spanwise/mesh_check.csv | Inspect untrimmed lift matching and the change in load with finer solver discretization. |
| tessellation_check.csv | Compare the two STEP tessellations. The finer pass uses half the baseline linear deflection and two-thirds of the baseline angular deflection. |

In the supplied CAD exports, +Z points toward the nose, +Y points up, and X is the span axis. The analysis maps these to x aft, y span and z up. The wing model is a symmetric fit through closed outboard slices with a root-quarter-chord moment reference. The automatically fitted wing omits the body, tail, controls and propulsion. Use the VSPAERO native-project option for a manually defined lifting body or hybrid model with explicit geometry sets. The default set options use the entire native project as thick geometry. Native project coefficients use the first selected CAD wing's reference dimensions and reference point, so align the native project to those coordinates before comparing moments.

VSPAERO and AeroSandbox VLM are potential-flow tools. High-incidence separation, full-airframe trim, body interference and propeller effects require additional evidence. A useful revision check is to repeat the geometry run at a smaller STEP deflection and compare the same flight point across candidate geometries.

## Rebuild the local setup

The workspace uses Python 3.12 for the analysis and Python 3.11 for the installed OpenVSP 3.55.0 SDK. Rebuild the Python environment with:

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
~~~

The FreeCAD bundled Python path in `settings.json` is used for STEP reading. The portable XFOIL and OpenVSP binaries live in `.tools/`. The current settings point directly to the installed Python 3.11 interpreter. Update `freecad_python`, `openvsp_python`, or the tool paths if those installations move. A different settings file can be selected with `--config`. The report records solver failures and keeps the available results. A failed solver stage returns a nonzero exit status.

- [AeroSandbox API](https://aerosandbox.readthedocs.io/en/develop/autoapi/aerosandbox/)
- [MIT XFOIL downloads and guide](https://web.mit.edu/drela/Public/web/xfoil/)
- [OpenVSP releases](https://openvsp.org/download_old.php)
- [OpenVSP wing geometry parameters](https://openvsp.org/help_docs/latest/Wing.html)
- [VSPAERO evaluation by NASA](https://ntrs.nasa.gov/citations/20210017397)
