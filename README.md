# TALON preliminary aerodynamic analysis

This folder runs CAD measurements, two-dimensional section polars and low-order three-dimensional predictions for screening changes before opening an OpenFOAM case. The runner uses native model dimensions and discovers STEP and STL files in either Model/ or Models/. Specify an individual export or directory on the command line to narrow a run.

## Run on Windows

Open PowerShell in this directory and run one of the following commands.

~~~powershell
.\.venv\Scripts\python.exe analyze.py
.\.venv\Scripts\python.exe analyze.py 'Model\Skeleton-Max-Drag.STEP' --tip-twist-delta -2 --tip-twist-delta 2
.\.venv\Scripts\python.exe analyze.py --geometry-only
~~~

Each run writes a new folder under results/. An explicit --out path must be new. Each report records the settings used and identifies failed or missing solver runs. --no-library skips the additional project airfoil library comparisons. --skip-xfoil and --skip-vsp enable a faster Python-only iteration.

## Spanwise loads

~~~powershell
.\.venv\Scripts\python.exe span_analysis.py --jobs 3
~~~

`span_analysis.py` uses the same flight settings and accepts the same CAD inputs. It couples the main wing and exposed V-tail in a nonlinear lifting-line calculation with NeuralFoil section polars. A vortex-lattice run on the same surfaces provides an independent load distribution. The report includes strip loads in N and N/m, surface totals, the untrimmed angle where wing-plus-tail lift equals weight, and a finer-mesh check.

Edit settings.json to change airspeed, mass, atmospheric altitude, alpha sweep, STEP deflection and wing extraction stations. The initial screening point uses 16 m/s and a 3 kg reference mass from the nearby OpenFOAM case. It uses sea-level standard atmosphere and the model's native span. The ordinary default sweep covers −6° to 10° in 2° increments. Use a uniformly spaced angle sweep when VSPAERO is enabled.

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

In the supplied CAD exports, +Z points toward the nose, +Y points up, and X is the span axis. The analysis maps these to x aft, y span and z up. The wing model is a symmetric fit through closed outboard slices with a root-quarter-chord moment reference. The automatically fitted wing omits the body, tail, controls and propulsion. Use the VSPAERO native-project option for a manually defined lifting body or hybrid model with explicit geometry sets. The default set options use the entire native project as thick geometry. Native project coefficients use the first selected CAD wing's reference dimensions and reference point, so align the native project to those coordinates before comparing moments.

VSPAERO and AeroSandbox VLM are potential-flow tools. High-incidence separation, full-airframe trim, body interference and propeller effects require additional evidence. A useful revision check is to repeat the geometry run at a smaller STEP deflection and compare the same flight point across candidate geometries.

## Rebuild the local setup

The workspace uses Python 3.12 for the analysis and Python 3.11 for the installed OpenVSP 3.55.0 SDK. Rebuild the Python environment with:

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

The FreeCAD bundled Python path in settings.json is used for headless STEP reading. The portable XFOIL and OpenVSP binaries live in .tools/. The current settings point directly to the installed Python 3.11 interpreter because the `py` launcher does not list it on this machine. Update `openvsp_python` if that installation moves. Use `--no-library` when running this copy without the optional CAD airfoil library.

- [AeroSandbox API](https://aerosandbox.readthedocs.io/en/develop/autoapi/aerosandbox/)
- [MIT XFOIL downloads and guide](https://web.mit.edu/drela/Public/web/xfoil/)
- [OpenVSP releases](https://openvsp.org/download_old.php)
- [OpenVSP wing geometry parameters](https://openvsp.org/help_docs/latest/Wing.html)
- [VSPAERO evaluation by NASA](https://ntrs.nasa.gov/citations/20210017397)
