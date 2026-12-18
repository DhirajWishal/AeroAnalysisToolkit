# TALON preliminary aerodynamic analysis

This Python project estimates the aerodynamics of a blended-wing-body aircraft from STEP or STL. The default workflow fits the blended centerbody and outer wing, exposed V-tail, and tip endplates from CAD sections, then solves them together in a vortex-ring lattice and a thin-airfoil strip calculation. It reports whole-airframe lift, pitching moment, drag estimates, and spanwise lift. The entry point is `analysis.py`. The implementation and solver workers live in `Source/`.

## Run on Windows

Run this command from PowerShell with the Python environment activated.

~~~powershell
python analysis.py --model="Model/Skeleton-Max-Drag.STEP" --speed=16 --output="results/talon-run"
~~~

Only `--model`, `--speed`, and `--output` are required. Repeat `--model` or point it at a directory to process a batch. An empty or new directory receives `REPORT.pdf`, the Markdown source, and supporting data. To name the PDF directly, use `--output="results/talon-report.pdf"`. Supporting files go in `talon-report-files/`. An explicit `.md` path still writes Markdown there and also generates a sibling PDF.

Each analysis section in the PDF places the explanation first, then the embedded charts and the supporting data. Convert an existing run without repeating its analysis with `python -m Source.pdf_report results/talon-run/REPORT.md`.

| Option | Default or behavior |
|---|---|
| `--forward` / `--up` | CAD +Z toward the nose and +Y up for the supplied TALON exports. For another orientation, set both axes and use the equals form for negative axes, such as `--forward=-x --up=z`. If a different forward axis is supplied on its own, up defaults to +Z for X or Y forward. |
| `--altitude` / `--mass` | Sea level (0 m) and a 3 kg reference mass. |
| `--stl-units` | Millimetres. FreeCAD reads STEP units from the export. |
| `--alpha` | −6° to +10° in 2° increments. The full-airframe workflow accepts three or more increasing angles at any spacing. |
| `--span-elements` | 126 equal-width load bands across the full span. Supply a positive even total to change the reporting resolution. |
| `--lattice-span` / `--lattice-chord` | Three solver strips per fitted CAD interval and eight panels per chord. The supplied models use 168 strips and 1,344 panels. These options change the solver mesh. |
| `--jobs` | Available logical CPU count. Set a positive value to limit concurrent model jobs or native VSPAERO cases. |
| `--tail` | `auto` tries the exposed TALON V-tail fit. Use `talon` to require the fit or `none` to omit the tail. |
| `--vsp-project` | Supply a native OpenVSP model for the panel workflow. `--vsp-thick-set` and `--vsp-thin-set` default to all geometry thick and no thin geometry. |
| `--wing-baseline` | Add the earlier lifting-surface comparison, including section polars and coupled wing-and-tail lifting line. |

Use `--geometry-only` for CAD checks, `--skip-refinement` to omit the finer STEP tessellation pass, or `--skip-spanwise` to show only integrated aerodynamic results. The default aerodynamic workflow runs in Python. FreeCAD tessellates STEP input, and STL input needs only the Python dependencies. Use `python analysis.py --help` for all options.

The parameters `--span-elements=100 --lattice-span=4` produce 100 reporting bands and four solver strips per fitted CAD interval. The refined lattice adds one spanwise subdivision per interval and two chordwise panels per strip at the tested incidence closest to the reference weight. `--skip-refinement` affects only the STEP tessellation check.

## What each model produces

| Output | How to use it |
|---|---|
| `REPORT.pdf` | Compare incidence, estimated drag, lift-to-drag ratio, and pitching moment at equal required lift, when reached within the sweep. Figure references jump to the embedded plots. |
| `full-airframe/totals.csv` | Integrated lift, moment coefficient, induced drag, and the separate skin-friction estimate at each angle. |
| `full-airframe/spanwise_loads.csv` and `span_loading.png` | Lift by span band in N and N/m. The plot shows the tested angle closest to required lift. |
| `full-airframe/strip_loads.csv` | Compare the spanwise load from a single coupled vortex per strip with the chordwise-resolved lattice. Each strip uses a thin-airfoil camber correction from the CAD cuts. |
| `full-airframe/mesh_check.csv` | Compare baseline and refined lattice loads and panel counts at that angle. |
| `full-airframe/<model>/` | Inspect the planform overlay and fitted sections, or the supplied OpenVSP geometry and solver logs. |
| `screening/geometry.csv`, `projections.csv`, and `cad_comparison.png` | Review whole-CAD dimensions, silhouette, wetted area, surface edge counts, and frontal projections. |
| `tessellation_check.csv` | Compare STEP tessellations. The finer pass uses half the baseline linear deflection and two-thirds of the baseline angular deflection. |

The Max Drag CAD exports have +Z toward the nose, +Y up, and X along the span. The analysis maps these to x aft, y span, and z up. The lattice expects a symmetric BWB configuration. It uses the CAD top silhouette for reference area and the quarter overall aircraft length for the pitch reference. A native OpenVSP model should use the same axes, origin, and units as the fitted geometry. Use `--wing-baseline` or `--analysis-scope=lifting-surfaces` to access the earlier main-wing polars, optional tip-twist variants, and wing-and-tail lifting-line strip comparison.

The lattice models attached potential flow on mean surfaces and uses a prescribed straight wake. The exterior CAD wetted area feeds a smooth turbulent skin-friction estimate. Thickness-induced pressure effects, separation, base drag, propulsion, and full-airframe trim are outside the default model. The reported lift match is untrimmed.

## Run VSPAERO directly on the STEP solid

~~~powershell
python analysis.py --vspaero --model Model/Skeleton-Max-Drag-1500.STEP --speed 16 --output results/talon-1500-vspaero
~~~

For `Skeleton.step`, use its negative Y forward and positive Z up CAD axes.

~~~powershell
python analysis.py --vspaero --model Model/Skeleton.step --forward=-y --up z --speed 16 --output results/skeleton-cruise-vspaero
~~~

The `Skeleton` preparation preset rebuilds one V-tail face trim, stitches the two circular mesh seams, and subdivides long wake attachment edges before export.

This workflow meshes the full CAD exterior in FreeCAD and writes the native VSPAERO geometry and wake files. It also exports the surface in metre-based STL and Cart3D formats. `settings.json` identifies the signed FreeCAD edge indices for the continuous main-wing and centerbody wake and the two V-tail wakes. A negative index reverses that edge in the wake path. The export divides ordinary surface edges that would otherwise join the wake paths in the solver. For another STEP model, provide its own edge lists under `vspaero_cad_wakes` and check the exported wake plot.

The report compares fixed-wake results at a common incidence on three meshes and checks a relaxed wake on the sweep mesh. The angle sweep starts after a case passes the solver residual and load checks. `vspaero/sensitivity.csv` includes the numerical diagnostics, and each case retains its native history and log. `--geometry-only` exports and checks the meshes without starting the solver. `--skip-refinement` keeps one mesh and its fixed-wake check. The direct workflow uses `vspaero_executable` when configured and otherwise uses `vspaero.exe` from the configured OpenVSP directory.

## CAD-derived cruise estimate with MIT AVL

~~~powershell
python analysis.py --airframe-solver avl --model Model/Skeleton.step --speed 16 --output results/skeleton-avl-16ms
~~~

The `Skeleton` AVL fit uses negative CAD Y forward and positive CAD Z up. It fits the wing, V-tail, tip endplates, and equivalent-area fuselage from the STEP shape. Three vortex-lattice grids solve the same required lift. The report combines AVL's Trefftz-plane induced drag with NeuralFoil section drag and a smooth-surface drag buildup. XFOIL cross-checks the main-wing and V-tail section drag near cruise when its executable is available.

Download the official [MIT AVL 3.52 Windows executable](https://web.mit.edu/drela/Public/web/avl/avl352.exe) into `.tools/avl/` or set `avl_executable` in the configuration to another AVL installation. The workflow also uses the existing Python environment and FreeCAD STEP reader.

Use `--cg X Y Z` to set the moment reference in metres, with X aft from the nose, Y spanwise from the centerline, and Z up from the CAD vertical datum. Add `--elevator-hinge X/C` to solve for a symmetric pitch-control deflection on the full fitted V-tail span. Supply the measured CG and hinge fraction. The output includes the neutral-control lift match and the AVL pitch-trim solution when those inputs are provided.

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
