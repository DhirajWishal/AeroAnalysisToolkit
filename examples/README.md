# TALON example

The original models are in [model/](../model/). The [TALON preset](talon.json) contains the blended wing-body fit thresholds, CAD wake edges, STEP preparation settings, and AVL fit for those models. Use the preset explicitly with the toolkit or invoke the original `analysis.py` wrapper, which selects it automatically.

For STEP, set `AERO_FREECAD_PYTHON` to the executable from a FreeCAD installation that can import the bundled modules. For native OpenVSP Python runs, add `openvsp_python` to a local copy of the preset. The supplied executable paths refer to the repository's local `.tools/` directory. When copying the preset, keep it in this directory or update its relative paths.

```powershell
aero-analysis --config examples/talon.json --model model/Skeleton-Max-Drag.STEP --speed 16 --output results/talon-vlm
aero-analysis --config examples/talon.json --model model/Skeleton-Max-Drag-1500.STEP --vspaero --speed 16 --output results/talon-vspaero
aero-analysis --config examples/talon.json --model model/Skeleton.step --airframe-solver avl --speed 16 --output results/talon-avl
```

The Max Drag exports have CAD +Z toward the nose and +Y up. The direct VSPAERO and AVL presets for `Skeleton.step` use CAD −Y forward and +Z up. Run models with different source axes separately.

## Direct VSPAERO

The STEP preparation preset for `Skeleton.step` rebuilds a V-tail face trim, stitches two circular mesh seams, and subdivides long wake attachment edges. Every direct panel run exports the mesh in native VSPAERO, STL, and Cart3D formats. A negative CAD edge number reverses that edge in its wake path. Use geometry-only mode to check the exported wake plots before solving a new model.

The workflow compares fixed wakes on up to three surface meshes and checks a relaxed wake on the sweep mesh. The sweep uses a mesh that passes solver residual and load checks. See `vspaero/sensitivity.csv` for the numerical diagnostics and the case directories for native histories and logs.

## AVL

The AVL workflow fits the wing, V-tail, tip endplates, and equivalent-area fuselage. It runs NeuralFoil `xxxlarge` and, when configured, XFOIL with 494 panel nodes at each exposed wing and tail station. Both sample the polar in 0.25° steps at the local section Reynolds number and flight Mach number. If the full-resolution XFOIL sweep yields no continuous attached-flow polar around zero lift, the toolkit retries at 279 nodes and falls back to NeuralFoil if needed. Use `--skip-xfoil` to run with NeuralFoil alone.

The section polars calibrate lift slope, zero-lift incidence, and the pitching moment near zero lift before AVL solves the airframe. The drag estimate combines AVL induced drag, interpolated section profile drag, and a smooth-surface drag buildup. `section_calibration.csv` records the solver and adjustments at each station. The method estimates steady attached flow. Trim drag requires deflected-tail polars.

Use `--cg X Y Z` to set the moment reference in body metres, with X aft from the nose, Y spanwise from the centerline, and Z up from the CAD vertical datum. Supply `--elevator-hinge X/C` with the CG to solve for symmetric pitch control across the fitted V-tail.
