# TALON preliminary aerodynamic analysis handoff

## Completed after the move

- The [single-export validation](results/validation-corrected/REPORT.md) and [three-export batch](results/first-pass/REPORT.md) ran successfully with all five methods. The batch includes the ±2° tip-twist cases. XFOIL returned 8, 7, and 8 of 9 points in batch order.
- The [first-pass review](results/first-pass/REVIEW.md) compares equal-lift drag and moment, cross-checks the solvers, and summarizes the [finer tessellation run](results/tessellation-0p2mm/REPORT.md). These linked reports are the completed runs to use.
- The CAD views identified +Z as noseward. The corrected transform and wing-section cutoff are in the runner and settings. The completed results use that orientation, including the sign of the frontal-area sweep.
- The fresh analysis environment was built on local disk from cached wheels and passed `pip check`. OpenVSP uses the configured Python 3.11 executable directly. The batch used `--no-library` because the optional CAD airfoil directory was absent.

## Original handoff

**Status at pause.** The workflow code, configuration and portable solver files are in this folder. Both Python package installs and the CAD refinement run were stopped for the folder move. The full TALON aero sweep has yet to run. No OpenFOAM or RANS case was started, and the three source CAD exports were left as supplied.

## Pickup after the move

Open PowerShell in the moved analysis folder. Build a fresh Python 3.12 environment on a local disk. The .venv in this folder was interrupted during installation and may contain references to the old location.

~~~powershell
$talonEnv = Join-Path $env:LOCALAPPDATA 'TALON\preliminary-aero-py312'
py -3.12 -m venv $talonEnv
$talonPython = Join-Path $talonEnv 'Scripts\python.exe'
& $talonPython -m pip install -r requirements.txt
& $talonPython -m pip check
& $talonPython -c "import aerosandbox, neuralfoil, numpy, scipy, matplotlib; print(aerosandbox.__version__, neuralfoil.__version__)"
~~~

Review [settings.json](settings.json) before running:

- The supplied folder is named Model/. The runner also discovers Models/ automatically.
- The package includes portable XFOIL 6.99 and OpenVSP 3.55.0 under .tools/. Keep that directory with the code. The OpenVSP build uses Python 3.11 through py -3.11. The AeroSandbox runner uses Python 3.12.
- The FreeCAD STEP reader points at E:\Applications\FreeCAD 1.1\bin\python.exe on the current machine. Update freecad_python if that installation moves.
- The optional library lives at ../../Assets/Airfoils in the original CAD tree. Update airfoil_folder to the correct path if moving this folder by itself. The CAD-derived section polars can run independently with --no-library.
- The initial operating point is 16 m/s, 3 kg and sea level. The sweep is −6° to +10° in 2° steps. The source model dimensions are preserved.

Run one export through the full low-order toolchain first. Then run all supplied exports and the illustrative tip-twist cases. Choose new output directory names if either already exists.

~~~powershell
& $talonPython -u analyze.py 'Model\Skeleton-Max-Drag.STEP' --no-library --out 'results\validation'
& $talonPython -u analyze.py --tip-twist-delta -2 --tip-twist-delta 2 --out 'results\first-pass'
~~~

Inspect REPORT.md in the new run folder and confirm that the selected file has AeroBuildup, AeroSandbox VLM, NeuralFoil, XFOIL and VSPAERO rows. Review the reported count of converged XFOIL points and the independent solver logs. If the library path is still unavailable, use --no-library on the batch command too.

## Verified before the pause

- FreeCAD opened the two STEP exports as valid solids, and its headless tessellator produced closed wing sections at the five configured outboard stations in both. The STL also produced usable sections.
- OpenVSP 3.55.0 and VSPAERO ran a symmetric reference wing at −2°, 0° and +2°, with signed lift of approximately −0.178, 0 and +0.178. This verified solver execution and the raw polar format. TALON’s generated OpenVSP geometry, solver agreement, and end-to-end parsing still need verification.
- Both Python installers were stopped before the AeroSandbox import could be verified. The XFOIL executable is present. A project section polar has yet to run.

| Source export | Native span (m) | Top silhouette (m²) | Frontal area at 0° (m²) | Frontal area at 6° (m²) | Triangle boundary edges |
|---|---:|---:|---:|---:|---:|
| Skeleton-Max-Drag-1500.STEP | 1.510 | 0.40942 | 0.06208 | 0.07610 | 252 |
| Skeleton-Max-Drag.STEP | 1.760 | 0.45291 | 0.06618 | 0.08183 | 282 |
| Skeleton-Max-Drag.STL | 1.510 | 0.46276 | — | — | 0 |

The STEP values use a preliminary tessellation with 0.4 mm linear and 0.6 rad angular deflection. The finer check was stopped before it returned any results. The edge counts are from the tessellated exports. The STEP solids passed FreeCAD’s CAD validity check, so inspect tessellation seams before treating the edge counts as defects in the source CAD. The STL has a different span and silhouette from the identically named STEP. Verify their intended revision pairing before using the STL as a proxy.

## Interpretation and next checks

- Finish the tessellation sensitivity check with a second configuration at 0.2 mm and 0.4 rad. Compare frontal projections and extracted wing stations with the initial settings.
- Review the wing fits before comparing design variants. The current approximation mirrors a main wing from closed CAD sections, extrapolates through the root and near the rounded tip, and uses the root quarter-chord as the moment reference. Automated wing predictions omit the body, tail, controls and propulsion.
- The ±2° cases are a trial sweep of linear tip-twist changes at equal required lift. Review predicted drag together with the untrimmed moment and solver agreement before choosing a CAD iteration. A native .vsp3 model is needed for the optional thick or hybrid lifting-body check. No such project was present among the supplied exports.

See [README.md](README.md) for output definitions, solver assumptions and setup references. The entry point is [analyze.py](analyze.py).
