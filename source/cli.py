"""Command-line interface for AeroAnalysisToolkit."""

import argparse
import json
from pathlib import Path

from .api import AnalysisOptions, analyze, available_cpu_count


def make_parser(default_config=None):
    parser = argparse.ArgumentParser(
        prog="aero-analysis",
        description="AeroAnalysisToolkit estimates geometry and aerodynamics from STEP or STL models.",
        epilog="Example: aero-analysis --model wing.stl --stl-units m --speed 16 --output results/wing",
    )
    parser.add_argument("--model", required=True, action="append", type=Path,
                        help="STEP/STL file or directory. Repeat for multiple inputs.")
    parser.add_argument("--config", type=Path, default=default_config, help="JSON overrides for the toolkit defaults")
    parser.add_argument("--output", "--out", required=True, type=Path,
                        help="Empty or new output directory, or a new .pdf or .md report path")
    parser.add_argument("--forward", type=str.lower, help="CAD nose axis (toolkit default -x). Use --forward=-x for a negative axis.")
    parser.add_argument("--up", type=str.lower, help="CAD up axis (toolkit default +z). Use --up=-z for a negative axis.")
    parser.add_argument("--stl-units", choices=("mm", "cm", "m", "in", "ft"), help="STL coordinate units (default mm). STEP units are read by FreeCAD.")
    parser.add_argument("--speed", type=float, help="Freestream airspeed in m/s (default 16)")
    parser.add_argument("--altitude", type=float, help="Standard-atmosphere altitude in m (default 0)")
    parser.add_argument("--mass", type=float, help="Reference aircraft mass in kg (default 3)")
    parser.add_argument("--alpha", type=float, nargs="+", metavar="DEG", help="Increasing angles of attack in degrees")
    parser.add_argument("--tip-twist-delta", action="append", type=float, metavar="DEG",
                        help="Add a linear tip-twist case to the baseline. Repeat to set cases (default -2 and +2). Use 0 for baseline only.")
    parser.add_argument("--tail", choices=("none", "auto", "vtail", "talon"),
                        help="Omit the V-tail (default), try fitting it, or require a fit. talon uses the legacy thresholds.")
    parser.add_argument("--geometry-fit", choices=("wing", "bwb"),
                        help="Fit the dominant wing contour (default) or the forward blended wing-body and detected tip plates")
    parser.add_argument("--wing-aft-limit", type=float, metavar="M", help="Maximum aft distance of a main-wing section from the nose")
    parser.add_argument("--minimum-chord", type=float, metavar="M", help="Minimum chord of a closed main-wing section")
    parser.add_argument("--span-elements", type=int, metavar="N",
                        help="Even total number of spanwise load bands for the full airframe, "
                             "or aerodynamic strips in lifting-surfaces mode")
    parser.add_argument("--lattice-span", type=int, metavar="N",
                        help="Vortex-lattice strips per spanwise CAD interval (default: 3)")
    parser.add_argument("--lattice-chord", type=int, metavar="N",
                        help="Vortex-lattice panels per chord (default: 8)")
    parser.add_argument("--jobs", type=int, default=available_cpu_count(),
                        help="Concurrent model jobs or native panel cases (default: available logical CPUs)")
    parser.add_argument("--analysis-scope", choices=("full-airframe", "lifting-surfaces"), default="full-airframe",
                        help="Use the coupled full-airframe fit or the main-wing and optional V-tail workflow")
    parser.add_argument("--airframe-solver", choices=("vlm", "panel", "avl"),
                        help="Built-in VLM (default), VSPAERO panel, or MIT AVL using a CAD fit")
    parser.add_argument("--cg", type=float, nargs=3, metavar=("X", "Y", "Z"),
                        help="AVL center of gravity in body metres, measured aft from the nose and up from the CAD datum")
    parser.add_argument("--elevator-hinge", type=float, metavar="X/C",
                        help="Pitch-control hinge chord fraction across the fitted exposed V-tail for AVL trim")
    parser.add_argument("--vspaero", action="store_true",
                        help="Mesh the whole STEP solid and run VSPAERO with configured CAD wake edges")
    parser.add_argument("--wing-baseline", action="store_true",
                        help="Also run the earlier lifting-surface workflow for comparison")
    parser.add_argument("--geometry-only", action="store_true", help="Run CAD and STEP tessellation checks only")
    parser.add_argument("--skip-spanwise", action="store_true", help="Skip spanwise load output")
    parser.add_argument("--skip-refinement", action="store_true", help="Skip the second, finer STEP tessellation")
    parser.add_argument("--skip-xfoil", action="store_true", help="Skip XFOIL section polars")
    parser.add_argument("--skip-vsp", action="store_true", help="Skip OpenVSP/VSPAERO")
    parser.add_argument("--no-library", action="store_true", help="Skip the optional airfoil library")
    parser.add_argument("--vsp-project", type=Path, help="Optional native OpenVSP project")
    parser.add_argument("--vsp-thick-set", type=int, default=0)
    parser.add_argument("--vsp-thin-set", type=int, default=-1)
    parser.add_argument("--json", action="store_true", help="Print the run manifest as JSON on stdout")
    return parser


def main(argv=None, *, default_config=None):
    parser = make_parser(default_config)
    args = vars(parser.parse_args(argv))
    models, output, json_output = (args.pop(key) for key in ("model", "output", "json"))
    try:
        result = analyze(models, output, options=AnalysisOptions(**args))
    except ModuleNotFoundError as error:
        parser.error(f"{error}. Install AeroAnalysisToolkit with python -m pip install .")
    except (OSError, KeyError, TypeError, ValueError) as error:
        if json_output:
            print(json.dumps({"schema_version": 1, "status": "error", "error": str(error)}))
            return 2
        parser.error(str(error))
    print(json.dumps(result.to_dict()) if json_output else result.pdf_report, flush=True)
    return int(bool(result.failure_count))
