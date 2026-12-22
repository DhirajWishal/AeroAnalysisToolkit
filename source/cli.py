"""Command-line interface for AeroAnalysisToolkit."""

import argparse
import json
from pathlib import Path
import sys

from .api import AnalysisOptions, analyze, analyze_request


def make_parser():
    parser = argparse.ArgumentParser(
        prog="aero-analysis",
        description="AeroAnalysisToolkit estimates geometry and aerodynamics from STEP or STL models.",
        epilog="Example: aero-analysis --model wing.stl --stl-units m --speed 16 --output results/wing",
        argument_default=argparse.SUPPRESS,
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--model", action="append", type=Path,
                        help="STEP/STL file or directory. Repeat for multiple inputs.")
    inputs.add_argument("--request", metavar="FILE", help="Read a complete JSON request from FILE or - for stdin")
    inputs.add_argument("--report-from", type=Path, metavar="DIRECTORY",
                        help="Regenerate reports and the offline explorer from a saved AVL run directory")
    parser.add_argument("--config", type=Path, help="JSON overrides for the toolkit defaults")
    parser.add_argument("--output", "--out", type=Path,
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
    parser.add_argument("--jobs", type=int,
                        help="Concurrent model jobs or native panel cases (default: available logical CPUs)")
    parser.add_argument("--analysis-scope", choices=("full-airframe", "lifting-surfaces"),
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
    parser.add_argument("--mesh-level", choices=("coarse", "medium", "fine"),
                        help="Verify all STEP mesh levels, then use this level for CAD-based analysis")
    parser.add_argument("--check-meshes-only", action="store_true",
                        help="Check STEP top/side mesh differences below 10%%, 5%%, and 1%% without running analysis")
    parser.add_argument("--skip-spanwise", action="store_true", help="Skip spanwise load output")
    parser.add_argument("--skip-refinement", action="store_true", help="Skip the second, finer STEP tessellation")
    parser.add_argument("--skip-xfoil", action="store_true", help="Skip XFOIL section polars")
    parser.add_argument("--skip-vsp", action="store_true", help="Skip OpenVSP/VSPAERO")
    parser.add_argument("--no-library", action="store_true", help="Skip the optional airfoil library")
    parser.add_argument("--vsp-project", type=Path, help="Optional native OpenVSP project")
    parser.add_argument("--vsp-thick-set", type=int)
    parser.add_argument("--vsp-thin-set", type=int)
    parser.add_argument("--json", action="store_true", help="Print the run manifest as JSON on stdout")
    return parser


def main(argv=None, *, default_config=None):
    parser = make_parser()
    args = vars(parser.parse_args(argv))
    models, output, request_path = (args.pop(key, None) for key in ("model", "output", "request"))
    saved_run = args.pop("report_from", None)
    json_output = args.pop("json", False) or request_path is not None
    try:
        if saved_run is not None:
            from .avl_report import regenerate_avl_report

            if args or output is not None:
                raise ValueError("--report-from uses the saved flight conditions and writes to the saved run directory")
            pdf = regenerate_avl_report(saved_run)
            if json_output:
                print(json.dumps({"reports": {"markdown": str(pdf.with_suffix(".md")), "pdf": str(pdf),
                                              "html": str(pdf.with_name("index.html"))},
                                  "archive": str(pdf.with_name("results.zip"))}), flush=True)
            else:
                print(pdf, flush=True)
            return 0
        if request_path is None:
            if output is None:
                parser.error("the following arguments are required with --model: --output")
            args.setdefault("config", default_config)
            result = analyze(models, output, options=AnalysisOptions(**args))
        else:
            if args or output is not None:
                raise ValueError("Put analysis options and output inside the --request object")
            path = Path(request_path).resolve() if request_path != "-" else None
            request = json.loads(path.read_text(encoding="utf-8-sig")) if path else json.load(sys.stdin)
            if default_config is not None and isinstance(request, dict) and isinstance(request.get("options", {}), dict):
                request = dict(request, options={"config": default_config, **request.get("options", {})})
            result = analyze_request(request, base_dir=path.parent if path else None)
    except (OSError, KeyError, TypeError, ValueError, ModuleNotFoundError) as error:
        message = str(error)
        if isinstance(error, ModuleNotFoundError):
            message += ". Install AeroAnalysisToolkit with python -m pip install ."
        if json_output:
            print(json.dumps({"schema_version": 1, "status": "error", "error": message}))
            return 2
        parser.error(message)
    print(json.dumps(result.to_dict()) if json_output else result.pdf_report, flush=True)
    if not json_output:
        print(f"Offline viewer: {result.html_report}\nZIP archive: {result.archive}", file=sys.stderr, flush=True)
    return int(bool(result.failure_count))
