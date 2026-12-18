"""Command-line configuration and full analysis report."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]


def available_cpu_count():
    """Prefer CPUs available to this process over the machine-wide count."""
    process_count = getattr(os, "process_cpu_count", None)
    if process_count is not None:
        count = process_count()
        if count:
            return count
    try:
        return len(os.sched_getaffinity(0)) or 1
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def make_parser():
    parser = argparse.ArgumentParser(
        description="Generate a full-airframe BWB potential-flow report from STEP or STL.",
        epilog="Example: python analysis.py --model Model/Skeleton-Max-Drag.STEP --speed 16 --output results/run",
    )
    parser.add_argument("--model", required=True, action="append", type=Path,
                        help="STEP/STL file or directory. Repeat for multiple inputs.")
    parser.add_argument("--config", type=Path, default=ROOT / "settings.json", help="JSON settings file")
    parser.add_argument("--output", "--out", required=True, type=Path,
                        help="Empty or new output directory, or a new .pdf or .md report path")
    parser.add_argument("--forward", type=str.lower, help="CAD nose axis (default +z). Use --forward=-x for a negative axis.")
    parser.add_argument("--up", type=str.lower, help="CAD up axis (default +y on TALON). Use --up=-z for a negative axis.")
    parser.add_argument("--stl-units", choices=("mm", "cm", "m", "in", "ft"), help="STL coordinate units (default mm). STEP units are read by FreeCAD.")
    parser.add_argument("--speed", required=True, type=float, help="Freestream airspeed in m/s")
    parser.add_argument("--altitude", type=float, help="Standard-atmosphere altitude in m (default 0)")
    parser.add_argument("--mass", type=float, help="Reference aircraft mass in kg (default 3)")
    parser.add_argument("--alpha", type=float, nargs="+", metavar="DEG", help="Increasing angles of attack in degrees")
    parser.add_argument("--tip-twist-delta", action="append", type=float, metavar="DEG",
                        help="Add a linear tip-twist case to the baseline. Repeat to set cases (default -2 and +2). Use 0 for baseline only.")
    parser.add_argument("--tail", choices=("auto", "talon", "none"),
                        help="Try the TALON V-tail fit, require it, or omit the tail")
    parser.add_argument("--wing-aft-limit", type=float, metavar="M", help="Maximum aft distance of a main-wing section from the nose")
    parser.add_argument("--minimum-chord", type=float, metavar="M", help="Minimum chord of a closed main-wing section")
    parser.add_argument("--span-elements", type=int, metavar="N",
                        help="Even total number of spanwise load bands for the full airframe, "
                             "or aerodynamic strips in lifting-surfaces mode (default: 126 for TALON)")
    parser.add_argument("--lattice-span", type=int, metavar="N",
                        help="Vortex-lattice strips per spanwise CAD interval (default: 3)")
    parser.add_argument("--lattice-chord", type=int, metavar="N",
                        help="Vortex-lattice panels per chord (default: 8)")
    parser.add_argument("--jobs", type=int, default=available_cpu_count(),
                        help="Concurrent model jobs or native panel cases (default: available logical CPUs)")
    parser.add_argument("--analysis-scope", choices=("full-airframe", "lifting-surfaces"), default="full-airframe",
                        help="Use the full BWB model or run the earlier wing-and-tail workflow")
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
    return parser


def load_config(args, models=()):
    from .geometry import STL_UNITS, body_transform

    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    previous_forward = config.get("forward_axis", "z")
    previous_up = config.get("up_axis", "y")
    if args.vspaero or (args.airframe_solver or config.get("airframe_solver")) == "avl":
        prep_key = "vspaero_cad_preparation" if args.vspaero else "avl_cad_fits"
        preparation = config.get(prep_key, {})
        presets = [preparation.get(path.stem, {}) for path in models]
        axes = {(preset.get("forward_axis", previous_forward), preset.get("up_axis", previous_up))
                for preset in presets}
        if len(axes) == 1:
            previous_forward, previous_up = axes.pop()
    forward = args.forward or previous_forward
    up = args.up
    if up is None:
        if forward.lstrip("+-") == previous_forward.lstrip("+-"):
            up = previous_up
        else:
            up = "y" if forward.lstrip("+-") == "z" else "z"
    body_transform(forward, up)
    config.update(forward_axis=forward, up_axis=up)
    for argument, setting in (
        ("speed", "speed_m_s"), ("altitude", "altitude_m"), ("mass", "mass_kg"),
        ("alpha", "alpha_deg"), ("stl_units", "stl_units"), ("tail", "tail_mode"),
        ("span_elements", "span_elements"), ("lattice_span", "lattice_span"), ("lattice_chord", "lattice_chord"),
    ):
        value = getattr(args, argument)
        if value is not None:
            config[setting] = value
    config.setdefault("stl_units", "mm")
    config.setdefault("tail_mode", "auto")
    if args.vspaero and (args.vsp_project or args.skip_vsp or args.wing_baseline or args.airframe_solver in ("vlm", "avl")
                         or args.analysis_scope != "full-airframe"):
        raise ValueError("--vspaero requires the direct full-airframe STEP workflow with VSPAERO enabled")
    config["airframe_solver"] = ("panel" if args.vspaero else
                                 args.airframe_solver or ("panel" if args.vsp_project else config.get("airframe_solver", "vlm")))
    if config["airframe_solver"] not in ("vlm", "panel", "avl"):
        raise ValueError("airframe_solver must be vlm, panel, or avl")
    if config["airframe_solver"] == "avl":
        if args.analysis_scope != "full-airframe" or args.wing_baseline or args.vsp_project:
            raise ValueError("AVL requires the direct CAD-derived full-airframe workflow")
        fits = config.get("avl_cad_fits", {})
        if missing := [p.name for p in models if p.stem not in fits]:
            raise ValueError(f"No AVL CAD fit configured for {', '.join(missing)}")
    if args.cg is not None or args.elevator_hinge is not None:
        if config["airframe_solver"] != "avl":
            raise ValueError("--cg and --elevator-hinge apply to the AVL workflow")
        if args.cg is not None and not all(math.isfinite(value) for value in args.cg):
            raise ValueError("--cg requires finite coordinates in metres")
        if args.elevator_hinge is not None and (args.cg is None or not 0 < args.elevator_hinge < 1):
            raise ValueError("--elevator-hinge requires --cg and a chord fraction strictly between zero and one")
    if config["airframe_solver"] == "avl":
        config.update(avl_cg_m=args.cg, avl_elevator_hinge=args.elevator_hinge)
    if args.analysis_scope == "full-airframe" and args.vsp_project and config["airframe_solver"] != "panel":
        raise ValueError("A native --vsp-project requires --airframe-solver=panel")
    if (args.analysis_scope == "full-airframe" and config["airframe_solver"] == "panel"
            and args.vsp_project is None and not (args.geometry_only or args.vspaero)):
        raise ValueError("Native panel analysis requires a full-airframe --vsp-project.")
    for key in ("lattice_span", "lattice_chord"):
        if key in config and (type(config[key]) is not int or config[key] < 1):
            raise ValueError(f"--{key.replace('_', '-')} must be a positive integer.")
    elements = config.setdefault("span_elements", None)
    if elements is not None and (type(elements) is not int or elements < 2 or elements % 2):
        raise ValueError("--span-elements must be a positive even integer")
    if config["stl_units"] not in STL_UNITS:
        raise ValueError("Invalid STL units in the configuration")
    if config["tail_mode"] not in ("auto", "talon", "none"):
        raise ValueError("tail_mode must be auto, talon or none")
    for argument, setting in (("wing_aft_limit", "aft_limit_m"), ("minimum_chord", "minimum_chord_m")):
        value = getattr(args, argument)
        if value is not None:
            config["wing_fit"][setting] = value
        if not math.isfinite(config["wing_fit"][setting]) or config["wing_fit"][setting] <= 0:
            raise ValueError(f"{setting} must be finite and positive")
    config["freecad_python"] = str((ROOT / config["freecad_python"]).resolve())
    for key in ("speed_m_s", "mass_kg", "step_deflection_mm", "step_angular_deflection_rad", "n_crit"):
        if not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if not math.isfinite(config["altitude_m"]):
        raise ValueError("Altitude must be finite")
    angles = config["alpha_deg"]
    steps = [right - left for left, right in zip(angles, angles[1:])]
    if len(angles) < 3 or not all(map(math.isfinite, angles)) or min(steps) <= 0:
        raise ValueError("Supply at least three finite, increasing angle-of-attack values")
    lifting_surfaces = args.analysis_scope == "lifting-surfaces" or args.wing_baseline
    if args.analysis_scope == "full-airframe" and config["airframe_solver"] == "panel" and args.skip_vsp and not args.geometry_only:
        raise ValueError("The thick panel solve uses VSPAERO. Use --airframe-solver=vlm with --skip-vsp.")
    if lifting_surfaces and not (args.geometry_only or args.skip_vsp) and not all(math.isclose(s, steps[0]) for s in steps):
        raise ValueError("The lifting-surface VSPAERO sweep requires regular angle increments.")
    twists = args.tip_twist_delta if args.tip_twist_delta is not None else config.get("tip_twist_delta_deg", [-2.0, 2.0])
    if not all(map(math.isfinite, twists)):
        raise ValueError("Tip twist changes must be finite")
    if args.tip_twist_delta is not None and not lifting_surfaces:
        raise ValueError("Tip twist deltas apply to --wing-baseline or --analysis-scope=lifting-surfaces. "
                         "Supply each full-airframe CAD variant as a model to compare its actual geometry.")
    config["tip_twist_delta_deg"] = twists
    if args.jobs < 1:
        raise ValueError("--jobs must be positive")
    if args.vsp_project and (args.skip_vsp or args.geometry_only or not args.vsp_project.is_file()
                             or args.vsp_project.suffix.lower() != ".vsp3"):
        raise ValueError("--vsp-project requires an existing .vsp3 file with VSPAERO enabled")
    return config


def output_paths(requested):
    requested = requested.resolve()
    suffix = requested.suffix.lower()
    if suffix in {".pdf", ".md"}:
        directory = requested.with_name(requested.stem + "-files")
        report = requested if suffix == ".md" else directory / "REPORT.md"
        pdf = requested if suffix == ".pdf" else requested.with_suffix(".pdf")
    else:
        directory = requested
        report, pdf = directory / "REPORT.md", directory / "REPORT.pdf"
    if pdf.exists() or report.exists() or (directory.exists() and (not directory.is_dir() or any(directory.iterdir()))):
        raise ValueError(f"Output already contains files ({directory}). Choose an empty or new destination.")
    directory.mkdir(parents=True, exist_ok=True)
    return directory, report, pdf


def report_link(path, parent):
    return quote(Path(os.path.relpath(path, parent)).as_posix(), safe="/")


def embed_report(path, destination):
    """Add one heading level and rebase the report's local Markdown links."""
    text = path.read_text(encoding="utf-8")

    def link(match):
        target = match[1]
        if target.startswith(("http://", "https://", "#")):
            return match[0]
        return f"]({report_link(path.parent / target, destination.parent)})"

    rebased = re.sub(r"\]\(([^)]+)\)", link, text)
    return re.sub(r"^(#+) ", r"#\1 ", rebased, flags=re.MULTILINE).strip()


def refinement_summary(coarse, fine, out):
    from .screening import write_csv

    base_geometry = {row["model"]: row for row in coarse["geometry"]}
    base_projection = {(row["model"], row["alpha_deg"]): row["frontal_m2"] for row in coarse["projections"]}
    base_station = {(row["model"], row["station"]): row for row in coarse["stations"] if not row["extrapolated"]}
    rows = []
    for after in fine["geometry"]:
        name = after["model"]
        if name not in base_geometry:
            continue
        before = base_geometry[name]
        projection_changes = [
            abs(row["frontal_m2"] / base_projection[name, row["alpha_deg"]] - 1) * 100
            for row in fine["projections"]
            if row["model"] == name and base_projection.get((name, row["alpha_deg"]), 0) > 0
        ]
        matched_stations = [
            (base_station[name, row["station"]], row) for row in fine["stations"]
            if row["model"] == name and (name, row["station"]) in base_station
        ]
        rows.append(dict(
            model=name, max_frontal_change_pct=max(projection_changes, default=None),
            coarse_boundary_edges=before["boundary_edges"], fine_boundary_edges=after["boundary_edges"],
            max_chord_change_mm=max((abs(a["chord_m"] - b["chord_m"]) * 1000 for a, b in matched_stations), default=None),
            max_twist_change_deg=max((abs(a["twist_deg"] - b["twist_deg"]) for a, b in matched_stations), default=None),
        ))
    write_csv(out / "tessellation_check.csv", rows)
    return rows


def write_report(path, out, config, models, refinement, sections, failure_count):
    units = ("STEP geometry is read in its declared CAD units."
             if all(model.suffix.lower() in (".step", ".stp") for model in models)
             else f"STL input units are {config['stl_units']}.")
    lines = [
        "# Aerodynamic analysis report", "",
        f"Speed **{config['speed_m_s']:g} m/s**, altitude **{config['altitude_m']:g} m**, "
        f"reference mass **{config['mass_kg']:g} kg**.",
        f"CAD nose points along {config['forward_axis']} and CAD up along {config['up_axis']}. {units}", "",
        "Models evaluated in this run", "",
        *[f"- {name}" for name in models.values()], "",
        f"[Resolved settings]({report_link(out / 'settings_used.json', path.parent)})",
    ]
    if failure_count:
        lines.extend(["", "Some analyses were incomplete. Available results and failure details appear below."])
    if refinement:
        lines.extend([
            "", "## STEP tessellation sensitivity", "",
            "| Export | Max frontal-area change | Boundary edges, coarse → fine | Max measured chord change | Max measured twist change |",
            "|---|---:|---:|---:|---:|",
        ])
        for row in refinement:
            projection, chord, twist = (row[key] for key in ("max_frontal_change_pct", "max_chord_change_mm", "max_twist_change_deg"))
            lines.append(
                f"| {row['model']} | {f'{projection:.3f}%' if projection is not None else '—'} | "
                f"{row['coarse_boundary_edges']} → {row['fine_boundary_edges']} | "
                f"{f'{chord:.3f} mm' if chord is not None else '—'} | {f'{twist:.3f}°' if twist is not None else '—'} |"
            )
        lines.extend(["", f"[Tessellation comparison CSV]({report_link(out / 'tessellation_check.csv', path.parent)})"])
    for section in sections:
        lines.extend(["", embed_report(section, path)])
    with path.open("x", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")


def main():
    parser = make_parser()
    args = parser.parse_args()
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    try:
        from .screening import choose_models, run_screening
        from .full_airframe import run_full_airframe
        from .pdf_report import render_pdf
        from .span_analysis import run_spanwise
    except ModuleNotFoundError as error:
        parser.error(f"{error}. Install the analysis dependencies with python -m pip install -r requirements.txt.")
    try:
        paths = choose_models(args.model)
        config = load_config(args, paths)
        if args.vspaero:
            mapping = config.get("vspaero_cad_wakes", {})
            size = config.get("vspaero_seed_length_mm", 16)
            if not isinstance(mapping, dict) or type(size) not in (float, int) or not math.isfinite(size) or size <= 0:
                raise ValueError("Expected a wake-edge mapping and a positive finite vspaero_seed_length_mm")
            for path in paths:
                groups = mapping.get(path.stem)
                if path.suffix.lower() not in {".step", ".stp"} or not isinstance(groups, dict) or not groups or any(
                    not isinstance(edges, list) or not edges or any(type(edge) is not int or edge == 0 for edge in edges)
                    for edges in groups.values()
                ):
                    raise ValueError(f"{path.name} needs a STEP solid and signed CAD wake-edge lists in vspaero_cad_wakes")
        if args.vsp_project and args.analysis_scope == "full-airframe" and len(paths) != 1:
            raise ValueError("Use one CAD reference model per native full-airframe --vsp-project.")
        copies = Counter(path.name for path in paths)
        models = {path: path.name if copies[path.name] == 1 else f"{i}: {path.name}" for i, path in enumerate(paths, 1)}
        out, report, pdf = output_paths(args.output)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))

    full_airframe = args.analysis_scope == "full-airframe"
    baseline = not full_airframe or args.wing_baseline
    resolved = dict(config, models=[str(path) for path in models], analysis_scope=args.analysis_scope, vspaero=args.vspaero,
                    wing_baseline=args.wing_baseline,
                    vsp_project=str(args.vsp_project.resolve()) if args.vsp_project else None,
                    vsp_thick_set=args.vsp_thick_set, vsp_thin_set=args.vsp_thin_set,
                    geometry_only=args.geometry_only, skip_xfoil=args.skip_xfoil, skip_vsp=args.skip_vsp,
                    skip_spanwise=args.skip_spanwise, skip_refinement=args.skip_refinement,
                    no_library=args.no_library, jobs=args.jobs)
    (out / "settings_used.json").write_text(json.dumps(resolved, indent=2) + "\n", encoding="utf-8")
    if args.vspaero:
        from .cad_vspaero import run_cad_vspaero

        folder = out / "vspaero"
        failures = run_cad_vspaero(models, config, folder, args)
        write_report(report, out, resolved, models, [], [folder / "REPORT.md"], failures)
        render_pdf(report, pdf)
        print(pdf, flush=True)
        return int(bool(failures))
    if config["airframe_solver"] == "avl":
        from .avl_airframe import run_avl_airframe

        folder = out / "avl"
        failures = run_avl_airframe(models, config, folder, args)
        write_report(report, out, resolved, models, [], [folder / "REPORT.md"], failures)
        render_pdf(report, pdf)
        print(pdf, flush=True)
        return int(bool(failures))
    screening = run_screening(
        models, config, out / "screening", geometry_only=args.geometry_only or not baseline,
        tip_twist_delta=config["tip_twist_delta_deg"],
        skip_xfoil=args.skip_xfoil, skip_vsp=args.skip_vsp, no_library=args.no_library,
        vsp_project=None if full_airframe else args.vsp_project, vsp_sets=(args.vsp_thick_set, args.vsp_thin_set),
    )
    sections = [out / "screening" / "REPORT.md"]
    failures = screening["failures"]
    if full_airframe and not args.geometry_only:
        failures += run_full_airframe(models, config, out / "full-airframe", jobs=args.jobs,
                                      project=args.vsp_project, sets=(args.vsp_thick_set, args.vsp_thin_set),
                                      pressure=not args.skip_spanwise)
        sections.insert(0, out / "full-airframe" / "REPORT.md")
    if baseline and not (args.geometry_only or args.skip_spanwise):
        _, errors = run_spanwise(models, config, out / "spanwise", args.jobs)
        failures += len(errors)
        sections.append(out / "spanwise" / "REPORT.md")
    refinement = []
    step_models = {path: name for path, name in models.items() if path.suffix.lower() in {".step", ".stp"}}
    if step_models and not args.skip_refinement:
        fine_config = dict(config, step_deflection_mm=config["step_deflection_mm"] / 2,
                           step_angular_deflection_rad=config["step_angular_deflection_rad"] * 2 / 3)
        fine = run_screening(
            step_models, fine_config, out / "refinement", geometry_only=args.geometry_only or not baseline,
            skip_xfoil=True, skip_vsp=True, no_library=True,
        )
        failures += fine["failures"]
        refinement = refinement_summary(screening, fine, out)
        sections.append(out / "refinement" / "REPORT.md")
    write_report(report, out, config, models, refinement, sections, failures)
    render_pdf(report, pdf)
    print(pdf, flush=True)
    return int(bool(failures))
