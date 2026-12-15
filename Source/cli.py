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
        description="Generate a full CAD, aerodynamic polar, and spanwise loads report from STEP or STL.",
        epilog="Example: python analysis.py --model Model/Skeleton-Max-Drag.STEP --speed 16 --output results/run",
    )
    parser.add_argument("--model", required=True, action="append", type=Path,
                        help="STEP/STL file or directory. Repeat for multiple inputs.")
    parser.add_argument("--config", type=Path, default=ROOT / "settings.json", help="JSON settings file")
    parser.add_argument("--output", "--out", required=True, type=Path,
                        help="Empty or new output directory, or a new Markdown report path")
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
                        help="Try the TALON V-tail fit, require it, or model the main wing alone")
    parser.add_argument("--wing-aft-limit", type=float, metavar="M", help="Maximum aft distance of a main-wing section from the nose")
    parser.add_argument("--minimum-chord", type=float, metavar="M", help="Minimum chord of a closed main-wing section")
    parser.add_argument("--span-elements", type=int, metavar="N",
                        help="Even total spanwise element count across both sides and all fitted lifting surfaces "
                             "(default: 126 for the supplied TALON wing and V-tail)")
    parser.add_argument("--jobs", type=int, default=available_cpu_count(),
                        help="Concurrent spanwise model jobs (default: available logical CPUs)")
    parser.add_argument("--geometry-only", action="store_true", help="Run CAD and STEP tessellation checks only")
    parser.add_argument("--skip-spanwise", action="store_true", help="Skip coupled lifting-line and spanwise VLM loads")
    parser.add_argument("--skip-refinement", action="store_true", help="Skip the second, finer STEP tessellation")
    parser.add_argument("--skip-xfoil", action="store_true", help="Skip XFOIL section polars")
    parser.add_argument("--skip-vsp", action="store_true", help="Skip OpenVSP/VSPAERO")
    parser.add_argument("--no-library", action="store_true", help="Skip the optional airfoil library")
    parser.add_argument("--vsp-project", type=Path, help="Optional native OpenVSP project")
    parser.add_argument("--vsp-thick-set", type=int, default=0)
    parser.add_argument("--vsp-thin-set", type=int, default=-1)
    return parser


def load_config(args):
    from .geometry import STL_UNITS, body_transform

    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    previous_forward = config.get("forward_axis", "z")
    forward = args.forward or previous_forward
    up = args.up
    if up is None:
        if forward.lstrip("+-") == previous_forward.lstrip("+-"):
            up = config.get("up_axis", "y")
        else:
            up = "y" if forward.lstrip("+-") == "z" else "z"
    body_transform(forward, up)
    config.update(forward_axis=forward, up_axis=up)
    for argument, setting in (
        ("speed", "speed_m_s"), ("altitude", "altitude_m"), ("mass", "mass_kg"),
        ("alpha", "alpha_deg"), ("stl_units", "stl_units"), ("tail", "tail_mode"),
        ("span_elements", "span_elements"),
    ):
        value = getattr(args, argument)
        if value is not None:
            config[setting] = value
    config.setdefault("stl_units", "mm")
    config.setdefault("tail_mode", "auto")
    elements = config.setdefault("span_elements", None)
    if elements is not None and (type(elements) is not int or elements < 2 or elements % 2):
        raise ValueError("--span-elements must be a positive even integer for the symmetric lifting surfaces")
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
    if not (args.geometry_only or args.skip_vsp) and not all(math.isclose(s, steps[0]) for s in steps):
        raise ValueError("VSPAERO requires a uniformly spaced angle sweep. Use regular increments or --skip-vsp.")
    twists = args.tip_twist_delta if args.tip_twist_delta is not None else config.get("tip_twist_delta_deg", [-2.0, 2.0])
    if not all(map(math.isfinite, twists)):
        raise ValueError("Tip twist changes must be finite")
    config["tip_twist_delta_deg"] = twists
    if args.jobs < 1:
        raise ValueError("--jobs must be positive")
    if args.vsp_project and (args.skip_vsp or args.geometry_only or not args.vsp_project.is_file()
                             or args.vsp_project.suffix.lower() != ".vsp3"):
        raise ValueError("--vsp-project requires an existing .vsp3 file with VSPAERO enabled")
    return config


def output_paths(requested):
    requested = requested.resolve()
    report = requested if requested.suffix.lower() == ".md" else requested / "REPORT.md"
    directory = requested.with_name(requested.stem + "-files") if report == requested else requested
    if report.exists() or (directory.exists() and (not directory.is_dir() or any(directory.iterdir()))):
        raise ValueError(f"Output already contains files ({directory}). Choose an empty or new destination.")
    directory.mkdir(parents=True, exist_ok=True)
    return directory, report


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
    lines = [
        "# Aerodynamic analysis report", "",
        f"Speed **{config['speed_m_s']:g} m/s**, altitude **{config['altitude_m']:g} m**, "
        f"reference mass **{config['mass_kg']:g} kg**.",
        f"CAD nose points along {config['forward_axis']} and CAD up along {config['up_axis']}. "
        f"STL input units are {config['stl_units']}.", "",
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
        from .span_analysis import run_spanwise
    except ModuleNotFoundError as error:
        parser.error(f"{error}. Install the analysis dependencies with python -m pip install -r requirements.txt.")
    try:
        config = load_config(args)
        paths = choose_models(args.model)
        copies = Counter(path.name for path in paths)
        models = {path: path.name if copies[path.name] == 1 else f"{i}: {path.name}" for i, path in enumerate(paths, 1)}
        out, report = output_paths(args.output)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))

    resolved = dict(config, models=[str(path) for path in models],
                    geometry_only=args.geometry_only, skip_xfoil=args.skip_xfoil, skip_vsp=args.skip_vsp,
                    skip_spanwise=args.skip_spanwise, skip_refinement=args.skip_refinement,
                    no_library=args.no_library, jobs=args.jobs)
    (out / "settings_used.json").write_text(json.dumps(resolved, indent=2) + "\n", encoding="utf-8")
    screening = run_screening(
        models, config, out / "screening", geometry_only=args.geometry_only,
        tip_twist_delta=config["tip_twist_delta_deg"],
        skip_xfoil=args.skip_xfoil, skip_vsp=args.skip_vsp, no_library=args.no_library,
        vsp_project=args.vsp_project, vsp_sets=(args.vsp_thick_set, args.vsp_thin_set),
    )
    sections = [out / "screening" / "REPORT.md"]
    failures = screening["failures"]
    if not (args.geometry_only or args.skip_spanwise):
        _, errors = run_spanwise(models, config, out / "spanwise", args.jobs)
        failures += len(errors)
        sections.append(out / "spanwise" / "REPORT.md")
    refinement = []
    step_models = {path: name for path, name in models.items() if path.suffix.lower() in {".step", ".stp"}}
    if step_models and not args.skip_refinement:
        fine_config = dict(config, step_deflection_mm=config["step_deflection_mm"] / 2,
                           step_angular_deflection_rad=config["step_angular_deflection_rad"] * 2 / 3)
        fine = run_screening(
            step_models, fine_config, out / "refinement", geometry_only=args.geometry_only,
            skip_xfoil=True, skip_vsp=True, no_library=True,
        )
        failures += fine["failures"]
        refinement = refinement_summary(screening, fine, out)
        sections.append(out / "refinement" / "REPORT.md")
    write_report(report, out, config, models, refinement, sections, failures)
    print(report, flush=True)
    return int(bool(failures))
