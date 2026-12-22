"""Assemble solver reports and reserve their output paths."""

import csv
from datetime import UTC, datetime
import json
import math
import os
from pathlib import Path
import re
from urllib.parse import quote, unquote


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


def read_table(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_metadata(path):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}


def metric(value, spec):
    if value in (None, ""):
        return "—"
    value = float(value)
    return format(value, spec) if math.isfinite(value) else "—"


def markdown_table(headers, rows, text_columns=1):
    def line(cells):
        return "| " + " | ".join(str(cell).replace("|", r"\|") for cell in cells) + " |"

    return [line(headers), line(["---"] * text_columns + ["---:"] * (len(headers) - text_columns)),
            *(line(row) for row in rows)]


def measurement(value, spec, unit):
    formatted = metric(value, spec)
    separator = "" if unit == "°" else " "
    return formatted if formatted == "—" else f"{formatted}{separator}{unit}"


def summary_header(rows, config, path, metadata):
    title = re.sub(r"\.(?:step|stp|stl)$", "", rows[0]["model"], flags=re.IGNORECASE) if len(rows) == 1 else "Batch"
    summary = []
    for row in rows:
        timestamp = row.get("analysis_started_at") or config.get("analysis_started_at")
        date = datetime.fromisoformat(timestamp).astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S UTC") if timestamp else "—"
        if row.get("timestamp_from_result"):
            date += " (saved results)"
        dimensions = []
        for key, label, spec, unit in (
            ("span_m", "span", ".3f", "m"), ("area_m2", "reference area", ".5f", "m²"),
            ("chord_m", "reference chord", ".5f", "m"),
        ):
            value = measurement(row.get(key), spec, unit)
            if value != "—":
                dimensions.append(f"{label} {value}")
        geometry = " · ".join(dimensions) or row["basis"]
        summary.extend((
            ("Model", row["model"]),
            ("Analysis date and time", date),
            ("Airspeed", measurement(row.get("speed_m_s", config.get("speed_m_s")), "g", "m/s")),
            ("Altitude", measurement(row.get("altitude_m", config.get("altitude_m")), "g", "m")),
            ("Assumed mass", measurement(row.get("mass_kg", config.get("mass_kg")), "g", "kg")),
            ("Geometry", geometry),
            ("Required angle of attack", measurement(row.get("alpha_deg"), ".3f", "°")),
            ("Lift (N)", metric(row.get("lift_N"), ".2f")),
            ("Cl", metric(row.get("CL"), ".5f")),
            ("Estimated drag (N)", metric(row.get("drag_est_N"), ".3f")),
            ("Cd", metric(row.get("CD_est"), ".6f")),
            ("Cl / Cd", metric(row.get("LD_est"), ".2f")),
            ("Cm", metric(row.get("Cm"), "+.4f")),
        ))
    lines = [f"# {title} Analysis", "", "## Summary", "",
             *markdown_table(("Field", "Value"), summary, text_columns=2)]
    if metadata is not None and metadata.is_file():
        lines += ["", f"[Run inputs]({report_link(metadata, path.parent)})"]
    return lines


def tools_section(tools):
    tools = list(tools)
    if not tools:
        return []
    return ["", "## Analysis tools", "", *markdown_table(("Tool", "How it was used"), tools, text_columns=2)]


def analysis_tools(out, config, models):
    from .screening import model_tag

    geometry = read_table(out / "screening" / "geometry.csv")
    meshes = read_table(out / "step-mesh" / "mesh_acceptance.csv")
    cases = {name: out / "avl" / model_tag(i, model) for i, (model, name) in enumerate(models.items(), 1)}
    step_names = {name for model, name in models.items() if model.suffix.lower() in (".step", ".stp")}
    panel_mesh = any((out / "vspaero" / model_tag(i, model) / "references.json").is_file()
                     for i, model in enumerate(models, 1))
    if meshes or panel_mesh or any(row["model"] in step_names for row in geometry):
        yield "FreeCAD", "Tessellated STEP geometry into surface meshes."
        step_names = set()
    if (out / "avl").is_dir():
        from .avl_report import avl_tools

        yield from avl_tools(cases, step_names)
        return

    full_airframe = (out / "full-airframe" / "totals.csv").is_file()
    if full_airframe and config.get("airframe_solver") == "vlm":
        yield "AeroAnalysisToolkit", "Ran the vortex-ring lattice for lift, pitching moment, and induced drag."
    elif geometry:
        yield "AeroAnalysisToolkit", "Measured model dimensions and calculated projected areas."
    elif meshes:
        yield "AeroAnalysisToolkit", "Compared mesh silhouettes against a refined STEP reference."
    screening_solvers = {row["solver"] for row in read_table(out / "screening" / "wing_polars.csv")}
    if (full_airframe and config.get("airframe_solver") == "panel"
            or any((out / "vspaero" / file).is_file() for file in ("totals.csv", "sensitivity.csv"))
            or (out / "screening" / "native_vspaero.csv").is_file() or "VSPAERO" in screening_solvers):
        yield "OpenVSP / VSPAERO", "Solved aerodynamic cases on the configured lifting surfaces or native panel mesh."
    if (out / "spanwise" / "totals.csv").is_file():
        yield "AeroSandbox", "Provided the vortex-lattice solution for spanwise loads."
    elif screening_solvers & {"AeroBuildup", "AeroSandbox VLM"}:
        yield "AeroSandbox", "Estimated forces and moments on the fitted wing."
    polar_solvers = {row["solver"] for row in read_table(out / "screening" / "airfoil_polars.csv")}
    for solver in ("XFOIL", "NeuralFoil"):
        if solver in polar_solvers:
            yield solver, "Computed two-dimensional airfoil polars for section screening."


def panel_lift_match(cases, config):
    target = config["mass_kg"] * 9.80665
    steps = {alpha: i for i, alpha in enumerate(config["alpha_deg"])}
    for low, high in zip(cases, cases[1:]):
        a, b = (float(row["alpha_deg"]) for row in (low, high))
        left, right = (float(row["lift_N"]) for row in (low, high))
        if steps[b] != steps[a] + 1 or not left <= target <= right or left == right:
            continue
        fraction = (target - left) / (right - left)
        match = {key: float(low[key]) + fraction * (float(high[key]) - float(low[key]))
                 for key in ("alpha_deg", "CL", "CD_est", "Cm", "drag_est_N") if low.get(key) and high.get(key)}
        drag = match.get("drag_est_N")
        return dict(match, lift_N=target, LD_est=target / drag if drag and drag > 0 else None)
    return {}


def summarize_models(out, config, models):
    from .screening import model_tag

    files = {key: read_table(out / filename) for key, filename in {
        "geometry": "screening/geometry.csv", "mesh": "step-mesh/mesh_acceptance.csv",
        "full": "full-airframe/totals.csv", "panel": "vspaero/totals.csv",
        "span": "spanwise/level_lift.csv", "wing": "screening/lift_targets.csv",
    }.items()}
    target = config["mass_kg"] * 9.80665
    for index, (model, name) in enumerate(models.items(), 1):
        rows = {key: [row for row in records if row["model"] == name] for key, records in files.items()}
        tag = model_tag(index, model)
        if (out / "avl").is_dir():
            from .avl_report import avl_summary

            yield avl_summary(name, out / "avl" / tag, config)
            continue

        geometry = next(iter(rows["geometry"]), {})
        base = dict(model=name, basis="CAD geometry" if geometry else "Unavailable",
                    area_m2=geometry.get("planform_silhouette_m2"), span_m=geometry.get("span_m"))
        if rows["full"]:
            from .aerodynamics import required_lift

            data = rows["full"]
            area = data[0]["ref_area_m2"]
            sweep = [{key: float(row[key]) for key in ("alpha_deg", "CL", "CD", "Cm")} for row in data]
            matched = required_lift(sweep, {"area_m2": float(area)}, config) if len(sweep) > 1 else {}
            basis = "VSPAERO" if config.get("airframe_solver") == "panel" else "Vortex-ring lattice"
            base.update(area_m2=area, span_m=data[0]["ref_span_m"], chord_m=data[0]["ref_chord_m"], basis=basis)
            base.update(lift_match_summary(matched, target))
        elif (out / "vspaero").is_dir():
            refs = read_metadata(out / "vspaero" / tag / "references.json")
            if refs:
                cases = [row for row in rows["panel"] if row.get("accepted", "True").lower() == "true"]
                basis = "Geometry only" if config.get("geometry_only") else "VSPAERO"
                base.update(area_m2=refs.get("area_m2"), span_m=refs.get("span_m"), chord_m=refs.get("mac_m"), basis=basis)
                base.update(panel_lift_match(cases, config))
        elif match := next((row for row in rows["span"] if row["solver"] == "Lifting line"), None):
            base.update(basis="Lifting line", alpha_deg=match.get("alpha_deg"), lift_N=match.get("lift_N"),
                        CL=match.get("CL"), CD_est=match.get("CD"), drag_est_N=match.get("drag_N"),
                        LD_est=match.get("L_over_D"), Cm=match.get("Cm"))
        elif match := next((row for row in rows["wing"] if float(row["tip_twist_delta_deg"]) == 0), None):
            base.update(basis="AeroBuildup", area_m2=match["wing_area_m2"], span_m=match["wing_span_m"],
                        chord_m=match["wing_mac_m"])
            base.update(lift_match_summary(match, target))
        elif rows["mesh"] and not geometry:
            base["basis"] = "STEP mesh accepted"
        yield base


def lift_match_summary(match, target):
    angle = match.get("alpha_to_match_lift_deg")
    return dict(alpha_deg=angle, lift_N=target if angle not in (None, "") else None,
                CL=match.get("CL_required") if angle not in (None, "") else None,
                CD_est=match.get("CD_at_required_lift"),
                drag_est_N=match.get("wing_drag_at_required_lift_N"), LD_est=match.get("wing_L_over_D_at_required_lift"),
                Cm=match.get("Cm_at_required_lift"))


def embed_report(path, destination):
    """Add one heading level and rebase the report's local Markdown links."""
    text = path.read_text(encoding="utf-8")

    def link(match):
        target = match[1]
        if target.startswith(("http://", "https://", "#")):
            return match[0]
        return f"]({report_link(path.parent / unquote(target), destination.parent)})"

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
    rows = list(summarize_models(out, config, models))
    metadata = None if (out / "avl").is_dir() else out / "settings_used.json"
    lines = summary_header(rows, config, path, metadata)
    lines.extend(tools_section(analysis_tools(out, config, models)))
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
    lines.extend(["", f"[Open the offline results explorer]({report_link(out / 'index.html', path.parent)})"])
    with path.open("x", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")
