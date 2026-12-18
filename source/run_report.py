"""Assemble solver reports and reserve their output paths."""

import os
from pathlib import Path
import re
from urllib.parse import quote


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
