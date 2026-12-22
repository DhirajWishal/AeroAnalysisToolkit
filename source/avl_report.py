"""Build AVL reports from saved solver tables and figures."""

from datetime import UTC, datetime
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from .run_report import embed_report, markdown_table, metric, read_metadata, read_table, report_link, summary_header, tools_section


def cruise_rows(folder):
    return [row for row in read_table(folder / "cruise_sensitivity.csv") if row["case"] == "cruise"]


def avl_summary(name, folder, config):
    refs = read_metadata(folder / "references.json")
    cruises = cruise_rows(folder)
    basis = "Geometry only" if refs and config.get("geometry_only") else "AVL unavailable"
    if cruises:
        cruise = cruises[-1]
        basis = f"AVL {cruise['grid']} · untrimmed"
    else:
        cruise = {}
    summary = dict(cruise, model=name, basis=basis, area_m2=refs.get("area_m2"), span_m=refs.get("span_m"),
                   chord_m=refs.get("mac_m"))
    summary.update({key: refs[key] for key in ("speed_m_s", "altitude_m", "mass_kg", "analysis_started_at")
                    if key in refs})
    if "analysis_started_at" not in summary and not config.get("analysis_started_at"):
        artifact = folder / ("cruise_sensitivity.csv" if cruises else "references.json")
        if artifact.is_file():
            saved_at = datetime.fromtimestamp(artifact.stat().st_mtime, UTC)
            summary.update(analysis_started_at=saved_at.isoformat(timespec="seconds"), timestamp_from_result=True)
    return summary


def avl_tools(cases, step_names):
    fitted = {name: folder for name, folder in cases.items() if (folder / "references.json").is_file()}
    if fitted.keys() & step_names:
        yield "FreeCAD", "Tessellated the STEP exterior for section extraction and projection checks."
    if fitted:
        yield "AeroAnalysisToolkit", "Fit the lifting surfaces and equivalent body from the input geometry."

    solved = False
    versions = set()
    calibration = []
    for folder in fitted.values():
        calibration.extend(read_table(folder / "section_calibration.csv"))
        if cruises := cruise_rows(folder):
            solved = True
            log = folder / cruises[-1]["grid"] / "solver.log"
            if log.is_file():
                with log.open(encoding="ascii", errors="replace") as stream:
                    for line in stream:
                        if version := re.search(r"Athena Vortex Lattice.*Version\s+(\d+(?:\.\d+)+)", line):
                            versions.add(version[1])
                            break
                        if "Quit" in line:
                            break
    if solved:
        label = f"MIT AVL {next(iter(versions))}" if len(versions) == 1 else "MIT AVL"
        yield label, "Solved the angle sweep and the required-lift case, including loads and induced drag."
    if calibration:
        xfoil_count = sum(row["solver"] == "XFOIL" for row in calibration)
        neuralfoil_count = sum(row["solver"] == "NeuralFoil" for row in calibration)
        if xfoil_count:
            yield "XFOIL", f"Computed viscous section polars and supplied the calibration at {xfoil_count} stations."
        elif any("panels (XFOIL" in row.get("xfoil_status", "") for row in calibration):
            yield "XFOIL", "Attempted viscous section polar sweeps at the local Reynolds and Mach numbers."
        usage = f"Computed section polars and supplied the calibration at {neuralfoil_count} stations."
        if xfoil_count:
            usage += " Covered gaps in the XFOIL polars."
        yield "NeuralFoil", usage


def results_table(rows, label, columns):
    return markdown_table((label, *(heading for _, heading, _ in columns)), (
        (name, *(metric(row.get(key), spec) for key, _, spec in columns)) for name, row in rows
    ))


def avl_data_files(folders):
    folders = tuple(folders)
    attachments = {}
    for folder in folders:
        paths = [folder / filename for filename in (
            "references.json", "drag_assumptions.json", "cruise_sensitivity.csv", "polar.csv",
            "fitted_sections.csv", "section_calibration.csv", "section_polars.csv",
            "xfoil_comparison.csv", "airfoil_comparison.csv", "projection_comparison.csv",
            "planform_fits.csv",
        )]
        if cruises := cruise_rows(folder):
            grid = folder / cruises[-1]["grid"]
            paths.extend(grid / filename for filename in ("cruise-strips.txt", "cruise-stability.txt"))
        prefix = f"{folder.name}-" if len(folders) > 1 else ""
        attachments.update((prefix + path.name, path) for path in paths if path.is_file())
    return attachments


def fitted_data(folder, heading):
    sections = (
        ("Fitted CAD sections", "fitted_sections.csv", "Surface", "surface", (
            ("x_m", "X (m)", ".4f"), ("y_m", "Y (m)", ".4f"), ("z_m", "Z (m)", ".4f"),
            ("chord_m", "Chord (m)", ".4f"), ("twist_deg", "Twist (°)", "+.3f"),
        )),
        ("Section calibration", "section_calibration.csv", "Surface / solver", "solver", (
            ("station", "Station", ".0f"), ("y_m", "Y (m)", ".4f"), ("reynolds", "Re", ",.0f"),
            ("xfoil_panels", "XFOIL panels", ".0f"), ("claf", "CLAF", ".4f"),
            ("incidence_delta_deg", "Δ incidence (°)", "+.3f"), ("camber_delta", "Δ camber", "+.4f"),
            ("cl_min", "Min CL", ".3f"), ("cl_max", "Max CL", ".3f"),
        )),
        ("Section drag comparison", "xfoil_comparison.csv", "Surface", "surface", (
            ("reynolds", "Re", ",.0f"), ("CL", "CL", ".4f"), ("XFOIL_CD", "XFOIL CD", ".6f"),
            ("NeuralFoil_CD", "NeuralFoil CD", ".6f"),
        )),
        ("Airfoil station comparison", "airfoil_comparison.csv", "Y (m)", "y_m", (
            ("cad_thickness_pct", "STEP t/c (%)", ".2f"), ("nominal_thickness_pct", "Nominal t/c (%)", ".2f"),
            ("camber_rms_vs_nominal_pct_chord", "Camber RMS vs. nominal (% chord)", ".3f"),
            ("thickness_rms_vs_earlier_pct_chord", "Thickness RMS vs. earlier (% chord)", ".4f"),
            ("camber_rms_vs_earlier_pct_chord", "Camber RMS vs. earlier (% chord)", ".4f"),
        )),
    )
    for title, filename, label, key, columns in sections:
        if rows := read_table(folder / filename):
            columns = tuple(column for column in columns if any(row.get(column[0]) for row in rows))
            if not columns:
                continue
            if key == "solver":
                labels = ((" / ".join(filter(None, (row.get("surface"), row.get("solver")))), row) for row in rows)
            elif key == "y_m":
                labels = ((metric(row.get(key), ".4f"), row) for row in rows)
            else:
                labels = ((row.get(key, "—"), row) for row in rows)
            yield from ["", f"{heading} {title}", "", *results_table(labels, label, columns)]


def avl_details(cases, destination, config, failures=(), level=2):
    def chart(folder, heading, title, label, filename):
        path = folder / filename
        return ["", f"{heading} {title}", "", f"![{label}]({report_link(path, destination.parent)})"] if path.is_file() else []

    lines, appendix = [], []
    heading = "#" * level
    for name, folder in cases.items():
        refs = read_metadata(folder / "references.json")
        if not refs:
            continue
        subsection = heading + "#"
        if len(cases) > 1:
            appendix += ["", f"{subsection} {name}", "", "The following data are for this model."]
            subsection += "#"
        for title, label, filename in (
            ("Angle-of-attack sweep", "Lift, pitching moment and drag by angle of attack", "polar.png"),
            ("CAD planform fit", "CAD and aerodynamic planform overlay", "planform_fit.png"),
            ("Airfoil comparison", "Extracted CAD section and nominal airfoil", "airfoil_comparison.png"),
            ("Projection checks", "Top and side silhouette overlays", "projection_comparison.png"),
        ):
            title = f"{name} · {title}" if len(cases) > 1 else title
            lines.extend(chart(folder, heading, title, label, filename))
        cruises = cruise_rows(folder)
        if cruises:
            best = cruises[-1]
            grid = best["grid"]
            columns = (("vortices", "Vortices", ",.0f"), ("fit_difference_pct", "Planform difference (%)", ".3f"),
                       ("alpha_deg", "AoA (°)", ".3f"),
                       ("CL", "CL", ".5f"), ("Cm", "Cm", "+.5f"), ("CD_induced", "Induced CD", ".6f"),
                       ("drag_est_N", "Drag (N)", ".3f"), ("LD_est", "L/D", ".2f"))
            lattice_rows = [(row["grid"], {"fit_difference_pct": refs.get("fit_difference_pct"), **row})
                            for row in cruises]
            appendix += ["", f"{subsection} Lattice and stability", "",
                         *results_table(lattice_rows, "Lattice", columns)]
            if fits := read_table(folder / "planform_fits.csv"):
                limits = ", ".join(f"{row['grid']} < {float(row['fit_limit_pct']):g}%" for row in fits)
                appendix += ["", f"Planform acceptance limits are {limits}. The percentage measures the area present "
                             "in only one of the fitted and CAD top-view outlines, divided by CAD planform area."]
            stability = [(label, metric(best[key], spec)) for key, label, spec in (
                ("CLa_per_rad", "dCL/dα (1/rad)", "+.3f"), ("Cma_per_rad", "dCm/dα (1/rad)", "+.3f"),
                ("Xnp_m", "Neutral point aft of nose (m)", ".3f"),
            ) if best.get(key)]
            trim = next((row for row in read_table(folder / "cruise_sensitivity.csv")
                         if row["grid"] == grid and row["case"] == "trim"), None)
            if trim:
                stability += [("Trim angle (°)", metric(trim["alpha_deg"], ".3f")),
                              ("Trim elevator (°)", metric(trim["elevator_deg"], "+.3f"))]
            if stability:
                appendix += ["", *markdown_table(("Finest lattice", "Value"), stability)]
            appendix += ["", ("Pitch moments use the supplied CG." if config.get("avl_cg_m") is not None else
                              "Pitch moments use a provisional reference. Static margin requires the installed CG.")]

            components = (("CD_induced", "Induced"), ("CD_profile", "Wing profile"), ("CD_body_est", "Body"),
                          ("CD_other_est", "Other wetted surfaces"), ("CD_est", "Total"))
            appendix += ["", f"{subsection} Cruise drag breakdown", "",
                         *markdown_table(("Component", "CD"), ((label, metric(best.get(key), ".6f"))
                                                               for key, label in components)), "",
                         "The attached-flow estimate omits separation, junction pressure drag, and propulsion effects."]
            drag_inputs = read_metadata(folder / "drag_assumptions.json")
            areas = [(label, metric(drag_inputs[key], ".5f")) for key, label in (
                ("wing_wetted_m2", "Wing"), ("body_wetted_m2", "Body"), ("other_wetted_m2", "Other"),
            ) if key in drag_inputs]
            if areas:
                appendix += ["", *markdown_table(("Wetted surface", "Area (m²)"), areas)]

        appendix += ["", f"{subsection} CAD reference data", ""]
        entries = [(label, metric(refs[key], spec)) for key, label, spec in (
            ("span_m", "Span (m)", ".3f"), ("area_m2", "Reference area (m²)", ".5f"),
            ("mac_m", "Reference chord (m)", ".5f"), ("fit_difference_pct", "Planform difference (%)", ".3f"),
            ("source_triangles", "Fitting mesh triangles", ",.0f"),
            ("tail_cant_deg", "V-tail cant (°)", ".2f"),
            ("mach", "Mach number", ".4f"), ("q_pa", "Dynamic pressure (Pa)", ".3f"),
        ) if key in refs]
        if moment := refs.get("moment_xyz_m"):
            entries.append(("Moment reference X, Y, Z (m)", ", ".join(metric(value, ".4f") for value in moment)))
        appendix.extend(markdown_table(("Reference", "Value"), entries))

        if cruises:
            sweep = read_table(folder / "polar.csv")
            if sweep:
                columns = (("CL", "CL", ".5f"), ("Cm", "Cm", "+.5f"), ("lift_N", "Lift (N)", ".2f"),
                           ("CD_induced", "Induced CD", ".6f"), ("drag_est_N", "Drag (N)", ".3f"),
                           ("LD_est", "L/D", ".2f"))
                appendix += ["", f"{subsection} Angle-of-attack sweep data", "",
                             *results_table(((f"{float(row['alpha_deg']):g}", row) for row in sweep), "AoA (°)", columns)]
                if any(not row.get("drag_est_N") for row in sweep):
                    appendix += ["", "Dashes in drag and L/D indicate a gap in section-polar coverage."]

        appendix.extend(fitted_data(folder, subsection))

        projections = read_table(folder / "projection_comparison.csv")
        if projections:
            differences = {}
            for row in projections:
                differences.setdefault(row["comparison"], {})[row["view"]] = row["difference_pct"]
            appendix += ["", f"{subsection} Projection check data", "",
                         *results_table(differences.items(), "Compared geometry", (
                             ("top", "Top Δ (%)", ".5g"), ("side", "Side Δ (%)", ".5g"),
                         ))]
    if failures:
        lines += ["", f"{heading} Incomplete AVL cases", "", *(f"- {message}" for message in failures)]
    if appendix:
        lines += ["", f"{heading} Appendix", "", "Supporting data for the AVL analysis.", *appendix]
        if avl_data_files(cases.values()):
            lines += ["", f"{heading}# Full-resolution datasets", "",
                      "Open the PDF attachment panel for the original datasets, including full section polars and strip loads when available."]
    return "\n".join(lines).strip() + "\n"


def regenerate_avl_report(directory):
    """Regenerate the reports in a saved AVL run directory without running a solver."""
    from .html_report import write_html_report
    from .pdf_report import render_pdf
    from .screening import model_tag

    directory = directory.resolve()
    if not directory.is_dir():
        raise ValueError(f"The saved run directory does not exist ({directory})")
    avl = directory / "avl" if (directory / "avl").is_dir() else directory
    settings_path = directory / "settings_used.json"
    settings = read_metadata(settings_path)
    manifest = read_metadata(directory / "run.json")
    def saved_case(path):
        return ((path / "references.json").is_file()
                and ((path / "cruise_sensitivity.csv").is_file() or any(path.glob("airframe-*.avl"))))

    case_paths = [avl] if saved_case(avl) else sorted(path for path in avl.iterdir() if saved_case(path))
    if not case_paths:
        raise ValueError(f"No saved AVL runs found in {avl} or its case directories")
    cases = {}
    for path in case_paths:
        refs = read_metadata(path / "references.json")
        raw_name = refs.get("step_file", "")
        name = Path(raw_name).name if raw_name else path.name
        cases[name] = path
    if manifest.get("models") and avl != case_paths[0]:
        cases = {model["name"]: avl / model_tag(i, Path(model["path"]))
                 for i, model in enumerate(manifest["models"], 1)}
    run_settings = settings
    if not settings:
        settings_path = case_paths[0] / "references.json"
        settings = read_metadata(settings_path)
    md, pdf = directory / "REPORT.md", directory / "REPORT.pdf"
    rows = [avl_summary(name, path, run_settings) for name, path in cases.items()]
    header = summary_header(rows, settings, md, None)
    step_names = {name for name in cases if Path(name).suffix.lower() in (".step", ".stp")}
    header.extend(tools_section(avl_tools(cases, step_names)))
    failures = manifest.get("stages", {}).get("avl", {}).get("failure_count", 0)
    notes = [f"{failures} AVL model run(s) reported errors."] if failures else []
    sections = ["\n".join(header)]
    mesh_report = directory / "step-mesh" / "REPORT.md"
    if mesh_report.is_file():
        sections.append(embed_report(mesh_report, md))
    sections.append(avl_details(cases, md, settings, notes))
    sections.append("[Open the offline results explorer](index.html)")
    contents = "\n\n".join(sections)
    # Stage both formats beside their destinations so the PDF's local links stay relative to the run.
    with NamedTemporaryFile(dir=directory, suffix=".md", delete=False) as stream:
        draft_md = Path(stream.name)
        draft_pdf = draft_md.with_suffix(".pdf")
    try:
        draft_md.write_text(contents, encoding="utf-8")
        render_pdf(draft_md, draft_pdf, attachments=avl_data_files(cases.values()))
        draft_pdf.replace(pdf)
        draft_md.replace(md)
    finally:
        draft_md.unlink(missing_ok=True)
        draft_pdf.unlink(missing_ok=True)
    models = {Path(model["path"]): model["name"] for model in manifest.get("models", [])}
    if not models:
        models = {Path(path): Path(path).name for path in settings.get("models", [])}
    write_html_report(directory, md, pdf, settings, models, {"avl": failures}, avl_cases=cases)
    return pdf
