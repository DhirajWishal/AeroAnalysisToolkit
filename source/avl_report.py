"""Build AVL reports from saved solver tables and figures."""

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
    return dict(cruise, model=name, basis=basis, area_m2=refs.get("area_m2"), span_m=refs.get("span_m"))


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


def avl_details(cases, destination, config, failures=(), level=2):
    def files(folder, *entries):
        links = []
        for label, filename in entries:
            path = folder / filename
            if path.is_file():
                markup = "!" if path.suffix == ".png" else ""
                links.append(f"{markup}[{label}]({report_link(path, destination.parent)})")
        return " · ".join(links)

    lines = []
    heading = "#" * level
    for name, folder in cases.items():
        refs = read_metadata(folder / "references.json")
        if not refs:
            continue
        if len(cases) > 1:
            lines += ["", f"{heading} {name}", ""]
        subsection = heading + "#" if len(cases) > 1 else heading
        cruises = cruise_rows(folder)
        if cruises:
            best = cruises[-1]
            grid = best["grid"]
            columns = (("vortices", "Vortices", ",.0f"), ("alpha_deg", "AoA (°)", ".3f"),
                       ("CL", "CL", ".5f"), ("Cm", "Cm", "+.5f"), ("CD_induced", "Induced CD", ".6f"),
                       ("drag_est_N", "Drag (N)", ".3f"), ("LD_est", "L/D", ".2f"))
            lines += ["", f"{subsection} Lattice and stability", "",
                      *results_table(((row["grid"], row) for row in cruises), "Lattice", columns)]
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
                lines += ["", *markdown_table(("Finest lattice", "Value"), stability)]
            lines += ["", ("Pitch moments use the supplied CG." if config.get("avl_cg_m") is not None else
                           "Pitch moments use a provisional reference. Static margin requires the installed CG."),
                      "", files(folder, ("Lattice CSV", "cruise_sensitivity.csv"),
                                ("Native stability", f"{grid}/cruise-stability.txt"),
                                ("AVL geometry", f"airframe-{grid}.avl"), ("Solver log", f"{grid}/solver.log"))]

            sweep = read_table(folder / "polar.csv")
            if sweep:
                columns = (("CL", "CL", ".5f"), ("Cm", "Cm", "+.5f"), ("lift_N", "Lift (N)", ".2f"),
                           ("CD_induced", "Induced CD", ".6f"), ("drag_est_N", "Drag (N)", ".3f"),
                           ("LD_est", "L/D", ".2f"))
                lines += ["", f"{subsection} Angle-of-attack sweep", "",
                          files(folder, ("Lift, pitching moment and drag by angle of attack", "polar.png")), "",
                          *results_table(((f"{float(row['alpha_deg']):g}", row) for row in sweep), "AoA (°)", columns),
                          "", files(folder, ("Sweep CSV", "polar.csv"),
                                    ("Cruise strip loads", f"{grid}/cruise-strips.txt"))]
                if any(not row.get("drag_est_N") for row in sweep):
                    lines += ["", "Dashes in drag and L/D indicate a gap in section-polar coverage."]

            components = (("CD_induced", "Induced"), ("CD_profile", "Wing profile"), ("CD_body_est", "Body"),
                          ("CD_other_est", "Other wetted surfaces"), ("CD_est", "Total"))
            lines += ["", f"{subsection} Cruise drag breakdown", "",
                      *markdown_table(("Component", "CD"), ((label, metric(best.get(key), ".6f"))
                                                            for key, label in components)), ""]
            lines += ["The attached-flow estimate omits separation, junction pressure drag, and propulsion effects.",
                      "", files(folder, ("Drag inputs", "drag_assumptions.json"), ("Section polars", "section_polars.csv"),
                                ("Section calibration", "section_calibration.csv"),
                                ("Section drag comparison", "xfoil_comparison.csv"))]

        lines += ["", f"{subsection} CAD fit", ""]
        entries = [(label, metric(refs[key], spec)) for key, label, spec in (
            ("span_m", "Span (m)", ".3f"), ("area_m2", "Reference area (m²)", ".5f"),
            ("mac_m", "Reference chord (m)", ".5f"), ("fit_difference_pct", "Planform difference (%)", ".3f"),
            ("source_triangles", "Fitting mesh triangles", ",.0f"),
            ("tail_cant_deg", "V-tail cant (°)", ".2f"),
        ) if key in refs]
        if moment := refs.get("moment_xyz_m"):
            entries.append(("Moment reference X, Y, Z (m)", ", ".join(metric(value, ".4f") for value in moment)))
        lines += [*markdown_table(("Reference", "Value"), entries), "",
                  files(folder, ("Fitted sections", "fitted_sections.csv"), ("Reference inputs", "references.json"),
                        ("Planform fit", "planform_fit.png")), ""]
        if not cruises:
            lines += [files(folder, ("AVL geometry", "airframe-medium.avl"))]

        profiles = read_table(folder / "airfoil_comparison.csv")
        if profiles:
            columns = (("cad_thickness_pct", "STEP thickness"), ("nominal_thickness_pct", "Nominal thickness"),
                       ("camber_rms_vs_nominal_pct_chord", "Camber RMS vs. nominal"),
                       ("camber_rms_vs_earlier_pct_chord", "Camber RMS vs. earlier CAD"))
            ranges = []
            for key, label in columns:
                values = [float(row[key]) for row in profiles if row.get(key)]
                if values:
                    digits = ".4f" if max(values) < .1 else ".2f"
                    low, high = format(min(values), digits), format(max(values), digits)
                    ranges.append((label, low if low == high else f"{low}–{high}"))
            lines += ["", f"{subsection} Airfoil comparison", "",
                      files(folder, ("Extracted CAD section and nominal airfoil", "airfoil_comparison.png")), "",
                      *markdown_table(("Measured across extracted stations", "% of chord"), ranges), "",
                      files(folder, ("Section comparison CSV", "airfoil_comparison.csv"))]

        projections = read_table(folder / "projection_comparison.csv")
        if projections:
            differences = {}
            for row in projections:
                differences.setdefault(row["comparison"], {})[row["view"]] = row["difference_pct"]
            lines += ["", f"{subsection} Projection checks", "",
                      files(folder, ("Top and side silhouette overlays", "projection_comparison.png")), "",
                      *results_table(differences.items(), "Compared geometry", (
                          ("top", "Top Δ (%)", ".5g"), ("side", "Side Δ (%)", ".5g"),
                      )), "", files(folder, ("Projection CSV", "projection_comparison.csv"))]
    if failures:
        lines += ["", f"{heading} Incomplete AVL cases", "", *(f"- {message}" for message in failures)]
    return "\n".join(lines).strip() + "\n"


def regenerate_avl_report(directory):
    """Regenerate the reports in a saved AVL run directory without running a solver."""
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
    if not settings:
        settings_path = case_paths[0] / "references.json"
        settings = read_metadata(settings_path)
    md, pdf = directory / "REPORT.md", directory / "REPORT.pdf"
    rows = [avl_summary(name, path, settings) for name, path in cases.items()]
    header = summary_header(rows, settings, md, settings_path, aerodynamic=not settings.get("geometry_only"))
    step_names = {name for name in cases if Path(name).suffix.lower() in (".step", ".stp")}
    header.extend(tools_section(avl_tools(cases, step_names)))
    failures = manifest.get("stages", {}).get("avl", {}).get("failure_count", 0)
    notes = [f"{failures} AVL model run(s) reported errors."] if failures else []
    sections = ["\n".join(header)]
    mesh_report = directory / "step-mesh" / "REPORT.md"
    if mesh_report.is_file():
        sections.append(embed_report(mesh_report, md))
    sections.append(avl_details(cases, md, settings, notes))
    contents = "\n\n".join(sections)
    # Stage both formats beside their destinations so the PDF's local links stay relative to the run.
    with NamedTemporaryFile(dir=directory, suffix=".md", delete=False) as stream:
        draft_md = Path(stream.name)
        draft_pdf = draft_md.with_suffix(".pdf")
    try:
        draft_md.write_text(contents, encoding="utf-8")
        render_pdf(draft_md, draft_pdf)
        draft_pdf.replace(pdf)
        draft_md.replace(md)
    finally:
        draft_md.unlink(missing_ok=True)
        draft_pdf.unlink(missing_ok=True)
    return pdf
