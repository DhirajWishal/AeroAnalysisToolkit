"""Batch CAD, section-polar and low-order 3D aerodynamic screening."""

import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import aerosandbox as asb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from shapely.affinity import translate

from .aerodynamics import (airfoil_sweep, conditions, make_wing, normalized_foil,
                           reference, required_lift, wing_sweep)
from .geometry import fit_main_wing, geometry_metrics, load_mesh
from .viewer_geometry import save_panels, save_sections, vlm_panels

SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parent
MODEL_SUFFIXES = {".stp", ".step", ".stl"}


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def choose_models(paths):
    models = set()
    for path in paths:
        if path.is_dir():
            models.update(p.resolve() for p in path.rglob("*") if p.is_file() and p.suffix.lower() in MODEL_SUFFIXES)
        elif path.is_file() and path.suffix.lower() in MODEL_SUFFIXES:
            models.add(path.resolve())
        else:
            raise ValueError(f"Unsupported model path {path}")
    if not models:
        raise ValueError("No STEP or STL models found")
    return sorted(models, key=lambda path: (path.name.casefold(), str(path)))


def model_tag(index, model):
    stem = re.sub(r"[^\w.-]+", "-", model.stem).strip(".-") or "model"
    return f"{index:02d}-{stem}"


def vspaero_sweep(out, stations, foils, refs, config, project=None, sets=(0, -1)):
    root = Path(config["openvsp"])
    vsp_python = config["openvsp_python"]
    solver = root / ("vspaero.exe" if os.name == "nt" else "vspaero")
    if not solver.is_file() or not vsp_python or not shutil.which(vsp_python[0]):
        return [], "OpenVSP or its matching Python launcher is unavailable"
    atmosphere = conditions(config)
    speed = config["speed_m_s"]
    job = dict(
        angles=config["alpha_deg"], refs=refs, speed=speed,
        mach=float(speed / atmosphere.speed_of_sound()), density=float(atmosphere.density()),
        reynolds=float(speed * refs["mac_m"] / atmosphere.kinematic_viscosity()),
    )
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="aero-vsp-", ignore_cleanup_errors=True) as temporary:
        work = Path(temporary)
        if project:
            job.update(project=str(project), thick_set=sets[0], thin_set=sets[1])
        else:
            foil_files = []
            for index, foil in enumerate([foils[0], *foils, foils[-1]]):
                filename = f"section-{index}.dat"
                np.savetxt(work / filename, foil.coordinates, fmt="%.9f", header=foil.name, comments="")
                foil_files.append(filename)
            job.update(stations=stations.tolist(), foil_files=foil_files)
        (work / "job.json").write_text(json.dumps(job), encoding="utf-8")
        command = [*vsp_python, str(SOURCE / "vsp_worker.py"), str(root)]
        with (out / "solver.log").open("w", encoding="utf-8") as log:
            try:
                process = subprocess.run(command, cwd=work, stdout=log, stderr=subprocess.STDOUT,
                                         timeout=300, check=False)
            except (OSError, subprocess.TimeoutExpired) as error:
                return [], f"VSPAERO failed ({error})"
        for filename in ("job.json", "wing.vsp3", "wing.polar", "wing.vspgeom", "wing.vkey", "wing.csf"):
            if (work / filename).is_file():
                shutil.copyfile(work / filename, out / filename)
        if process.returncode or not (out / "wing.polar").is_file():
            return [], f"VSPAERO returned {process.returncode}; see {out.name}/solver.log"
    try:
        lines = (out / "wing.polar").read_text(encoding="ascii").splitlines()
        headers = next(line.split() for line in lines if {"AoA", "CLi", "CDi", "CMiy"}.issubset(line.split()))
        rows = []
        for line in lines:
            tokens = line.split()
            if len(tokens) != len(headers):
                continue
            try:
                values = {key: float(tokens[headers.index(key)]) for key in ("AoA", "CLi", "CDi", "CMiy")}
            except ValueError:
                continue
            rows.append(dict(solver="VSPAERO", alpha_deg=values["AoA"], CL=values["CLi"],
                             CD=values["CDi"], Cm=values["CMiy"]))
        by_angle = {round(row["alpha_deg"], 6): row for row in rows}
        paired = [by_angle[round(angle, 6)] for angle in config["alpha_deg"]]
        if not all(np.isfinite([row["CL"], row["CD"], row["Cm"]]).all() for row in paired):
            raise ValueError("nonfinite aerodynamic coefficients")
    except (StopIteration, KeyError, ValueError) as error:
        return [], f"VSPAERO polar could not be validated ({error}); see {out.name}/wing.polar"
    return paired, f"VSPAERO returned {len(paired)} operating points"


def plot_results(out, shapes, projections, wing_rows, airfoil_rows):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    for index, (name, (top, side)) in enumerate(shapes.items()):
        for ax, geometry in zip(axes[:2], (top, side)):
            polygons = list(geometry.geoms) if hasattr(geometry, "geoms") else [geometry]
            color = colors[index % len(colors)]
            for i, polygon in enumerate(polygons):
                if polygon.geom_type == "Polygon":
                    ax.plot(*polygon.exterior.xy, color=color, lw=1, label=name if i == 0 else None)
        rows = [r for r in projections if r["model"] == name]
        axes[2].plot([r["alpha_deg"] for r in rows], [r["frontal_m2"] for r in rows], "o-", label=name)
    for ax, title, xlabel, ylabel in zip(axes, ("Plan view", "Side view", "Frontal silhouette"),
                                        ("Aft from model nose, m", "Aft from model nose, m", "Angle of attack, deg"),
                                        ("Span, m", "Up, m", "Projected area, m²")):
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.grid(alpha=0.25)
    for ax in axes[:2]:
        ax.set_aspect("equal")
    axes[2].legend(fontsize=7)
    fig.savefig(out / "cad_comparison.png", dpi=160)
    plt.close(fig)
    for data, basename, names in ((wing_rows, "wing_predictions", ("model", "solver")),
                                   (airfoil_rows, "section_polars", ("foil", "solver"))):
        if not data:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
        variants = dict.fromkeys(tuple(row[k] for k in names) for row in data)
        for name, solver in variants:
            selected = sorted((r for r in data if r[names[0]] == name and r["solver"] == solver
                               and r.get("tip_twist_delta_deg", 0) == 0), key=lambda r: r["alpha_deg"])
            if selected:
                label = name + " / " + solver
                lift = [r["CL"] for r in selected]
                axes[0].plot([r["alpha_deg"] for r in selected], lift, ".-", label=label)
                axes[1].plot(lift, [r["CD"] for r in selected], ".-")
        axes[0].set(xlabel="Angle of attack, deg", ylabel="Lift coefficient")
        axes[1].set(xlabel="Lift coefficient", ylabel="Drag coefficient")
        if basename == "wing_predictions":
            axes[1].set_title("VLM and VSPAERO curves show induced drag")
        for ax in axes:
            ax.grid(alpha=0.25)
        axes[0].legend(fontsize=6)
        fig.savefig(out / f"{basename}.png", dpi=160)
        plt.close(fig)


def make_report(out, config, geometry, level, checks):
    lines = [
        "# CAD and aerodynamic screening", "",
        f"Speed {config['speed_m_s']:g} m/s. Mass assumption {config['mass_kg']:g} kg. "
        f"Atmosphere altitude {config['altitude_m']:g} m. STEP deflection {config['step_deflection_mm']:g} mm "
        f"and {config['step_angular_deflection_rad']:g} rad.",
        "",
        "| CAD file | Native span (m) | Top silhouette (m²) | Frontal at 0° (m²) | Boundary edges | Nonmanifold edges |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in geometry:
        lines.append(f"| {row['model']} | {row['span_m']:.4f} | {row['planform_silhouette_m2']:.4f} | "
                     f"{row.get('frontal_zero_m2', float('nan')):.4f} | {row['boundary_edges']} | {row['nonmanifold_edges']} |")
    lines.extend(["", "## Main-wing lift screening", "",
                  "| Model | Added tip twist (°) | Required CL | AoA (°) | Wing drag (N) | Wing L/D | Cm |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for row in level:
        values = [row.get(k) for k in ("alpha_to_match_lift_deg", "wing_drag_at_required_lift_N",
                                      "wing_L_over_D_at_required_lift", "Cm_at_required_lift")]
        display = " | ".join("outside sweep" if value is None else f"{value:.3f}" for value in values)
        lines.append(f"| {row['model']} | {row['tip_twist_delta_deg']:+g} | {row['CL_required']:.3f} | {display} |")
    lines.extend(["", "Wing results use a symmetric reconstruction from closed CAD cuts. The center and rounded tip "
                  "are extrapolated. The moment reference is the fitted root quarter-chord. Lift matching is untrimmed. "
                  "The fitted wing omits the body, tail, control effects and propulsion.", "",
                  "VLM and VSPAERO use induced drag. AeroBuildup adds wing section profile drag from NeuralFoil. "
                  "Silhouette is geometric area. These estimates have no separation or whole-airframe drag validation.",
                  "", "## Tool checks", ""])
    lines.extend(f"- {line}" for line in checks)
    lines.extend(["", "## Outputs", ""])
    for label, artifact in (
        ("CAD summary", "geometry.csv"), ("Frontal-area sweep", "projections.csv"),
        ("CAD views", "cad_comparison.png"), ("Wing stations", "wing_stations.csv"),
        ("Wing polars", "wing_polars.csv"), ("Wing plots", "wing_predictions.png"),
        ("Section polars", "airfoil_polars.csv"), ("Section plots", "section_polars.png"),
        ("Equal-lift and tip-twist cases", "lift_targets.csv"),
        ("XFOIL output", "xfoil/"), ("OpenVSP/VSPAERO files and logs", "openvsp/"),
        ("Native OpenVSP project results", "native_vspaero.csv"),
    ):
        if (out / artifact).exists():
            lines.append(f"- [{label}]({artifact})")
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_screening(models, config, out, *, geometry_only=False, tip_twist_delta=(),
                  skip_xfoil=False, skip_vsp=False, no_library=False,
                  vsp_project=None, vsp_sets=(0, -1)):
    """Write screening outputs and return the data needed by the combined report."""
    out.mkdir(parents=True, exist_ok=False)
    (out / "settings_used.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    xfoil_path = Path(config["xfoil"]) if config["xfoil"] and not skip_xfoil else None
    xfoil = xfoil_path if xfoil_path and xfoil_path.is_file() else None
    probes = list(dict.fromkeys([0.0, *config["alpha_deg"]]))
    checks, metrics, projections, aero, polars, level, stations_table = [], [], [], [], [], [], []
    shapes = {}
    failures = 0
    first_reference = None
    for index, (model, name) in enumerate(models.items(), 1):
        tag = f"{model_tag(index, model)}-{model.suffix[1:].lower()}"
        print(f"Screening {name}", file=sys.stderr, flush=True)
        try:
            mesh = load_mesh(model, config)
            folder = out / model_tag(index, model)
            folder.mkdir()
            mesh.export(folder / "cad-body.stl")
            data, top, side, frontal = geometry_metrics(mesh, probes)
            x_min, _, z_min = mesh.bounds[0]
            center = mesh.bounds[:, 1].mean()
            shapes[name] = (translate(top, xoff=-x_min, yoff=-center), translate(side, xoff=-x_min, yoff=-z_min))
            metrics.append(dict(model=name, source=str(model), frontal_zero_m2=frontal[0], **data))
            projections.extend(dict(model=name, alpha_deg=alpha, frontal_m2=value)
                               for alpha, value in sorted(zip(probes, frontal)))
            if geometry_only:
                continue
            stations, sections, mismatch = fit_main_wing(mesh, config["wing_fit"])
            checks.append(f"{name}: maximum left/right section chord difference {mismatch * 1000:.2f} mm.")
            for number, row in enumerate(stations):
                stations_table.append(dict(model=name, station=number, x_le_m=row[0], y_m=row[1],
                                           z_le_m=row[2], chord_m=row[3], twist_deg=row[4],
                                           extrapolated=number in (0, len(stations) - 1)))
            foils = [normalized_foil(f"CAD section {number}", section.foil) for number, section in enumerate(sections)]
            origin = np.array([x_min, center, sections[0].leading[2]])
            save_sections(folder, [make_wing(stations, foils)], origin, measured=sections)
            for tip_delta in dict.fromkeys([0.0, *tip_twist_delta]):
                wing = make_wing(stations, foils, tip_delta)
                if tip_delta == 0:
                    save_panels(folder, "screening-vlm", vlm_panels([wing], 5, spanwise=5), origin)
                refs = reference(wing)
                scenario = dict(model=name, tip_twist_delta_deg=tip_delta, wing_area_m2=refs["area_m2"],
                                wing_span_m=refs["span_m"], wing_mac_m=refs["mac_m"])
                prediction = wing_sweep(wing, refs, config, use_vlm=tip_delta == 0)
                level.append(dict(**scenario, **required_lift(
                    [r for r in prediction if r["solver"] == "AeroBuildup"], refs, config,
                )))
                if tip_delta == 0:
                    if first_reference is None:
                        first_reference = refs
                    representative = int(np.argmin(np.abs(np.asarray(config["wing_fit"]["stations_fraction"]) - 0.55)))
                    foil_rows, status = airfoil_sweep(foils[representative], sections[representative].chord,
                                                      config, xfoil, out / "xfoil" / tag)
                    polars.extend(dict(foil=name, **r) for r in foil_rows)
                    checks.append(f"{name}: {'XFOIL skipped' if skip_xfoil else status}.")
                    if xfoil_path and not any(r["solver"] == "XFOIL" for r in foil_rows):
                        failures += 1
                    if skip_vsp or not config["openvsp"]:
                        checks.append(f"{name}: VSPAERO skipped.")
                    else:
                        vsp_rows, status = vspaero_sweep(out / "openvsp" / tag, stations, foils, refs, config)
                        prediction.extend(vsp_rows)
                        checks.append(f"{name}: {status}.")
                        if not vsp_rows:
                            failures += 1
                aero.extend(dict(**scenario, **r) for r in prediction)
        except Exception as error:
            failures += 1
            checks.append(f"{name}: {type(error).__name__}: {error}")
            print(f"  {type(error).__name__}: {error}", file=sys.stderr, flush=True)
    if first_reference and not no_library and config["airfoil_folder"]:
        folder = Path(config["airfoil_folder"])
        library = sorted(folder.glob("*.dat"))
        if not library:
            checks.append(f"No optional airfoil library files found in `{folder.resolve()}`.")
        for foil_path in library:
            try:
                foil = asb.Airfoil(name=foil_path.stem, coordinates=str(foil_path)).normalize().repanel(81)
                foil_rows, status = airfoil_sweep(foil, first_reference["mac_m"], config, xfoil,
                                                  out / "xfoil" / f"library-{foil_path.stem}")
                polars.extend(dict(foil=foil_path.stem, **r) for r in foil_rows)
                checks.append(f"{foil_path.stem} library comparison: {status}.")
                if xfoil_path and not any(r["solver"] == "XFOIL" for r in foil_rows):
                    failures += 1
            except (OSError, TypeError, ValueError) as error:
                checks.append(f"{foil_path.stem} library comparison failed ({error}).")
                failures += 1
    if vsp_project and first_reference:
        rows, status = vspaero_sweep(out / "openvsp" / "native-project", None, None, first_reference,
                                     config, vsp_project.resolve(), vsp_sets)
        checks.append(f"{vsp_project.name}: {status}. Native model uses the first fitted wing's references.")
        write_csv(out / "native_vspaero.csv", rows)
        if not rows:
            failures += 1
    for filename, rows in (("geometry.csv", metrics), ("projections.csv", projections),
                           ("wing_stations.csv", stations_table), ("wing_polars.csv", aero),
                           ("airfoil_polars.csv", polars), ("lift_targets.csv", level)):
        write_csv(out / filename, rows)
    if shapes:
        plot_results(out, shapes, projections, aero, polars)
    make_report(out, config, metrics, level, checks)
    return dict(geometry=metrics, projections=projections, level=level, stations=stations_table,
                checks=checks, failures=failures)
