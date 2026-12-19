"""Run MIT AVL on fitted CAD components and estimate cruise forces."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
from aerosandbox.aerodynamics.aero_3D.aero_buildup_submodels.fuselage_aerodynamics_utilities import (
    fuselage_form_factor,
)
from aerosandbox.library.aerodynamics.viscous import Cf_flat_plate

from .aerodynamics import airfoil_sweep, conditions, xfoil_sweep
from .avl_geometry import fit_outline, fit_avl_airframe
from .full_airframe import plot_planform, projected_planform
from .geometry import body_transform
from .screening import model_tag, plt, write_csv


GRIDS = {"coarse": (4, (24, 10, 8), 16), "medium": (6, (40, 16, 12), 24),
         "fine": (8, (60, 24, 16), 36)}
NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?"
SECTION_ALPHA_STEP = 0.25
NEURALFOIL_MODEL = "xxxlarge"
XFOIL_PANELS = 494  # XFOIL 6.99 caps NPAN at IQX - 6, with IQX = 500.
XFOIL_RETRY_PANELS = 279


@dataclass
class SectionPolar:
    y: float
    solver: str
    data: np.ndarray
    claf: float
    incidence_delta_deg: float
    camber_delta: float
    neuralfoil_backup: np.ndarray | None = None


def write_airframe(folder, grid, surfaces, body, refs, mach, hinge, profiles=None):
    chord_count, span_counts, body_count = GRIDS[grid]
    lines = ["Airframe CAD fit", f"{mach:.9g}", "0 0 0",
             "{area_m2:.9g} {mac_m:.9g} {span_m:.9g}".format(**refs),
             " ".join(f"{p:.9g}" for p in refs["moment_xyz_m"]), "0"]
    foil_folder = folder / "foils"
    foil_folder.mkdir(exist_ok=True)
    for index, (surface, span_count) in enumerate(zip(surfaces, span_counts)):
        span_lengths = np.linalg.norm(np.diff([section.xyz_le[1:] for section in surface.xsecs], axis=0), axis=1)
        strips = np.maximum(2, np.rint(span_count * span_lengths / span_lengths.sum()).astype(int))
        surface_profiles = profiles.get(surface.name, {}) if profiles else {}
        lines.extend(["", "SURFACE", surface.name, f"{chord_count} 1",
                      "COMPONENT", str(index + 1), "YDUPLICATE", "0"])
        for j, station in enumerate(surface.xsecs):
            # The buried wing extension uses the first exposed station's airfoil.
            polar = surface_profiles.get(j, surface_profiles.get(1))
            incidence = station.twist + (polar.incidence_delta_deg if polar else 0)
            numbers = [*station.xyz_le, station.chord, incidence]
            if j < len(strips):
                numbers.extend((strips[j], 0))
            lines.extend(["SECTION", " ".join(f"{v:.9g}" for v in numbers)])
            if index != 2:
                foil = foil_folder / f"surface-{index}-station-{j:02d}.dat"
                coordinates = station.airfoil.coordinates.copy()
                if polar:
                    x = coordinates[:, 0]
                    coordinates[:, 1] += polar.camber_delta * x * (1 - x)
                np.savetxt(foil, coordinates, fmt="%.9g", header="AVL section", comments="")
                lines.extend(["AFILE", foil.relative_to(folder).as_posix()])
                if polar:
                    lines.extend(["CLAF", f"{polar.claf:.9g}"])
            if index == 1 and hinge is not None:
                lines.extend(["CONTROL", f"elevator 1 {hinge:.9g} 0 0 0 1"])
    x, z, radius = body.T
    np.savetxt(folder / "fuselage.dat",
               np.column_stack((np.r_[x[::-1], x[1:]], np.r_[(z + radius)[::-1], (z - radius)[1:]])),
               fmt="%.9g", header="CAD equivalent-area fuselage", comments="")
    lines.extend(["", "BODY", "Fuselage", f"{body_count} 1", "BFILE", "fuselage.dat"])
    model = folder / f"airframe-{grid}.avl"
    model.write_text("\n".join(lines) + "\n", encoding="ascii")
    return model


def read_totals(path):
    fields = {name: float(value.upper().replace("D", "E"))
              for name, value in re.findall(rf"\b(\w+)\s*=\s*({NUMBER})", path.read_text(encoding="ascii"))}
    keys = ("Alpha", "CLtot", "Cmtot", "CYtot", "CDff")
    if any(key not in fields or not np.isfinite(fields[key]) for key in keys):
        raise ValueError(f"Missing or nonfinite AVL force coefficients in {path}")
    return fields


def read_strips(path):
    result, component, columns = [], None, None
    for line in path.read_text(encoding="ascii").splitlines():
        match = re.match(r"\s*Surface\s+#\s*\d+\s+(.*)", line)
        if match:
            component, columns = match[1].strip().removesuffix(" (YDUP)"), None
        fields = line.split()
        if component and {"j", "Chord", "Area", "cl"}.issubset(fields):
            columns = fields
        elif columns and fields and fields[0].isdigit() and len(fields) == len(columns):
            values = dict(zip(columns, map(float, fields)))
            result.append((component, values))
    if not result:
        raise ValueError(f"No AVL strip loads in {path}")
    return result


def run_grid(exe, folder, model, grid, angles, target, trim):
    run = folder / grid
    run.mkdir()
    cases = [(f"alpha-{index:02d}", f"A A {alpha:.9g}") for index, alpha in enumerate(angles)]
    cases.append(("cruise", f"A C {target:.9g}"))
    if trim:
        cases.append(("trim", f"A C {target:.9g}\nD1 PM 0"))
    commands = [f"LOAD {model.name}", "OPER"]
    for name, condition in cases:
        prefix = f"{grid}/{name}"
        commands.extend([condition, "X", "FT", prefix + "-forces.txt", "FS", prefix + "-strips.txt"])
    script = "\n".join([*commands, "", "QUIT", ""])
    (run / "commands.in").write_text(script, encoding="ascii")
    log = run / "solver.log"
    with log.open("w", encoding="utf-8") as stream:
        process = subprocess.run([str(exe)], cwd=folder, input=script, text=True, stdout=stream,
                                 stderr=subprocess.STDOUT, timeout=180, check=False)
    if process.returncode:
        raise ValueError(f"AVL exited with code {process.returncode}. See {log}")
    if not all((run / f"{name}-forces.txt").is_file() and (run / f"{name}-strips.txt").is_file() for name, _ in cases):
        raise ValueError(f"AVL did not write every requested force and strip file. See {log}")
    return [(name, read_totals(run / f"{name}-forces.txt"), read_strips(run / f"{name}-strips.txt"))
            for name, _ in cases]


def attached_polar(rows, solver):
    data = np.array([
        [row["alpha_deg"], row["CL"], row["CD"], row["Cm"], row.get("confidence", np.nan)]
        for row in rows if row["solver"] == solver
    ])
    if not len(data):
        return None
    data = data[np.isfinite(data[:, :4]).all(axis=1) & (data[:, 2] > 0)]
    data = data[np.argsort(data[:, 0])]
    # Split at nonconverged angles and reversals in lift. Interpolation must stay on one branch.
    breaks = np.flatnonzero((np.diff(data[:, 0]) > SECTION_ALPHA_STEP + 0.001) | (np.diff(data[:, 1]) <= 0)) + 1
    for branch in np.split(data, breaks):
        if len(branch) < 9 or not branch[0, 1] < 0 < branch[-1, 1]:
            continue
        alpha_zero = np.interp(0, branch[:, 1], branch[:, 0])
        if branch[0, 0] <= alpha_zero - 1 and branch[-1, 0] >= alpha_zero + 1:
            return branch
    return None


def calibrate_section(station, solver, data, mach):
    alpha, lift, _, moment, _ = data.T
    alpha_zero = np.interp(0, lift, alpha)
    linear = abs(alpha - alpha_zero) <= 2
    slope, intercept = np.polyfit(np.radians(alpha[linear]), lift[linear], 1)
    alpha_zero = -intercept / slope
    cm_zero = np.interp(0, lift, moment)

    # Thin-airfoil Fourier integrals for the CAD camber line. A parabolic change
    # k*x*(1-x) adds -pi*k/4 to cm and -k/2 radians to the zero-lift angle.
    theta = np.linspace(0, np.pi, 257)
    x = (1 - np.cos(theta)) / 2
    dz_dx = np.gradient(station.airfoil.local_camber(x), x, edge_order=2)
    cad_alpha_zero = np.trapezoid(dz_dx * (1 - np.cos(theta)), theta) / np.pi
    cad_cm = np.trapezoid(dz_dx * (np.cos(2 * theta) - np.cos(theta)), theta) / 2
    # AVL applies its own Prandtl–Glauert correction.
    beta = np.sqrt(1 - mach**2)
    claf = slope * beta / (2 * np.pi)
    camber_delta = (cad_cm - cm_zero * beta) * 4 / np.pi
    incidence_delta = np.degrees(cad_alpha_zero - camber_delta / 2 - alpha_zero)
    return SectionPolar(float(station.xyz_le[1]), solver, data, float(claf),
                        float(incidence_delta), float(camber_delta))


def profile_polars(surfaces, config, folder, xfoil, mach, jobs):
    profile_settings = dict(config, alpha_deg=np.arange(-10, 14 + SECTION_ALPHA_STEP, SECTION_ALPHA_STEP))
    stations = [(surface.name, index, station) for surface in surfaces[:2]
                for index, station in enumerate(surface.xsecs) if surface.name != "Main wing" or index != 0]

    def run_station(item):
        surface, index, station = item
        name = f"{surface}-{index:02d}"
        logs = folder / f"xfoil-{name.replace(' ', '-')}"
        rows, status = airfoil_sweep(station.airfoil, station.chord, profile_settings, None, logs,
                                    neuralfoil_model=NEURALFOIL_MODEL)
        neuralfoil_data = attached_polar(rows, "NeuralFoil")
        xfoil_data = None
        xfoil_panels = None
        if xfoil:
            angles = profile_settings["alpha_deg"]
            if neuralfoil_data is not None:
                alpha, lift = neuralfoil_data[:, :2].T
                # Start the increasing XFOIL sweep near zero lift so it reaches the
                # working range before it encounters angles near separation.
                low = np.interp(-0.25, lift, alpha) - SECTION_ALPHA_STEP
                high = np.interp(1.0, lift, alpha) + SECTION_ALPHA_STEP
                angles = angles[(angles >= low) & (angles <= high)]
            attempts = []
            for panels in (XFOIL_PANELS, XFOIL_RETRY_PANELS):
                xfoil_rows, status = xfoil_sweep(
                    station.airfoil, angles, rows[0]["reynolds"], mach, config["n_crit"], xfoil, logs / str(panels),
                    xfoil_panels=panels, xfoil_iterations=250, xfoil_timeout=150, xfoil_start_at=None,
                )
                attempts.append(f"{panels} panels ({status})")
                rows.extend(dict(**row, xfoil_panels=panels) for row in xfoil_rows)
                xfoil_data = attached_polar(xfoil_rows, "XFOIL")
                if xfoil_data is not None:
                    xfoil_panels = panels
                    break
            status = ", ".join(attempts)
        if xfoil_data is None and neuralfoil_data is None:
            raise ValueError(f"No continuous attached-flow polar around zero lift for {name}")
        solver, data = ("NeuralFoil", neuralfoil_data) if xfoil_data is None else ("XFOIL", xfoil_data)
        polar = calibrate_section(station, solver, data, mach)
        if xfoil_data is not None:
            polar.neuralfoil_backup = neuralfoil_data
        metadata = dict(surface=surface, station=index, y_m=polar.y)
        samples = [dict(**metadata, **row) for row in rows]
        diagnostics = dict(**metadata, solver=solver, reynolds=rows[0]["reynolds"], xfoil_panels=xfoil_panels,
                           claf=polar.claf,
                           incidence_delta_deg=polar.incidence_delta_deg, camber_delta=polar.camber_delta,
                           cl_min=data[0, 1], cl_max=data[-1, 1], xfoil_status=status)
        return polar, samples, diagnostics

    polars = {surface.name: {} for surface in surfaces[:2]}
    table, calibration = [], []
    with ThreadPoolExecutor(max_workers=min(jobs, len(stations)) if xfoil else 1) as executor:
        for polar, rows, diagnostics in executor.map(run_station, stations):
            polars[diagnostics["surface"]][diagnostics["station"]] = polar
            table.extend(rows)
            calibration.append(diagnostics)
    write_csv(folder / "section_polars.csv", table)
    write_csv(folder / "section_calibration.csv", calibration)
    return polars, table, calibration


def profile_drag(strips, polars, root_y, area):
    integral, confidence, xfoil_area, profile_area = 0.0, None, 0.0, 0.0
    for component, strip in strips:
        if component not in polars:
            continue
        y, cl = abs(strip["Yle"]), strip["cl"]
        stations = list(polars[component].values())
        ys = [station.y for station in stations]
        width = strip["Area"] / strip["Chord"]
        fraction = np.clip((y + width / 2 - root_y) / width, 0, 1) if component == "Main wing" and width else 1
        if fraction == 0 or strip["Area"] <= 0:
            continue
        j = int(np.searchsorted(ys, y))
        if j == 0 or j == len(ys):
            neighbors = [(1.0, stations[0 if j == 0 else -1])]
        else:
            ratio = (y - ys[j - 1]) / (ys[j] - ys[j - 1])
            neighbors = [(1 - ratio, stations[j - 1]), (ratio, stations[j])]
        for weight, station in neighbors:
            if weight <= 0:
                continue
            data, solver = station.data, station.solver
            if not data[0, 1] <= cl <= data[-1, 1]:
                data, solver = station.neuralfoil_backup, "NeuralFoil"
                if data is None or not data[0, 1] <= cl <= data[-1, 1]:
                    return None, None, None
            _, lift, drag, _, score = data.T
            weight_area = fraction * weight * strip["Area"]
            profile_area += weight_area
            integral += weight_area * np.interp(cl, lift, drag)
            if solver == "XFOIL":
                xfoil_area += weight_area
            else:
                value = float(np.interp(cl, lift, score))
                confidence = value if confidence is None else min(confidence, value)
    return float(integral / area), confidence, float(xfoil_area / profile_area) if profile_area else None


def body_drag(mesh, surfaces, body, refs, speed, kinematic_viscosity):
    exposed_wetted = 0
    for surface in surfaces[:2]:
        sections = surface.xsecs[1:] if surface.name == "Main wing" else surface.xsecs
        perimeter = [np.linalg.norm(np.diff(s.airfoil.coordinates, axis=0), axis=1).sum() * s.chord
                     for s in sections]
        span = np.linalg.norm(np.diff([s.xyz_le[1:] for s in sections], axis=0), axis=1)
        exposed_wetted += np.dot(np.add(perimeter[:-1], perimeter[1:]), span)
    x, _, radius = body.T
    length = np.ptp(x)
    slant = np.linalg.norm(np.diff(body, axis=0), axis=1)
    wetted_body = np.pi * np.dot(radius[:-1] + radius[1:], slant)
    other_wetted = max(0, mesh.area - exposed_wetted - wetted_body)
    form = fuselage_form_factor(fineness_ratio=length / (2 * radius.max()), ratio_of_corner_radius_to_body_width=0.5)
    cf_body = (3.46 * np.log10(speed * length / kinematic_viscosity) - 5.6) ** -2
    plate = surfaces[2]
    chord = np.mean([s.chord for s in plate.xsecs])
    cf_other = Cf_flat_plate(Re_L=speed * chord / kinematic_viscosity)
    return dict(cd_body_est=float(cf_body * form * wetted_body / refs["area_m2"]),
                cd_other_est=float(cf_other * other_wetted / refs["area_m2"]),
                wetted_body_m2=float(wetted_body), other_wetted_m2=float(other_wetted),
                sections_wetted_m2=float(exposed_wetted))


def evaluate(name, totals, strips, profiles, drag, refs, q_area, root_y):
    induced = totals["CDff"]
    if not -1e-5 <= induced < 0.4 or abs(totals["CLtot"]) > 3 or abs(totals["CYtot"]) > 0.005:
        raise ValueError(f"AVL forces failed the attached, symmetric flow check for {name}")
    if name == "trim":
        # Deflected-tail profile data are needed for a viscous trim drag estimate.
        profile, confidence, xfoil_fraction = None, None, None
    else:
        profile, confidence, xfoil_fraction = profile_drag(strips, profiles, root_y, refs["area_m2"])
    cd = None if profile is None else induced + profile + drag["cd_body_est"] + drag["cd_other_est"]
    return dict(case=name, alpha_deg=totals["Alpha"], CL=totals["CLtot"], Cm=totals["Cmtot"],
                lift_N=totals["CLtot"] * q_area, CD_induced=induced, CD_profile=profile,
                CD_body_est=drag["cd_body_est"], CD_other_est=drag["cd_other_est"], CD_est=cd,
                drag_est_N=cd * q_area if cd is not None else None,
                LD_est=totals["CLtot"] / cd if cd and cd > 0 else None,
                min_profile_confidence=confidence, elevator_deg=totals.get("elevator"),
                xfoil_profile_area_fraction=xfoil_fraction)


def xfoil_comparison(polars, strips, profiles):
    comparisons = []
    for surface, stations in profiles.items():
        station = min(stations, key=lambda index: abs(index - (max(stations) + 1) // 2))
        polar = stations[station]
        if polar.solver != "XFOIL" or polar.neuralfoil_backup is None:
            continue
        rows = [row for row in polars if row["surface"] == surface and row["station"] == station]
        xfoil, neuralfoil = polar.data, polar.neuralfoil_backup
        loads = sorted((strip["Yle"], strip["cl"]) for part, strip in strips
                       if part == surface and strip["Yle"] >= 0)
        cl = float(np.interp(polar.y, *np.asarray(loads).T))
        if not all(data[0, 1] <= cl <= data[-1, 1] for data in (xfoil, neuralfoil)):
            continue
        comparisons.append(dict(surface=surface, CL=cl, reynolds=rows[0]["reynolds"],
                                NeuralFoil_CD=float(np.interp(cl, neuralfoil[:, 1], neuralfoil[:, 2])),
                                XFOIL_CD=float(np.interp(cl, xfoil[:, 1], xfoil[:, 2]))))
    return comparisons


def analyze(model, folder, config, args):
    folder.mkdir()
    preset = config["avl_cad_fits"][model.stem]
    actual = body_transform(config["forward_axis"], config["up_axis"])
    if not np.array_equal(actual, body_transform(preset["forward_axis"], preset["up_axis"])):
        raise ValueError("CAD axes must match the AVL fit preset")
    fit_config = dict(config, step_deflection_mm=config["step_deflection_mm"] / 2,
                      step_angular_deflection_rad=config["step_angular_deflection_rad"] * 0.75)
    mesh, surfaces, body, info = fit_avl_airframe(model, fit_config, preset)
    planform = projected_planform(mesh)
    fitted = fit_outline(surfaces, body)
    plot_planform(folder, planform, fitted)
    span = float(mesh.extents[1])
    area = planform.area
    moment = config["avl_cg_m"] or [float(mesh.extents[0] / 4), 0, float(mesh.bounds[:, 2].mean())]
    if config["avl_cg_m"] is not None and not np.all((mesh.bounds[0] <= moment) & (moment <= mesh.bounds[1])):
        raise ValueError("AVL CG is outside the CAD bounds in body coordinates")
    refs = dict(area_m2=area, span_m=span, mac_m=area / span, moment_xyz_m=moment,
                wetted_m2=float(mesh.area), fit_difference_pct=100 * planform.symmetric_difference(fitted).area / area,
                **info)
    write_csv(folder / "fitted_sections.csv", [
        dict(surface=surface.name, x_m=x, y_m=y, z_m=z, chord_m=station.chord, twist_deg=station.twist)
        for surface in surfaces for station in surface.xsecs for x, y, z in [station.xyz_le]
    ])
    speed = config["speed_m_s"]
    atmosphere = conditions(config)
    mach = speed / float(atmosphere.speed_of_sound())
    viscosity = float(atmosphere.kinematic_viscosity())
    q_area = 0.5 * float(atmosphere.density()) * speed**2 * area
    target = config["mass_kg"] * 9.80665 / q_area
    hinge = config["avl_elevator_hinge"]
    grids = ("medium",) if args.skip_refinement or args.geometry_only else GRIDS
    (folder / "references.json").write_text(json.dumps(refs, indent=2) + "\n", encoding="utf-8")
    if args.geometry_only:
        write_airframe(folder, "medium", surfaces, body, refs, mach, hinge)
        return refs, target, {}, []
    if not config["avl_executable"]:
        raise ValueError("Configure avl_executable to run AVL")
    exe = Path(config["avl_executable"])
    if not exe.is_file():
        raise ValueError(f"AVL executable is unavailable at {exe}")
    if mach >= 1:
        raise ValueError("AVL section calibration requires subsonic flow")
    xfoil_path = Path(config["xfoil"]) if config["xfoil"] else None
    xfoil = xfoil_path if xfoil_path and xfoil_path.is_file() and not args.skip_xfoil else None
    profiles, section_rows, calibration = profile_polars(surfaces, config, folder, xfoil, mach, args.jobs)
    refs["section_solver_counts"] = {solver: sum(row["solver"] == solver for row in calibration)
                                     for solver in ("XFOIL", "NeuralFoil")}
    (folder / "references.json").write_text(json.dumps(refs, indent=2) + "\n", encoding="utf-8")
    models = {grid: write_airframe(folder, grid, surfaces, body, refs, mach, hinge, profiles) for grid in grids}
    drag = body_drag(mesh, surfaces, body, refs, speed, viscosity)
    (folder / "drag_assumptions.json").write_text(json.dumps(drag, indent=2) + "\n", encoding="utf-8")
    all_cases, comparison = {}, []
    for grid, avl_model in models.items():
        angles = config["alpha_deg"] if grid == list(models)[-1] else ()
        cases = run_grid(exe, folder, avl_model, grid, angles, target, hinge is not None)
        rows = [evaluate(name, total, strips, profiles, drag, refs, q_area, info["root_y_m"])
                for name, total, strips in cases]
        for row in rows:
            if row["case"] in ("cruise", "trim") and abs(row["CL"] - target) > 0.0001:
                raise ValueError(f"AVL did not reach the requested lift for the {grid} {row['case']} case")
            if row["case"] == "trim" and (row["elevator_deg"] is None or abs(row["Cm"]) > 0.0001):
                raise ValueError(f"AVL did not reach the pitching-moment constraint on the {grid} grid")
        all_cases[grid] = rows
        if grid == list(models)[-1]:
            strips = next(strips for name, _, strips in cases if name == "cruise")
            comparison = xfoil_comparison(section_rows, strips, profiles)
        cruise = next(row for row in rows if row["case"] == "cruise")
        print(f"{model.name} AVL {grid}: {cruise['alpha_deg']:.3f} deg, CL {cruise['CL']:.4f}, Cm {cruise['Cm']:+.4f}",
              file=sys.stderr, flush=True)
    write_csv(folder / "cruise_sensitivity.csv", [dict(grid=grid, **row) for grid, rows in all_cases.items()
                                                  for row in rows if row["case"] in ("cruise", "trim")])
    sweep = [row for row in all_cases[list(all_cases)[-1]] if row["case"].startswith("alpha-")]
    write_csv(folder / "polar.csv", sweep)
    write_csv(folder / "xfoil_comparison.csv", comparison)
    plot_results(folder, sweep, target)
    return refs, target, all_cases, comparison


def plot_results(folder, sweep, target):
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2), layout="constrained")
    alpha = [row["alpha_deg"] for row in sweep]
    for ax, key, label in zip(axes, ("CL", "Cm", "drag_est_N"), ("Lift coefficient", "Pitch coefficient", "Drag estimate (N)")):
        ax.plot(alpha, [row[key] for row in sweep], "o-", color="#225E7D", markersize=3)
        ax.set(xlabel="Angle of attack (deg)", ylabel=label)
        ax.grid(alpha=0.22)
    axes[0].axhline(target, color="#9B482A", linestyle="--", linewidth=0.9)
    fig.savefig(folder / "polar.png", dpi=190)
    plt.close(fig)


def describe(folder, name, config, refs, target, grids, comparison):
    prefix = folder.name
    x, y, z = refs["moment_xyz_m"]
    lines = [f"## {name}", ""]
    if grids:
        best = next(row for row in grids[list(grids)[-1]] if row["case"] == "cruise")
        drag_summary = (f" Estimated drag is **{best['drag_est_N']:.2f} N** and **L/D is {best['LD_est']:.1f}**."
                        if best["drag_est_N"] is not None else "")
        lines += [f"The finest lattice reaches the required lift with neutral controls at "
                  f"**{best['alpha_deg']:.2f}°**.{drag_summary}", ""]
    lines += [
             f"The reference area is **{refs['area_m2']:.5f} m²**, the span is **{refs['span_m']:.3f} m**, "
             f"and the reference chord is **{refs['mac_m']:.4f} m**. The moment reference is "
             f"({x:.4f}, {y:.4f}, {z:.4f}) m in nose-relative body axes. Level-flight lift at the "
             f"reference mass is **{config['mass_kg'] * 9.80665:.2f} N** with **CL = {target:.4f}**.", "",
             "### CAD fit", "",
             "The wing uses a buried centerline extension and mirrored exposed CAD sections. The fuselage is an "
             "equivalent-area slender body. The V-tail and tip endplates use separate surfaces. The endplate camber "
             "surfaces are flat plates. Small nacelle and other protrusion forces are approximated in the wetted-area buildup.", "",
             f"The fitted top silhouette has a **{refs['fit_difference_pct']:.1f}%** symmetric-difference area relative to "
             f"the CAD silhouette. Left and right exposed wing cuts differ in chord by up to "
             f"**{refs['wing_chord_mismatch_mm']:.3f} mm** and in twist by **{refs['wing_twist_mismatch_deg']:.2f}°**. "
             f"The fitted V-tail cant is **{refs['tail_cant_deg']:.2f}°**.", "",
             f"[CAD and aerodynamic planform overlay]({prefix}/planform_fit.png)", "",
             f"[CAD section measurements]({prefix}/fitted_sections.csv) · "
             f"[Reference quantities]({prefix}/references.json)"]
    if not grids:
        return lines + ["", f"[AVL geometry]({prefix}/airframe-medium.avl)"]
    finest = list(grids)[-1]
    cruise = [next(row for row in rows if row["case"] == "cruise") for rows in grids.values()]
    lines += ["", "### Cruise at required lift", "",
              "| Lattice | Angle (deg) | Cm | Induced CD | Profile CD | Drag estimate (N) | Estimated L/D |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    def metric(value, format_spec):
        return f"{value:{format_spec}}" if value is not None else "—"

    for grid, row in zip(grids, cruise):
        lines.append(f"| {grid} | {row['alpha_deg']:.3f} | {row['Cm']:+.4f} | {row['CD_induced']:.5f} | "
                     f"{metric(row['CD_profile'], '.5f')} | {metric(row['drag_est_N'], '.3f')} | "
                     f"{metric(row['LD_est'], '.2f')} |")
    if len(cruise) > 1:
        medium, fine = cruise[-2:]
        lines += ["", f"Medium-to-fine changes at equal lift are "
                  f"**{abs(fine['alpha_deg'] - medium['alpha_deg']):.3f}°** in incidence, "
                  f"**{abs(fine['Cm'] - medium['Cm']):.4f}** in Cm and "
                  f"**{abs(fine['CD_induced'] - medium['CD_induced']):.5f}** in induced CD."]
    if config["avl_elevator_hinge"] is not None:
        trimmed = next(row for row in grids[finest] if row["case"] == "trim")
        lines += ["", f"With the specified CG and a full exposed V-tail hinge at x/c = {config['avl_elevator_hinge']:.3f}, "
                  f"the linear trim solution is **{trimmed['alpha_deg']:.2f}°** incidence and "
                  f"**{trimmed['elevator_deg']:+.2f}°** elevator. Trim drag requires profile data for the deflected tail."]
    elif config["avl_cg_m"] is None:
        lines += ["", "The moment reference is provisional. A measured CG and control hinge geometry are required "
                  "to calculate a trim deflection."]
    else:
        lines += ["", "Cm is evaluated at the supplied CG with the controls neutral."]
    counts = refs["section_solver_counts"]
    lines += ["", f"XFOIL calibrated **{counts['XFOIL']}** exposed sections and NeuralFoil calibrated "
              f"**{counts['NeuralFoil']}**. Each calibration uses the section Reynolds number, flight Mach number, "
              "and the lift slope, zero-lift angle, and pitching moment near zero lift."]
    xfoil_fraction = cruise[-1]["xfoil_profile_area_fraction"]
    if xfoil_fraction is not None:
        lines += ["", f"XFOIL supplies **{xfoil_fraction:.0%}** of the area-weighted section drag lookups on the finest "
                  "cruise lattice."]
        confidence = cruise[-1]["min_profile_confidence"]
        if confidence is not None:
            lines[-1] += f" The minimum NeuralFoil confidence among the remaining lookups is **{confidence:.2f}**."
    lines += ["", "Profile drag is interpolated at AVL’s strip lift coefficients and added to the induced drag and "
              "wetted-area estimates. The drag estimate is omitted when neither attached-flow polar covers a strip."]
    if comparison:
        lines += ["", "### Sectional drag cross-check", "",
                  "Each comparison uses the local lift coefficient from the finest AVL cruise case and the Reynolds number "
              "at the middle fitted station of the corresponding surface.", "",
                  "| Section | Reynolds number | Local CL | NeuralFoil CD | XFOIL CD |",
                  "|---|---:|---:|---:|---:|"]
        lines.extend(f"| {row['surface']} | {row['reynolds']:,.0f} | {row['CL']:+.3f} | "
                     f"{row['NeuralFoil_CD']:.5f} | {row['XFOIL_CD']:.5f} |" for row in comparison)
        lines += ["", f"[Sectional cross-check data]({prefix}/xfoil_comparison.csv)"]
    lines += ["", "### Angle sweep", "",
              f"[Angle sweep]({prefix}/polar.png)", "",
              f"[Sweep data]({prefix}/polar.csv) · [Cruise mesh sensitivity]({prefix}/cruise_sensitivity.csv) · "
              f"[Section polars]({prefix}/section_polars.csv) · [Section calibration]({prefix}/section_calibration.csv) · "
              f"[Drag assumptions]({prefix}/drag_assumptions.json) · "
              f"[AVL geometry]({prefix}/airframe-{finest}.avl) · [AVL solver log]({prefix}/{finest}/solver.log)"]
    return lines


def run_avl_airframe(models, config, out, args):
    out.mkdir()
    lines = ["# CAD-derived AVL analysis", "",
             "MIT AVL 3.52 solves the coupled lifting-surface and slender-body model with section lift-slope, "
             "incidence, and camber adjustments derived from the section polars. "
             "Trefftz-plane induced drag is combined with section profile drag and a smooth-surface drag buildup. "
             "The estimates cover steady attached flow. Separation, junction pressure drag, propeller effects "
             "and flight-test validation are outside the analysis. [MIT AVL](https://web.mit.edu/drela/Public/web/avl/)", ""]
    failures = []
    for i, (model, name) in enumerate(models.items(), 1):
        folder = out / model_tag(i, model)
        try:
            result = analyze(model, folder, config, args)
            lines.extend(describe(folder, name, config, *result) + [""])
        except (OSError, ValueError, KeyError, RuntimeError, subprocess.TimeoutExpired) as error:
            failures.append(f"{name} AVL analysis failed ({error}).")
    if failures:
        lines.extend(["## Incomplete stages", "", *[f"- {message}" for message in failures], ""])
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    return len(failures)
