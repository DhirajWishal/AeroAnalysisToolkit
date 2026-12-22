"""Fast full-airframe vortex-lattice and thick-panel sweeps with span loads."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
import trimesh

from .aerodynamics import conditions, required_lift
from .bwb_geometry import fit_full_airframe
from .config import vspaero_executable
from .geometry import load_mesh, outline
from .screening import model_tag, plt, write_csv
from .vortex_ring import RingLattice
from .viewer_geometry import save_panels, save_sections

DEFAULT_BANDS = 126
DEFAULT_LATTICE_SPAN = 3
DEFAULT_LATTICE_CHORD = 8


def run_logged(command, folder, log, timeout):
    with (folder / log).open("w", encoding="utf-8") as stream:
        try:
            result = subprocess.run(command, cwd=folder, stdout=stream, stderr=subprocess.STDOUT,
                                    timeout=timeout, check=False)
        except subprocess.TimeoutExpired as error:
            raise ValueError(f"Process timed out after {timeout:g} seconds. See {folder / log}") from error
        except OSError as error:
            raise ValueError(f"{error}. See {folder / log}") from error
    if result.returncode:
        if result.returncode & 0xffffffff == 0xc0000005:
            raise ValueError(f"Solver crashed with a Windows access violation (0xC0000005). See {folder / log}")
        raise ValueError(f"Solver exited with code {result.returncode}. See {folder / log}")


def projected_planform(mesh):
    usable = mesh.nondegenerate_faces(height=1e-8) & mesh.unique_faces()
    x, y, _ = np.eye(3)
    return outline(mesh.triangles[usable], x, y)


def prepare_geometry(path, config, folder, project, sets):
    folder.mkdir(parents=True)
    surfaces = []
    sections, notes = [], []
    if project:
        mesh = load_mesh(path, config)
        mesh.vertices -= [mesh.bounds[0, 0], mesh.bounds[:, 1].mean(), 0]
        notes.append("The supplied native OpenVSP geometry is solved in its own axes. Align it with the CAD reference before comparing results.")
    else:
        mesh, surfaces, notes = fit_full_airframe(path, config)
        for surface in surfaces:
            for index, station in enumerate(surface.xsecs):
                sections.append(dict(component=surface.name, station=index, x_le_m=station.xyz_le[0],
                                     y_m=station.xyz_le[1], z_le_m=station.xyz_le[2],
                                     chord_m=station.chord, twist_deg=station.twist))
        write_csv(folder / "fitted_sections.csv", sections)
        save_sections(folder, surfaces)
    mesh.export(folder / "cad-body.stl")
    # Keep a fixed, whole-CAD reference for comparisons, including any supplied VSP model.
    planform = projected_planform(mesh)
    span = float(mesh.extents[1])
    area = float(planform.area)
    if span <= 0 or area <= 0:
        raise ValueError("The CAD reference needs a positive span and planform area. Check the model and axes.")
    chord = area / span
    refs = dict(area_m2=area, span_m=span, mac_m=chord, wetted_m2=float(mesh.area),
                moment_xyz_m=[float(mesh.bounds[0, 0] + 0.25 * mesh.extents[0]), 0.0,
                              float(mesh.bounds[:, 2].mean())])
    if project:
        job = dict(prepare_only=True, project=str(project.resolve()), thick_set=sets[0], thin_set=sets[1])
        (folder / "job.json").write_text(json.dumps(job, indent=2) + "\n", encoding="utf-8")
        vsp = Path(config["openvsp"])
        run_logged([*config["openvsp_python"], str(Path(__file__).with_name("vsp_worker.py")), str(vsp)],
                   folder, "geometry.log", timeout=150)
        fitted = trimesh.load_mesh(folder / "fitted-airframe.stl", process=True)
        fit_outline = projected_planform(fitted)
    else:
        meshes = [wing.mesh_thin_surface(method="tri", chordwise_resolution=8) for wing in surfaces]
        panels = np.concatenate([points[faces] for points, faces in meshes])
        x, y, _ = np.eye(3)
        fit_outline = outline(panels, x, y)
    refs["fitted_area_m2"] = float(fit_outline.area)
    refs["outline_difference_pct"] = float(100 * planform.symmetric_difference(fit_outline).area / area)
    return refs, notes, surfaces, (planform, fit_outline)


def plot_planform(folder, planform, fit_outline):
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for label, color, shape in (("Source CAD", "#125A91", planform), ("Aerodynamic fit", "#B45F28", fit_outline)):
        for i, polygon in enumerate(shape.geoms if hasattr(shape, "geoms") else [shape]):
            if polygon.geom_type == "Polygon":
                ax.plot(*polygon.exterior.xy, color=color, label=label if i == 0 else None)
    ax.set(xlabel="Distance aft (m)", ylabel="Span coordinate (m)", aspect="equal")
    ax.legend()
    ax.grid(alpha=.22)
    fig.savefig(folder / "planform_fit.png", dpi=160)
    plt.close(fig)


def case_input(alpha, config, refs, pressure):
    atmosphere = conditions(config)
    speed = config["speed_m_s"]
    x, y, z = refs["moment_xyz_m"]
    values = dict(
        Sref=refs["area_m2"], Cref=refs["mac_m"], Bref=refs["span_m"], X_cg=x, Y_cg=y, Z_cg=z,
        Mach=float(speed / atmosphere.speed_of_sound()), AoA=alpha, Beta=0,
        ReCref=float(speed * refs["mac_m"] / atmosphere.kinematic_viscosity()),
        Rho=float(atmosphere.density()), Vinf=speed, StallModel=0, Symmetry=0,
        NumWakeNodes=config.get("panel_wake_nodes", 32), WakeIters=config.get("panel_wake_iterations", 5),
        WriteTecplotFile=int(pressure), NumberOfControlGroups=0, NumberofSurveyPoints=0,
        NumberOfQuadTrees=0, NumberOfInlets=0, NumberOfNozzles=0, VSP_StabilityType=0,
    )
    return "\n".join(f"{key} = {value:.13g}" for key, value in values.items()) + "\n"


def polar_case(path, alpha):
    lines = path.read_text(encoding="ascii").splitlines()
    header = next((line.split() for line in lines if "AoA" in line.split() and "CLi" in line.split()), None)
    if header is None:
        raise ValueError(f"Unrecognized VSPAERO polar at {path}")
    for line in lines:
        fields = line.split()
        if len(fields) == len(header):
            try:
                row = dict(zip(header, map(float, fields)))
            except ValueError:
                continue
            if abs(row["AoA"] - alpha) < 1e-5 and all(np.isfinite(list(row.values()))):
                return row
    raise ValueError(f"No finite VSPAERO coefficients at {alpha:g}° in {path}")


def pressure_faces(path):
    """Read the first wall zone of a single-angle VSPAERO Tecplot file."""
    with path.open(encoding="ascii") as stream:
        variables = stream.readline().replace(" ", "").strip()
        zone = stream.readline()
        layout = stream.readline()
        stream.readline()
        numbers = np.fromstring(stream.read(), sep=" ")
    counts = re.search(r"N=(\d+),\s*E=(\d+)", zone)
    if variables != "VARIABLES=x,y,z,Cp" or counts is None or "FETRIANGLE" not in layout:
        raise ValueError(f"Unrecognized VSPAERO pressure file at {path}")
    nodes, faces = map(int, counts.groups())
    end_cp = 3 * nodes + faces
    if len(numbers) < end_cp + 3 * faces:
        raise ValueError(f"Incomplete wall pressure data at {path}")
    xyz = numbers[:3 * nodes].reshape(3, nodes).T
    cp = numbers[3 * nodes:end_cp]
    indices = numbers[end_cp:end_cp + 3 * faces].astype(int).reshape(-1, 3) - 1
    if np.any(indices < 0) or np.any(indices >= nodes) or not np.isfinite(cp).all():
        raise ValueError(f"Invalid triangle pressure data at {path}")
    return xyz[indices], cp


def band_loads(triangles, pressure, count):
    """Partition each constant-pressure triangle by the exact overlap area."""
    a, b, c = np.sort(triangles[:, :, 1], axis=1).T[:, :, None]
    edges = np.linspace(float(a.min()), float(c.max()), count + 1)
    y = edges[None, :]
    spread = c - a
    left = np.clip(y, a, b) - a
    right = c - np.clip(y, b, c)
    below = np.divide(left**2, (b - a) * spread, out=np.zeros_like(left), where=b > a)
    above = 1 - np.divide(right**2, (c - b) * spread, out=np.zeros_like(right), where=c > b)
    fraction = np.where(y < b, below, above)
    # Include a span-normal face lying exactly on either outer boundary.
    fraction[:, 0] = 0
    fraction[:, -1] = 1
    forces = np.diff(fraction, axis=1).T @ pressure
    return edges, forces


def skin_friction_coefficient(speed, atmosphere, refs):
    reynolds = speed * refs["mac_m"] / float(atmosphere.kinematic_viscosity())
    return 0.455 / np.log10(reynolds)**2.58 * refs["wetted_m2"] / refs["area_m2"]


def angle_case(alpha, name, folder, config, refs, threads, pressure):
    case = folder / f"alpha_{alpha:+.6f}"
    case.mkdir()
    for ext in ("vspgeom", "vkey", "csf"):
        origin = folder / f"wing.{ext}"
        if origin.is_file():
            shutil.copyfile(origin, case / origin.name)
    (case / "wing.vspaero").write_text(case_input(alpha, config, refs, pressure), encoding="ascii")
    exe = vspaero_executable(config)
    run_logged([str(exe), "-omp", str(threads), "wing"], case, "solver.log", timeout=300)
    row = polar_case(case / "wing.polar", alpha)
    atmosphere = conditions(config)
    speed = config["speed_m_s"]
    q = 0.5 * float(atmosphere.density()) * speed**2
    q_area = q * refs["area_m2"]
    # Smooth, fully turbulent flat-plate skin friction. Report separately from inviscid drag.
    cd_skin = skin_friction_coefficient(speed, atmosphere, refs)
    cd_induced = row["CDiw"]
    total = dict(model=name, alpha_deg=alpha, CL=row["CLi"], Cm=row["CMiy"],
                 CD=cd_induced + cd_skin, CD_induced=cd_induced, CD_skin_est=cd_skin,
                 lift_N=q_area * row["CLi"], drag_est_N=q_area * (cd_induced + cd_skin),
                 ref_area_m2=refs["area_m2"], ref_chord_m=refs["mac_m"], ref_span_m=refs["span_m"])
    bands = []
    if pressure:
        triangles, cp = pressure_faces(case / "wing.tec.dat")
        p0, p1, p2 = triangles.transpose(1, 0, 2)
        force = -0.5 * q * cp[:, None] * np.cross(p1 - p0, p2 - p0)
        lifts, bands = span_rows(triangles, force, name, alpha, config, "surface pressure")
        total["pressure_lift_N"] = float(lifts.sum())
    return total, bands


def span_rows(triangles, force, name, alpha, config, source):
    edges, forces = band_loads(triangles, force, config.get("span_elements") or DEFAULT_BANDS)
    radians = np.radians(alpha)
    lifts = forces @ np.array([-np.sin(radians), 0, np.cos(radians)])
    rows = [dict(model=name, alpha_deg=alpha, band=i, y_start_m=start, y_end_m=end,
                 lift_N=lift, lift_N_per_m=lift / (end - start), source=source)
            for i, (start, end, lift) in enumerate(zip(edges[:-1], edges[1:], lifts), 1)]
    return lifts, rows


def lattice_case(alpha, name, lattice, config, refs, pressure, *, strip_theory=False):
    atmosphere = conditions(config)
    speed = config["speed_m_s"]
    density = float(atmosphere.density())
    radians = np.radians(alpha)
    force, drag_induced = lattice.forces(speed, radians, density)
    lift_axis = np.array([-np.sin(radians), 0, np.cos(radians)])
    lift = float(force.sum(axis=0) @ lift_axis)
    moment = np.cross(lattice.bound_centers - refs["moment_xyz_m"], force).sum(axis=0)[1]
    q_area = 0.5 * density * speed**2 * refs["area_m2"]
    cd_induced = drag_induced / q_area
    cd_skin = skin_friction_coefficient(speed, atmosphere, refs)
    total = dict(model=name, alpha_deg=alpha, CL=lift / q_area, Cm=float(moment / (q_area * refs["mac_m"])),
                 CD=cd_induced + cd_skin, CD_induced=cd_induced, CD_skin_est=cd_skin,
                 lift_N=lift, drag_est_N=q_area * (cd_induced + cd_skin),
                 ref_area_m2=refs["area_m2"], ref_chord_m=refs["mac_m"], ref_span_m=refs["span_m"],
                 lattice_strips=len(lattice.trailing_edges), lattice_panels=len(lattice.panels))
    if not all(np.isfinite(value) for key, value in total.items() if key != "model"):
        raise ValueError(f"Full-airframe VLM gave nonfinite results at {alpha:g}°")
    bands = []
    if pressure:
        # Use a center fan so splitting mirrored or twisted quads is independent of the diagonal.
        ends = np.roll(lattice.panels, -1, axis=1)
        centers = np.broadcast_to(lattice.panels.mean(axis=1, keepdims=True), lattice.panels.shape)
        triangles = np.stack((lattice.panels, ends, centers), axis=2).reshape(-1, 3, 3)
        areas = np.linalg.norm(np.cross(ends - lattice.panels, centers - lattice.panels), axis=2)
        fractions = areas / areas.sum(axis=1, keepdims=True)
        triangle_forces = (fractions[:, :, None] * force[:, None, :]).reshape(-1, 3)
        source = "thin-airfoil strip force" if strip_theory else "vortex-lattice panel force"
        loads, bands = span_rows(triangles, triangle_forces, name, alpha, config, source)
        if not np.isclose(loads.sum(), lift, atol=1e-6):
            raise ValueError("Binned full-airframe VLM loads do not recover the integrated lift")
    return total, bands


def load_plot(out, groups, target):
    populated = [group for group in groups if group["bands"]]
    if not populated:
        return
    fig, axes = plt.subplots(len(populated), 1, squeeze=False, figsize=(8, 3.2 * len(populated)),
                             layout="constrained")
    for ax, group in zip(axes[:, 0], populated):
        plotted = {row["alpha_deg"] for row in group["bands"]}
        nearest = min((row for row in group["totals"] if row["alpha_deg"] in plotted),
                      key=lambda row: abs(row["lift_N"] - target))
        alpha = nearest["alpha_deg"]
        bands = [row for row in group["bands"] if row["alpha_deg"] == alpha]
        edges = [bands[0]["y_start_m"], *[row["y_end_m"] for row in bands]]
        strips = [row for row in group["strip_bands"] if row["alpha_deg"] == alpha]
        ax.stairs([row["lift_N_per_m"] for row in bands], edges, baseline=None, label="Vortex lattice")
        if strips:
            strip_edges = [strips[0]["y_start_m"], *[row["y_end_m"] for row in strips]]
            ax.stairs([row["lift_N_per_m"] for row in strips], strip_edges, baseline=None,
                      label="Thin-airfoil strips", linestyle="--")
            ax.legend(loc="best")
        ax.axhline(0, color="0.55", linewidth=0.7)
        ax.set(title=f"{group['name']} · {alpha:g}°", xlabel="Span coordinate (m)",
               ylabel="Lift per span (N/m)")
        ax.grid(alpha=.22)
    fig.savefig(out / "span_loading.png", dpi=170)
    plt.close(fig)


def full_report(out, config, groups, failures, method):
    target = config["mass_kg"] * 9.80665
    solver = "Native OpenVSP/VSPAERO panel" if method == "panel" else "Vortex-ring lattice"
    fit = ("the blended wing and centerbody, with tip plates where detected"
           if config["geometry_fit"] == "bwb" else "the largest closed chordwise contour at each span station")
    lines = [
        "# Full-airframe aerodynamic estimate", "",
        f"{solver} sweep at {config['speed_m_s']:g} m/s and {config['altitude_m']:g} m altitude. "
        f"Reference mass {config['mass_kg']:g} kg and required lift {target:.2f} N.",
        "",
        ("The analysis uses the selected geometry sets in the supplied native OpenVSP project."
         if method == "panel" else
         f"The coupled lattice fits {fit}. It adds the exposed V-tail when enabled and fitted. "
         "The fit mirrors its CAD cross-sections across the centerline. The lattice "
         "uses a fixed straight wake and estimates induced drag from the far wake."),
        "",
        "The report uses solver lift and pitching moment, wake-induced drag, and a separate smooth "
        "fully turbulent flat-plate skin-friction estimate. Flow separation, base drag, and powered-flow effects "
        "are outside this estimate. The lift match is untrimmed.", "",
        "## Full-airframe results", "",
        "| CAD export | Cases solved | CAD ref. area (m²) | Fit/source planform difference | AoA at required lift | Estimated drag there (N) | Lift/drag there | Cm there |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for group in groups:
        rows, refs = group["totals"], group["refs"]
        matched = required_lift(rows, refs, config) if len(rows) >= 2 else {}
        values = [matched.get(k) for k in ("alpha_to_match_lift_deg", "wing_drag_at_required_lift_N",
                                         "wing_L_over_D_at_required_lift", "Cm_at_required_lift")]
        lines.append(
            f"| {group['name']} | {len(rows)}/{len(config['alpha_deg'])} | {refs['area_m2']:.4f} | "
            f"{refs['outline_difference_pct']:.1f}% | "
            + " | ".join(f"{v:.3f}" if v is not None else "—" for v in values) + " |"
        )
    if groups:
        lines.extend(["", "The planform difference is the area of the symmetric difference between the fitted and source "
                      "top silhouettes divided by the source silhouette area. The load reference area is the source top silhouette. "
                      "Pitching moment is about the quarter overall length at the centerline and mid-height.", ""])
        for group in groups:
            relative = group["folder"].name
            suffix = (f" · [OpenVSP model]({relative}/wing.vsp3) · [geometry log]({relative}/geometry.log)"
                      if method == "panel" else f" · [fitted sections]({relative}/fitted_sections.csv)")
            lines.append(f"- {group['name']} · [planform overlay]({relative}/planform_fit.png)" + suffix)
            lines.extend(f"  - {note}" for note in group["notes"])
    if (out / "spanwise_loads.csv").is_file():
        bands = config.get("span_elements") or DEFAULT_BANDS
        lines.extend(["", "## Spanwise loads", "",
                      f"{bands} equal-width bands cover the entire coupled airframe. Panel forces are distributed by "
                      "panel area in each band. The lift is reported in N and N/m."])
        if method == "panel":
            lines.append("The pressure-integrated total is reported separately alongside VSPAERO's solver lift.")
        lines.extend(["", "- [Spanwise loads](spanwise_loads.csv) and [load plot](span_loading.png)"])
    if method == "vlm" and groups:
        lines.extend(["", "## Thin-airfoil strip comparison", "",
                      "The second calculation uses one coupled vortex per spanwise strip and a thin-airfoil camber "
                      "correction from each CAD section. It uses the same fitted surfaces as the lattice. "
                      "The table compares the two lift estimates at the tested angle nearest the lattice lift match.", "",
                      "| CAD export | Tested AoA | Vortex lattice lift (N) | Thin-airfoil strip lift (N) |",
                      "|---|---:|---:|---:|"])
        for group in groups:
            if group["totals"]:
                row = min(group["totals"], key=lambda case: abs(case["lift_N"] - target))
                lines.append(f"| {group['name']} | {row['alpha_deg']:+g}° | {row['lift_N']:.2f} | "
                             f"{row['strip_lift_N']:.2f} |")
        if (out / "strip_loads.csv").is_file():
            lines.extend(["", "[Thin-airfoil spanwise loads](strip_loads.csv)"])
    if (out / "mesh_check.csv").is_file():
        lines.extend(["", "## Lattice resolution check", "",
                      "The refined lattice adds one spanwise subdivision per fitted CAD interval and two chordwise "
                      "panels per strip. The comparison uses the tested angle nearest the required lift.", "",
                      "| CAD export | Tested AoA | Baseline → refined strips | Baseline → refined panels | Lift change (N) | Induced drag change (N) |",
                      "|---|---:|---:|---:|---:|---:|"])
        for group in groups:
            check = group.get("mesh_check")
            if check:
                lines.append(
                    f"| {group['name']} | {check['alpha_deg']:+g}° | {check['lattice_strips']} → {check['refined_strips']} "
                    f"| {check['lattice_panels']} → {check['refined_panels']} | {check['lift_change_N']:+.3f} "
                    f"| {check['induced_drag_change_N']:+.3f} |"
                )
        lines.extend(["", "[Lattice comparison data](mesh_check.csv)"])
    if (out / "totals.csv").is_file():
        lines.extend(["", "[Complete angle sweep](totals.csv)"])
    if failures:
        lines.extend(["", "## Incomplete cases", "", *[f"- {message}" for message in failures]])
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def solve_lattice(name, surfaces, config, refs, pressure, folder=None):
    spanwise = config.get("lattice_span", DEFAULT_LATTICE_SPAN)
    chordwise = config.get("lattice_chord", DEFAULT_LATTICE_CHORD)
    span = refs["span_m"]
    lattice = RingLattice.build(surfaces, spanwise, chordwise, span)
    strip_lattice = RingLattice.build(surfaces, spanwise, 1, span, strip_theory=True)
    if folder is not None:
        save_panels(folder, "vortex-ring-lattice", lattice.panels)
        save_panels(folder, "thin-airfoil-strips", strip_lattice.panels)
    totals, bands, strip_bands = [], [], []
    for alpha in config["alpha_deg"]:
        row, strips = lattice_case(alpha, name, lattice, config, refs, pressure)
        strip_row, strip_loads = lattice_case(alpha, name, strip_lattice, config, refs, pressure, strip_theory=True)
        row.update(strip_lift_N=strip_row["lift_N"], strip_CL=strip_row["CL"],
                   strip_CD_induced=strip_row["CD_induced"], strip_Cm=strip_row["Cm"])
        totals.append(row)
        bands.extend(strips)
        strip_bands.extend(strip_loads)
    return totals, bands, strip_bands


def check_lattice(name, surfaces, config, refs, totals, folder=None):
    target = config["mass_kg"] * 9.80665
    baseline = min(totals, key=lambda row: abs(row["lift_N"] - target))
    spanwise = config.get("lattice_span", DEFAULT_LATTICE_SPAN)
    chordwise = config.get("lattice_chord", DEFAULT_LATTICE_CHORD)
    refined = RingLattice.build(surfaces, spanwise + 1, chordwise + 2, refs["span_m"])
    if folder is not None:
        save_panels(folder, "refined-lattice", refined.panels)
    alpha = baseline["alpha_deg"]
    row, _ = lattice_case(alpha, name, refined, config, refs, False)
    speed = config["speed_m_s"]
    q_area = 0.5 * float(conditions(config).density()) * speed**2 * refs["area_m2"]
    return dict(model=name, alpha_deg=alpha, lattice_strips=baseline["lattice_strips"],
                refined_strips=row["lattice_strips"], lattice_panels=baseline["lattice_panels"],
                refined_panels=row["lattice_panels"], lift_N=baseline["lift_N"], lift_refined_N=row["lift_N"],
                lift_change_N=row["lift_N"] - baseline["lift_N"],
                induced_drag_N=q_area * baseline["CD_induced"], induced_drag_refined_N=q_area * row["CD_induced"],
                induced_drag_change_N=q_area * (row["CD_induced"] - baseline["CD_induced"]),
                Cm=baseline["Cm"], Cm_refined=row["Cm"])


def analyze_model(model, name, folder, config, project, sets, jobs, pressure):
    print(f"Preparing full-airframe panels for {name}", file=sys.stderr, flush=True)
    refs, notes, surfaces, planforms = prepare_geometry(model, config, folder, project, sets)
    group = dict(name=name, folder=folder, refs=refs, notes=notes, totals=[], bands=[], strip_bands=[],
                 planforms=planforms)
    failures = []
    if project:
        count = min(jobs, len(config["alpha_deg"]))
        threads = max(1, min(4, jobs // count))
        with ThreadPoolExecutor(max_workers=count) as pool:
            pending = [(alpha, pool.submit(angle_case, alpha, name, folder, config, refs, threads, pressure))
                       for alpha in config["alpha_deg"]]
            for alpha, job in pending:
                try:
                    row, strips = job.result()
                except (OSError, ValueError, RuntimeError) as error:
                    failures.append(f"{name} at {alpha:+g}° failed ({error}).")
                else:
                    group["totals"].append(row)
                    group["bands"].extend(strips)
    else:
        group["totals"], group["bands"], group["strip_bands"] = solve_lattice(name, surfaces, config, refs, pressure, folder)
        try:
            group["mesh_check"] = check_lattice(name, surfaces, config, refs, group["totals"], folder)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
            failures.append(f"{name} lattice refinement failed ({error}).")
    print(f"{name} solved {len(group['totals'])}/{len(config['alpha_deg'])} angles", file=sys.stderr, flush=True)
    return group, failures


def run_full_airframe(models, config, out, *, jobs, project=None, sets=(0, -1), pressure=True):
    out.mkdir()
    groups, failures = [], []
    with ThreadPoolExecutor(max_workers=min(jobs, len(models))) as pool:
        pending = [
            (name, pool.submit(analyze_model, model, name, out / model_tag(index, model),
                               config, project, sets, jobs, pressure))
            for index, (model, name) in enumerate(models.items(), 1)
        ]
        for name, job in pending:
            try:
                group, errors = job.result()
            except (OSError, ValueError, RuntimeError, np.linalg.LinAlgError) as error:
                failures.append(f"{name} failed ({error}).")
            else:
                plot_planform(group["folder"], *group["planforms"])
                groups.append(group)
                failures.extend(errors)
    write_csv(out / "totals.csv", [row for group in groups for row in group["totals"]])
    write_csv(out / "spanwise_loads.csv", [row for group in groups for row in group["bands"]])
    write_csv(out / "strip_loads.csv", [row for group in groups for row in group["strip_bands"]])
    write_csv(out / "mesh_check.csv", [group["mesh_check"] for group in groups if "mesh_check" in group])
    load_plot(out, groups, config["mass_kg"] * 9.80665)
    full_report(out, config, groups, failures, "panel" if project else "vlm")
    return len(failures)
