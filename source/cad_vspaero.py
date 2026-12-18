"""Whole-STEP thick-panel analysis with explicitly identified CAD wake edges."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil
import sys

import numpy as np

from .aerodynamics import conditions
from .config import vspaero_executable
from .full_airframe import case_input, polar_case, projected_planform, run_logged, skin_friction_coefficient
from .geometry import body_transform, load_mesh
from .mesh_seams import stitch_circular_seams
from .panel_mesh import closed_exterior, isolate_wake_edges, refine_wake_edges, wake_paths, write_cart3d, write_vspgeom
from .screening import model_tag, plt, write_csv

GRIDS = {"sweep": (0.125, 0.50, 0.0008), "coarse": (0.25, 0.65, 0.0016), "refined": (0, 0, 0.0008)}
STITCHED_GRIDS = {"sweep": (0.15, 0.70, 0.0008), "coarse": (0.15, 0.80, 0.0008), "refined": (0.15, 0.50, 0.0008)}


def prepare(model, name, folder, config, refine):
    folder.mkdir()
    groups = config["vspaero_cad_wakes"][model.stem]
    preset = config.get("vspaero_cad_preparation", {}).get(model.stem, {})
    transform = body_transform(config["forward_axis"], config["up_axis"])
    expected_axes = (preset.get("forward_axis", config["forward_axis"]), preset.get("up_axis", config["up_axis"]))
    if not np.array_equal(transform, body_transform(*expected_axes)):
        raise ValueError(f"{model.name} requires --forward={expected_axes[0]} --up={expected_axes[1]} for its stored wake paths")
    stitch = bool(preset.get("seam_edges"))
    grids = STITCHED_GRIDS if stitch else GRIDS
    if not refine:
        grids = {"sweep": grids["sweep"]}
    for label in grids:
        (folder / label).mkdir()
    job = dict(edge_ids=sorted({abs(index) for edges in groups.values() for index in edges}),
               metadata=str(folder / "cad.json"), target_mm=config.get("vspaero_seed_length_mm", 16),
               trim_faces=preset.get("trim_faces", []), seam_edges=preset.get("seam_edges", []),
               decimations=[dict(path=str(folder / label / "cad.stl"), tolerance_mm=tolerance, reduction=reduction)
                            for label, (tolerance, reduction, _) in grids.items() if reduction])
    job_path = folder / "mesh_job.json"
    job_path.write_text(json.dumps(job, indent=2) + "\n", encoding="utf-8")
    seed = folder / "refined" / "cad.stl" if refine and not stitch else folder / "seed.stl"
    worker = Path(__file__).with_name("step_worker.py")
    if not config["freecad_python"]:
        raise ValueError("STEP input requires freecad_python in the settings or AERO_FREECAD_PYTHON")
    worker_cmd = [config["freecad_python"], str(worker)]
    run_logged([*worker_cmd, str(model), str(seed),
                str(preset.get("surface_deflection_mm", config["step_deflection_mm"])),
                str(preset.get("surface_angular_deflection_rad", config["step_angular_deflection_rad"])),
                str(job_path)], folder, "mesh.log", 240)
    cad = json.loads((folder / "cad.json").read_text(encoding="utf-8"))
    stl_config = dict(config, stl_units="mm")
    if stitch:
        circles = [(np.asarray(seam["center_mm"]) @ transform.T * 0.001,
                    np.asarray(seam["normal"]) @ transform.T, seam["radius_mm"] * 0.001)
                   for seam in cad["circular_seams"]]
        stitched, displacement = stitch_circular_seams(load_mesh(seed, stl_config), circles)
        stitched.vertices = stitched.vertices @ transform * 1000
        stitched_path = folder / "stitched_seed.stl"
        stitched.export(stitched_path)
        run_logged([*worker_cmd, "--decimate", str(stitched_path), str(job_path)], folder, "decimation.log", 240)
    curves = {key: np.asarray(points) @ transform.T * 0.001 for key, points in cad["curves_mm"].items()}
    meshes = {}
    for label, (_, _, wake_tol) in grids.items():
        grid = folder / label
        mesh, stats = closed_exterior(grid / "cad.stl", stl_config)
        if stitch and stats["euler_number"] != 2:
            raise ValueError(f"Expected a closed genus-zero exterior for the {label} mesh")
        origin = np.asarray(stats["origin_m"])
        wakes = wake_paths(mesh, {key: curve - origin for key, curve in curves.items()}, groups, wake_tol)
        if "max_wake_segment_m" in preset:
            mesh, wakes = refine_wake_edges(mesh, wakes, preset["max_wake_segment_m"])
        mesh, bridges = isolate_wake_edges(mesh, wakes)
        panel_count = write_vspgeom(grid / "wing.vspgeom", mesh, wakes)
        write_cart3d(grid / "surface.tri", mesh)
        mesh.export(grid / "surface.stl")
        stats.update(grid=label, model=name, vertices=len(mesh.vertices), triangles=len(mesh.faces),
                     solver_panels=panel_count, split_wake_bridges=bridges, boundary_edges=0,
                     nonmanifold_edges=0, wake_paths=len(wakes),
                     wake_nodes=sum(map(len, wakes.values())), area_change_pct=100 * (mesh.area / cad["area_m2"] - 1),
                     volume_change_pct=100 * (mesh.volume / cad["volume_m3"] - 1))
        write_csv(grid / "wakes.csv", [dict(wake=key, node=i, x_m=x, y_m=y, z_m=z)
                                       for key, indices in wakes.items()
                                       for i, (x, y, z) in enumerate(mesh.vertices[indices], 1)])
        meshes[label] = mesh, wakes, stats
        print(f"{name} {label} mesh: {len(mesh.faces):,} triangles, {panel_count:,} panels and {len(wakes)} wake lines", file=sys.stderr, flush=True)
    mesh, wakes, _ = meshes["sweep"]
    area = float(projected_planform(mesh).area)
    length, span, _ = map(float, mesh.extents)
    if span <= 0 or area <= 0:
        raise ValueError("The STEP solid needs a positive span and planform area. Check the CAD axes.")
    refs = dict(area_m2=area, span_m=span, mac_m=area / span, wetted_m2=cad["area_m2"],
                moment_xyz_m=[length * 0.25, 0, float(mesh.bounds[:, 2].mean())],
                wake_names=list(wakes))
    if stitch:
        refs["surface_repair"] = dict(trim_faces=cad["trim_faces"], seam_edges=preset["seam_edges"],
                                      max_rim_displacement_mm=1000 * displacement,
                                      area_change_pct=100 * (cad["area_m2"] / cad["source_area_m2"] - 1),
                                      volume_change_pct=100 * (cad["volume_m3"] / cad["source_volume_m3"] - 1))
    (folder / "references.json").write_text(json.dumps(refs, indent=2) + "\n", encoding="utf-8")
    plot_geometry(folder, mesh, wakes)
    return refs, [values[2] for values in meshes.values()]


def run_grid(folder, label, angles, config, refs, name, threads, *, probe=False, relaxed=False):
    settings = dict(config, panel_wake_nodes=24, panel_wake_iterations=3 if relaxed else 0)
    if probe:
        source, folder = folder, folder / label
        folder.mkdir(exist_ok=True)
        for suffix in ("vspgeom", "vkey", "csf"):
            target = folder / f"wing.{suffix}"
            if not target.exists():
                shutil.copyfile(source / target.name, target)
    setup = re.sub(r"(?m)^AoA = .*", "AoA = " + ", ".join(f"{alpha:.12g}" for alpha in angles),
                   case_input(angles[0], settings, refs, False))
    (folder / "wing.vspaero").write_text(setup, encoding="ascii")
    exe = vspaero_executable(config)
    run_logged([str(exe), "-omp", str(threads), "wing"], folder, "solver.log", 1200 if probe else 4200)
    log = (folder / "solver.log").read_text(encoding="utf-8", errors="replace")
    if "Model is a VSPGEOM Panel geometry" not in log or not re.search(r"Total NumberOfKuttaNodes:\s+[1-9]", log):
        raise ValueError(f"Expected a thick-panel run with attached wakes. See {folder / 'solver.log'}")
    expected = read_wake_sizes(folder / "wing.vspgeom")
    matched = re.findall(r"There are:\s+(\d+) kutta nodes for vortex sheet:", log)
    if sorted(map(int, matched)) != expected:
        raise ValueError(f"VSPAERO reconstructed different wake chains. Expected {expected}, found {matched}. See {folder / 'solver.log'}")
    atmosphere = conditions(config)
    speed = config["speed_m_s"]
    q_area = float(0.5 * atmosphere.density() * speed**2 * refs["area_m2"])
    skin = float(skin_friction_coefficient(speed, atmosphere, refs))
    history = read_history(folder / "wing.history")
    residuals = read_residuals(log)
    rows = []
    for alpha in angles:
        raw = polar_case(folder / "wing.polar", alpha)
        lift, induced = raw["CLi"], raw["CDiw"]
        key = round(alpha, 6)
        residual = residuals.get(key)
        reasons = []
        if residual is None or residual[0] > residual[1] + 0.005 or residual[2] > residual[3] + 0.005:
            reasons.append("linear residual above target or unavailable")
        if abs(alpha) <= 12 and (abs(lift) > 3 or abs(raw["CMiy"]) > 2 or abs(raw["CDi"]) > 0.30 or not 0 <= induced <= 0.30):
            reasons.append("loads outside the attached-flow screening bounds")
        recent = history.get(key, [])
        if relaxed and (len(recent) < 3 or np.any(np.abs(np.subtract(recent[-1], recent[-2])) > [0.03, 0.015, 0.005])):
            reasons.append("wake loads still changing")
        row = dict(model=name, grid=label, alpha_deg=alpha, CL=lift, Cm=raw["CMiy"],
                   CY=raw["CSi"], CD_pressure=raw["CDi"], CD_induced=induced, CD_skin_est=skin,
                   lift_N=q_area * lift, CD_est=None, drag_est_N=None, LD_est=None,
                   accepted=not reasons, screening=". ".join(reasons),
                   gmres_log10_relative=residual[0] if residual else None,
                   gmres_log10_absolute=residual[2] if residual else None)
        if not reasons and induced >= 0:
            row.update(CD_est=induced + skin, drag_est_N=q_area * (induced + skin), LD_est=lift / (induced + skin))
        rows.append(row)
    print(f"{name} {label}: {sum(row['accepted'] for row in rows)}/{len(rows)} angles passed numerical checks", file=sys.stderr, flush=True)
    return rows


def read_wake_sizes(path):
    with path.open(encoding="ascii") as stream:
        next(stream)
        next(stream)
        nodes, panels, _ = map(int, next(stream).split())
        for _ in range(nodes + 1 + 3 * panels):
            next(stream)
        wake_count = int(next(stream))
        return sorted(int(next(stream).split()[0]) for _ in range(wake_count))


def read_residuals(log):
    """Read the final logged GMRES values and solver targets at each angle."""
    results = {}
    alpha = None
    for line in log.splitlines():
        match = re.search(r"Solving.*Alpha:\s*([-+\d.]+)", line)
        if match:
            alpha = round(float(match[1]), 6)
        if alpha is not None and "GMRES Iter:" in line:
            match = re.search(r"Red:\s*([-+\d.]+)\s*/\s*([-+\d.]+).*Max:\s*([-+\d.]+)\s*/\s*([-+\d.]+)", line)
            if match:
                results[alpha] = tuple(map(float, match.groups()))
    return results


def read_history(path):
    history = {}
    columns = None
    for line in path.read_text(encoding="ascii", errors="replace").splitlines():
        fields = line.split()
        names = ("AoA", "CLi", "CMiy", "CDiw")
        if all(name in fields for name in names):
            columns = [fields.index(name) for name in names]
        if columns and fields and fields[0].isdigit() and len(fields) > max(columns):
            angle, *loads = (float(fields[i]) for i in columns)
            history.setdefault(round(angle, 6), []).append(loads)
    return history


def plot_geometry(folder, mesh, wakes):
    from matplotlib.collections import LineCollection

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    planes = (([1, 0], "Spanwise y (m)", "Distance aft (m)"),
              ([0, 2], "Distance aft (m)", "Vertical z (m)"))
    for ax, (plane, horizontal, vertical) in zip(axes, planes):
        ax.add_collection(LineCollection(mesh.vertices[mesh.edges_unique][:, :, plane],
                                         color="#285670", linewidths=0.22, alpha=0.28))
        for indices in wakes.values():
            ax.plot(*mesh.vertices[indices][:, plane].T, color="#9B482A", linewidth=1.8)
        ax.autoscale()
        ax.set(xlabel=horizontal, ylabel=vertical, aspect="equal")
    axes[0].invert_yaxis()
    fig.savefig(folder / "mesh_wakes.png", dpi=190)
    plt.close(fig)


def plot_sweep(folder, rows):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), layout="constrained")
    for ax, key, title in zip(axes, ("CL", "CD_induced", "Cm"), ("Lift coefficient", "Wake-induced drag", "Pitch coefficient")):
        ax.plot([row["alpha_deg"] for row in rows], [row[key] for row in rows], "o-", color="#225E7D")
        ax.set(xlabel="Angle of attack (deg)", ylabel=title)
        ax.grid(alpha=0.25)
    fig.savefig(folder / "polar.png", dpi=190)
    plt.close(fig)


def describe(folder, name, config, refs, meshes, rows, comparisons, chosen, geometry_only):
    prefix = folder.name
    atmosphere = conditions(config)
    x, y, z = refs["moment_xyz_m"]
    lines = [f"## {name}", ""]
    if not rows and not geometry_only:
        lines.extend(["**No angle-sweep coefficients qualified for reporting.** The mesh and VSPAERO inputs are available below. "
                      "The diagnostic values show the solver behaviour.", ""])
    q_area = 0.5 * float(atmosphere.density()) * config["speed_m_s"] ** 2 * refs["area_m2"]
    required_lift = config["mass_kg"] * 9.80665
    lines.extend(["The VSPAERO thick-panel model uses the entire STEP exterior as a closed surface. "
             f"The configured CAD wake paths are {', '.join(refs['wake_names'])}.", "",
             f"The reference area is **{refs['area_m2']:.5f} m²**, the span is **{refs['span_m']:.4f} m**, and the reference chord is "
             f"**{refs['mac_m']:.5f} m** (area divided by span). The pitch reference is **({x:.4f}, {y:.4f}, {z:.4f}) m** "
             "in the exported coordinates. The origin uses the mesh nose and span midpoint, with the CAD vertical datum.", "",
             f"Mach **{config['speed_m_s'] / float(atmosphere.speed_of_sound()):.4f}**, chord Reynolds number "
             f"**{config['speed_m_s'] * refs['mac_m'] / float(atmosphere.kinematic_viscosity()):,.0f}**, zero sideslip. "
             f"Steady level flight at the reference mass requires **{required_lift:.2f} N** of lift "
             f"and a **CL of {required_lift / q_area:.3f}**.", "",
             "### Surface mesh and wakes", ""])
    if repair := refs.get("surface_repair"):
        if repair["trim_faces"]:
            faces = ", ".join(map(str, repair["trim_faces"]))
            lines.extend([f"FreeCAD rebuilt the trims of STEP faces {faces}. "
                          f"This changed CAD area by {repair['area_change_pct']:+.5f}% and CAD volume by "
                          f"{repair['volume_change_pct']:+.5f}%.", ""])
        lines.extend([f"The export stitched {len(repair['seam_edges'])} circular mesh seams with a maximum "
                      f"rim vertex displacement of {repair['max_rim_displacement_mm']:.3f} mm.", ""])
    lines.extend([
             f"[Surface panels and wake lines]({prefix}/mesh_wakes.png)", "",
             "The wall meshes have zero open or nonmanifold edges. The VSPAERO export combines adjacent triangles on locally flat faces and retains their triangulation.", "",
             "| Mesh | Triangles | Solver panels | Wake nodes | Area vs. STEP | Volume vs. STEP |",
             "|---|---:|---:|---:|---:|---:|"])
    for mesh in meshes:
        lines.append(f"| {mesh['grid']} | {mesh['triangles']:,} | {mesh['solver_panels']:,} | {mesh['wake_nodes']} | "
                     f"{mesh['area_change_pct']:+.3f}% | {mesh['volume_change_pct']:+.3f}% |")
    lines.extend(["", f"[Solver mesh]({prefix}/sweep/wing.vspgeom) · [Surface STL, metres]({prefix}/sweep/surface.stl) · "
                  f"[Cart3D interchange mesh]({prefix}/sweep/surface.tri) · [Wake coordinates]({prefix}/sweep/wakes.csv)"])
    if rows:
        lines.extend(["", "### Angle sweep", "", f"[Lift, induced drag and pitching moment]({prefix}/polar.png)", "",
                      "| AoA (deg) | CL | Cm | Lift (N) | Induced CD | Estimated drag (N) |",
                      "|---:|---:|---:|---:|---:|---:|"])
        for row in rows:
            drag = f"{row['drag_est_N']:.3f}" if row["drag_est_N"] is not None else "—"
            lines.append(f"| {row['alpha_deg']:+g} | {row['CL']:+.4f} | {row['Cm']:+.4f} | {row['lift_N']:+.2f} | "
                         f"{row['CD_induced']:+.5f} | {drag} |")
        target = config["mass_kg"] * 9.80665
        steps = {alpha: index for index, alpha in enumerate(config["alpha_deg"])}
        for low, high in zip(rows, rows[1:]):
            adjacent = steps[high["alpha_deg"]] == steps[low["alpha_deg"]] + 1
            if adjacent and low["lift_N"] <= target <= high["lift_N"] and high["lift_N"] > low["lift_N"]:
                weight = (target - low["lift_N"]) / (high["lift_N"] - low["lift_N"])
                alpha = low["alpha_deg"] + weight * (high["alpha_deg"] - low["alpha_deg"])
                moment = low["Cm"] + weight * (high["Cm"] - low["Cm"])
                lines.extend(["", f"The **{target:.2f} N** reference weight is bracketed at **{alpha:.2f}°** by linear interpolation. "
                              f"The interpolated pitch coefficient is **{moment:+.3f}** at the stated moment reference. This is an untrimmed lift match."])
                break
        else:
            lines.extend(["", f"Adjacent qualified cases do not bracket the **{target:.2f} N** reference weight."])
        lines.extend(["", f"[Native polar]({prefix}/{chosen}/wing.polar) · [Solver history]({prefix}/{chosen}/wing.history) · "
                      f"[Solver log]({prefix}/{chosen}/solver.log)"])
    if comparisons:
        lines.extend(["", "### Mesh and wake checks", "",
                      "The cases share the same reference quantities. Each wake filament uses 24 streamwise nodes. "
                      "The fixed wake uses the solver's tight linear tolerance. "
                      "Relaxed-wake acceptance also requires changes below 0.03 in CL, 0.015 in Cm and 0.005 in induced CD "
                      "between the last two wake iterations. For angles within ±12°, the load check rejects gross excursions beyond "
                      "|CL| = 3, |Cm| = 2, |pressure CD| = 0.30 or induced drag outside 0 to 0.30.", "",
                      "| Run | AoA (deg) | CL | Cm | Induced CD | Check |",
                      "|---|---:|---:|---:|---:|---|"])
        lines.extend(f"| {row['grid']} | {row['alpha_deg']:+g} | {row['CL']:+.5g} | {row['Cm']:+.5g} | "
                     f"{row['CD_induced']:+.5g} | {'Passed' if row['accepted'] else row['screening']} |" for row in comparisons)
        fixed = [row for row in comparisons if row["accepted"] and row["grid"].endswith("-fixed")]
        if len(fixed) > 1:
            lines.extend(["", "Across the qualified fixed-wake meshes, the absolute ranges are "
                          f"**{np.ptp([row['CL'] for row in fixed]):.4f} in CL**, "
                          f"**{np.ptp([row['Cm'] for row in fixed]):.4f} in Cm** and "
                          f"**{np.ptp([row['CD_induced'] for row in fixed]):.5f} in induced CD**."])
    log_links = [f"[{path.parent.name}]({prefix}/{path.relative_to(folder).as_posix()})"
                 for path in sorted(folder.rglob("solver.log"))]
    if log_links:
        lines.extend(["", "### Solver logs", "", " · ".join(log_links)])
    return lines


def run_cad_vspaero(models, config, out, args):
    if os.name != "nt":
        return run_models(models, config, out, args)
    from ctypes import windll

    kernel = windll.kernel32
    previous = kernel.GetErrorMode()
    # The child solver inherits this setting and reports a crash by exit code.
    kernel.SetErrorMode(previous | 0x0001 | 0x0002)
    try:
        return run_models(models, config, out, args)
    finally:
        kernel.SetErrorMode(previous)


def run_models(models, config, out, args):
    out.mkdir()
    lines = ["# Whole-airframe VSPAERO panel analysis", "",
             "VSPAERO solves steady attached potential flow. The drag estimate adds smooth, fully turbulent flat-plate skin "
             "friction to the wake-induced drag. Transition, separated flow, stall, blunt-base drag, propulsion and trim are "
             "outside this model.", ""]
    totals, checks, geometry, failures = [], [], [], []
    for index, (model, name) in enumerate(models.items(), 1):
        folder = out / model_tag(index, model)
        try:
            refs, meshes = prepare(model, name, folder, config, not args.skip_refinement)
        except (OSError, ValueError, RuntimeError) as error:
            failures.append(f"{name} mesh export failed ({error}).")
            continue
        geometry.extend(meshes)
        rows, comparisons, chosen = [], [], None
        if not args.geometry_only:
            angles = config["alpha_deg"]
            check = min(angles, key=lambda alpha: abs(alpha - 4))
            tests = [("sweep", False)]
            if not args.skip_refinement:
                tests += [("coarse", False), ("refined", False), ("sweep", True)]
            workers = min(len(tests), args.jobs, 3)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                results = []
                for grid, relaxed in tests:
                    label = f"{grid}-{'relaxed' if relaxed else 'fixed'}"
                    job = pool.submit(run_grid, folder / grid, label, [check], config, refs, name,
                                      max(1, min(6, args.jobs // workers)), probe=True, relaxed=relaxed)
                    results.append((label, job))
                for label, result in results:
                    try:
                        solved = result.result()
                    except (OSError, ValueError, KeyError, RuntimeError) as error:
                        failures.append(f"{name} {label} failed ({str(error).split('. See ', 1)[0]}).")
                        continue
                    comparisons.extend(solved)
            passed = {row["grid"] for row in comparisons if row["accepted"]}
            for label in ("refined-fixed", "sweep-fixed", "coarse-fixed", "sweep-relaxed"):
                if label not in passed:
                    continue
                grid, mode = label.split("-")
                try:
                    solved = run_grid(folder / grid, label, angles, config, refs, name, min(args.jobs, 6),
                                      relaxed=(mode == "relaxed"))
                except (OSError, ValueError, KeyError, RuntimeError) as error:
                    failures.append(f"{name} {label} sweep failed ({str(error).split('. See ', 1)[0]}).")
                    continue
                rows = [row for row in solved if row["accepted"]]
                comparisons.extend(row for row in solved if not row["accepted"])
                if rows:
                    chosen = grid
                    plot_sweep(folder, rows)
                    break
            if len(rows) != len(angles):
                failures.append(f"{name} produced {len(rows)} qualified points out of {len(angles)} requested angles.")
        totals.extend(rows)
        checks.extend(comparisons)
        lines.extend(describe(folder, name, config, refs, meshes, rows, comparisons, chosen, args.geometry_only) + [""])
    for filename, rows, label in (("mesh_quality.csv", geometry, "Mesh quality data"),
                                  ("totals.csv", totals, "Complete angle sweep"),
                                  ("sensitivity.csv", checks, "Mesh and wake sensitivity data")):
        if rows:
            write_csv(out / filename, rows)
            lines.extend([f"[{label}]({filename})", ""])
    if failures:
        lines.extend(["## Incomplete stages", "", *[f"- {error}" for error in failures], ""])
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    return len(failures)
