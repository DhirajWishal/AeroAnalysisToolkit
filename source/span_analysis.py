"""Run span-load analysis using CAD sections, lifting line and VLM."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
import sys

import numpy as np
from scipy.optimize import brentq

from .screening import model_tag, plt, write_csv
from .geometry import load_mesh
from .span_aerodynamics import SpanSolvers, discretize_span, fit_airplane
from .viewer_geometry import save_panels, save_sections, vlm_panels

SOLVERS = {"Lifting line": "lifting_line", "VLM": "vlm"}
SURFACES = ("Main wing", "V-tail")
DEFAULT_SUBDIVISIONS = 3
VLM_CHORDWISE_PANELS = 8


def total_loads(solver, span, case):
    main_wing = span.surfaces == "Main wing"
    right = span.interval_y.mean(axis=1) > 0
    lift, drag = float(case.lift.sum()), float(case.drag.sum())
    dynamic_reference = span.q * span.airplane.s_ref
    cd = drag / dynamic_reference
    result = dict(
        lift_N=lift, main_wing_lift_N=float(case.lift[main_wing].sum()),
        v_tail_lift_N=float(case.lift[~main_wing].sum()),
        drag_N=drag, CL=lift / dynamic_reference, CD=cd,
        CDi=cd if case.cdp is None else cd - case.cdp, CDp=case.cdp, Cm=case.cm,
        right_main_lift_moment_Nm=float(np.dot(
            case.lift[right & main_wing], span.interval_y[right & main_wing].mean(axis=1),
        )),
    )
    if case.residual is not None:
        result.update(max_cl_residual=case.residual, min_confidence=float(min(case.section_data["confidence"])))
    if solver == "Lifting line":
        result["L_over_D"] = lift / drag if drag > 0 else None
    return result


def strip_loads(span, case):
    for i, (start, end) in enumerate(span.interval_y):
        row = dict(
            surface=span.surfaces[i], y_start_m=start, y_end_m=end, y_mid_m=(start + end) / 2,
            chord_m=span.chord[i], width_m=end - start, lift_N=case.lift[i],
            lift_N_per_m=case.lift[i] / span.span_width[i], drag_N=case.drag[i],
        )
        if case.section_data is not None:
            row.update({key: values[i] for key, values in case.section_data.items()})
            row["circulation_m2_s"] = case.circulation[i]
        yield row


def matched_alpha(angles, cases, solver, target):
    residual = np.array([cases[a].lift.sum() - target if a in cases else np.nan for a in angles])
    brackets = np.flatnonzero((residual[:-1] <= 0) & (residual[1:] >= 0) & (np.diff(residual) > 0))
    if not len(brackets):
        return None, None
    i = brackets[0]

    def difference(alpha):
        if alpha not in cases:
            cases[alpha] = solver(alpha)
        return cases[alpha].lift.sum() - target

    alpha = brentq(difference, angles[i], angles[i + 1], xtol=1e-7)
    return alpha, cases[alpha]


def analyze_model(model, name, config, folder=None):
    mesh = load_mesh(model, config)
    airplane, details, origin = fit_airplane(mesh, config)
    if folder is not None:
        save_sections(folder, airplane.wings)
        mesh.vertices -= origin
        mesh.export(folder / "cad-body.stl")
    minimum_elements = 2 * sum(len(wing.xsecs) - 1 for wing in airplane.wings)
    elements = config.get("span_elements")
    if elements is None:
        elements = DEFAULT_SUBDIVISIONS * minimum_elements
    check_elements = elements + minimum_elements
    span = SpanSolvers(discretize_span(airplane, elements), config,
                       span_subdivisions=1, chordwise_resolution=VLM_CHORDWISE_PANELS)
    finer = SpanSolvers(discretize_span(airplane, check_elements), config,
                        span_subdivisions=1, chordwise_resolution=VLM_CHORDWISE_PANELS)
    if folder is not None:
        for label, solver in (("baseline", span), ("refined", finer)):
            save_panels(folder, f"{label}-vlm", vlm_panels(solver.airplane.wings, solver.chordwise_resolution))
            save_panels(folder, f"{label}-lifting-line", vlm_panels(solver.airplane.wings, 1, camber=False))
    angles = sorted(map(float, config["alpha_deg"]))
    target = config["mass_kg"] * 9.80665
    totals, strips, level, refinement, geometry, profiles, errors = [], [], [], [], [], [], []

    for wing in airplane.wings:
        for i, section in enumerate(wing.xsecs):
            geometry.append(dict(
                model=name, surface=wing.name, station=i,
                x_le_m=section.xyz_le[0], y_m=section.xyz_le[1], z_le_m=section.xyz_le[2],
                chord_m=section.chord, twist_deg=section.twist,
                extrapolated=wing.name == "Main wing" and i in (0, len(wing.xsecs) - 1),
            ))
            profiles.extend(dict(model=name, surface=wing.name, station=i, x_c=x, z_c=z)
                            for x, z in section.airfoil.coordinates)

    for label, method in SOLVERS.items():
        solver = getattr(span, method)
        cases = {}
        for alpha in sorted(angles, key=abs):
            try:
                cases[alpha] = solver(alpha)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
                errors.append(f"{name} / {label} / {alpha:g}° did not solve ({error}).")
        for alpha in sorted(cases):
            prefix = dict(model=name, solver=label, case="sweep", alpha_deg=alpha)
            totals.append(dict(**prefix, span_elements=elements, **total_loads(label, span, cases[alpha])))
            strips.extend(dict(**prefix, **row) for row in strip_loads(span, cases[alpha]))
        try:
            alpha, case = matched_alpha(angles, cases, solver, target)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
            errors.append(f"{name} / {label} lift matching failed ({error}).")
            alpha = None
        if alpha is None:
            level.append(dict(model=name, solver=label, target_N=target, status="no resolved crossing"))
            continue
        prefix = dict(model=name, solver=label, case="required lift", alpha_deg=alpha)
        values = total_loads(label, span, case)
        level.append(dict(**prefix, span_elements=elements, **values, target_N=target, status="solved"))
        strips.extend(dict(**prefix, **row) for row in strip_loads(span, case))
        try:
            refined = total_loads(label, finer, getattr(finer, method)(alpha))
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
            errors.append(f"{name} / {label} mesh refinement failed ({error}).")
            continue
        refinement.append(dict(
            model=name, solver=label, alpha_deg=alpha,
            strips=len(span.area), refined_strips=len(finer.area),
            lift_N=values["lift_N"], refined_lift_N=refined["lift_N"],
            lift_change_pct=100 * (refined["lift_N"] / values["lift_N"] - 1),
            tail_change_N=refined["v_tail_lift_N"] - values["v_tail_lift_N"],
            main_right_moment_change_Nm=refined["right_main_lift_moment_Nm"] - values["right_main_lift_moment_Nm"],
        ))

    return dict(
        name=name, details=dict(
            **details, main_area_m2=airplane.s_ref, main_span_m=airplane.b_ref,
            span_elements=elements, check_elements=check_elements,
            wing_elements=int(np.count_nonzero(span.surfaces == "Main wing")),
        ),
        totals=totals, strips=strips, level=level, refinement=refinement, geometry=geometry,
        profiles=profiles, errors=errors,
    )


def plot_loads(results, out):
    figure, axes = plt.subplots(len(results), 2, figsize=(11, 3.1 * len(results)), squeeze=False, layout="constrained")
    for row_axes, result in zip(axes, results):
        for ax, surface in zip(row_axes, SURFACES):
            if not any(row["surface"] == surface for row in result["geometry"]):
                ax.set_axis_off()
                continue
            for solver in SOLVERS:
                data = sorted(
                    (row for row in result["strips"] if row["case"] == "required lift" and
                     row["solver"] == solver and row["surface"] == surface and row["y_mid_m"] > 0),
                    key=lambda row: row["y_mid_m"],
                )
                if data:
                    edges = [data[0]["y_start_m"], *[row["y_end_m"] for row in data]]
                    ax.stairs([row["lift_N_per_m"] for row in data], edges, baseline=None, label=solver)
            ax.axhline(0, color="0.55", linewidth=0.7)
            ax.set(title=f"{result['name']} · {surface}", xlabel="Span from centerline (m)", ylabel="Lift per projected span (N/m)")
            ax.grid(alpha=0.22)
            if ax.get_legend_handles_labels()[0]:
                ax.legend()
    figure.savefig(out / "span_loading.png", dpi=170)
    plt.close(figure)

    figure, axes = plt.subplots(1, len(results), figsize=(4.5 * len(results), 4.2), squeeze=False, layout="constrained")
    for ax, result in zip(axes[0], results):
        for solver in SOLVERS:
            data = [row for row in result["totals"] if row["solver"] == solver]
            ax.plot([row["alpha_deg"] for row in data], [row["lift_N"] for row in data], "o-", label=solver)
        if result["level"]:
            ax.axhline(result["level"][0]["target_N"], color="0.35", linestyle=":", label="Weight")
        ax.set(title=result["name"], xlabel="Angle of attack (°)", ylabel="Integrated lift (N)")
        ax.grid(alpha=0.22)
        ax.legend()
    figure.savefig(out / "lift_sweep.png", dpi=170)
    plt.close(figure)

    figure, axes = plt.subplots(len(results), 2, figsize=(11, 1.85 * len(results)), squeeze=False, layout="constrained")
    for row_axes, result in zip(axes, results):
        for ax, surface in zip(row_axes, SURFACES):
            measured = [row for row in result["geometry"] if row["surface"] == surface and not row["extrapolated"]]
            if not measured:
                ax.set_axis_off()
                continue
            for i in (0, len(measured) // 2, len(measured) - 1):
                station = measured[i]
                points = [p for p in result["profiles"] if p["surface"] == surface and p["station"] == station["station"]]
                ax.plot([p["x_c"] for p in points], [p["z_c"] for p in points], label=f"y = {station['y_m']:.3f} m")
            ax.set(title=f"{result['name']} · {surface}", xlabel="x/c", ylabel="z/c", aspect="equal", ylim=(-0.10, 0.10))
            ax.grid(alpha=0.22)
            ax.legend(loc="lower right", ncol=3, fontsize=7)
    figure.savefig(out / "cad_sections.png", dpi=170)
    plt.close(figure)


def report(results, errors, out, config):
    lines = [
        "# Spanwise aerodynamic loads", "",
        f"Freestream {config['speed_m_s']:g} m/s at {config['altitude_m']:g} m altitude. "
        f"Reference mass {config['mass_kg']:g} kg and weight {config['mass_kg'] * 9.80665:.2f} N.", "",
        "## Integrated loads at wing-plus-tail lift equal to weight", "",
        "| CAD export | Solver | AoA (°) | Main wing (N) | V-tail (N) | Drag (N) | Cm | Right main-wing moment (N·m) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        for row in result["level"]:
            label = f"| {result['name']} | {row['solver']} |"
            if row["status"] != "solved":
                lines.append(f"{label} No resolved crossing | — | — | — | — | — |")
                continue
            lines.append(f"{label} {row['alpha_deg']:.2f} | {row['main_wing_lift_N']:.2f} | {row['v_tail_lift_N']:.2f} | "
                         f"{row['drag_N']:.3f} | {row['Cm']:.3f} | {row['right_main_lift_moment_Nm']:.2f} |")
    lines.extend([
        "", "The lift match is untrimmed. Cm is referenced to the fitted main-wing root quarter-chord. "
        "The right main-wing moment is the wind-axis lift moment about the aircraft centerline.", "",
        "Lifting-line drag includes the section profile drag and the near-field induced drag. VLM drag is induced only.", "",
        "## Main-wing lift by semispan quarter at matched lift", "",
        "Forces are in newtons on one side, measured from the aircraft centerline. "
        "A strip crossing a quarter boundary contributes in proportion to its overlap.", "",
        "| CAD export | Solver | 0–25% | 25–50% | 50–75% | 75–100% |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for result in results:
        for solver in SOLVERS:
            right_wing = [
                row for row in result["strips"] if row["case"] == "required lift" and row["solver"] == solver
                and row["surface"] == "Main wing" and row["y_mid_m"] > 0
            ]
            if not right_wing:
                continue
            edges = np.linspace(0, max(row["y_end_m"] for row in right_wing), 5)
            loads = [sum(
                row["lift_N_per_m"] * max(0, min(end, row["y_end_m"]) - max(start, row["y_start_m"]))
                for row in right_wing
            ) for start, end in zip(edges[:-1], edges[1:])]
            lines.append(f"| {result['name']} | {solver} | " + " | ".join(f"{load:.2f}" for load in loads) + " |")
    lines.extend([
        "",
        "## Section geometry and refinement", "",
        "| CAD export | Main-wing elements | V-tail elements | Total → mesh check | V-tail cant (°) | Tail cut range (m) | Lifting-line lift change | VLM lift change |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for result in results:
        detail = result["details"]
        checks = {row["solver"]: f"{row['lift_change_pct']:+.2f}%" for row in result["refinement"]}
        cant = f"{detail['tail_cant_deg']:.1f}" if "tail_cant_deg" in detail else "—"
        cuts = (f"{detail['tail_root_y_m']:.3f}–{detail['tail_tip_y_m']:.3f}"
                if "tail_root_y_m" in detail else "—")
        total = detail["span_elements"]
        wing = detail["wing_elements"]
        lines.append(f"| {result['name']} | {wing} | {total - wing} | {total} → {detail['check_elements']} | {cant} | {cuts} | "
                     f"{checks.get('Lifting line', '—')} | {checks.get('VLM', '—')} |")
    lines.extend(["", *[f"- {result['name']} — {result['details']['tail_status']}." for result in results]])
    lines.extend([
        "", "The model mirrors measured right main-wing side cuts and, when fitted, eight right V-tail cuts normal to the canted span. "
        "The main-wing root and tip are extrapolated. The buried V-tail root, rounded tail cap, wingtip hardware, "
        "fuselage and propulsion are outside the lifting-surface model. The exposed tail and main wing interact "
        "through the coupled vortex system.", "",
        "The analysis evaluates NeuralFoil polars at each strip’s effective incidence and Reynolds number and "
        "solves for the circulation that gives the same sectional lift. VLM uses the same fitted surfaces and "
        f"sums {VLM_CHORDWISE_PANELS} chordwise panel loads per spanwise element. "
        "Counts include both sides of the aircraft. The mesh check adds one element per fitted CAD interval "
        "at each method’s equal-lift incidence and keeps the chordwise VLM resolution fixed. "
        "The strip coefficients include the section-model confidence so low-confidence conditions can be identified.",
    ])
    if errors:
        lines.extend(["", "## Solver failures", "", *[f"- {error}" for error in errors]])
    lines.extend(["", "## Outputs", ""])
    for label, artifact in (
        ("Spanwise lift plots", "span_loading.png"), ("Lift sweeps", "lift_sweep.png"),
        ("CAD section overlays", "cad_sections.png"), ("Local strip loads and coefficients", "spanwise_loads.csv"),
        ("Integrated sweep", "totals.csv"), ("Equal-lift loads", "level_lift.csv"),
        ("CAD stations", "section_geometry.csv"), ("Normalized coordinates", "airfoil_coordinates.csv"),
        ("Mesh refinement", "mesh_check.csv"),
    ):
        if (out / artifact).is_file():
            lines.append(f"- [{label}]({artifact})")
    lines.append("- [AeroSandbox nonlinear lifting-line method](https://aerosandbox.readthedocs.io/en/master/autoapi/aerosandbox/aerodynamics/aero_3D/nonlinear_lifting_line/index.html)")
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_spanwise(models, config, out, jobs=1):
    out.mkdir(parents=True, exist_ok=False)
    (out / "settings_used.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    results, errors = [], []
    workers = min(jobs, len(models))
    if sys.platform == "win32":
        # ProcessPoolExecutor on Windows limits a single pool to 61 workers.
        workers = min(workers, 61)
    executor = ProcessPoolExecutor if workers > 1 else ThreadPoolExecutor
    with executor(max_workers=workers) as pool:
        pending = [(name, pool.submit(analyze_model, model, name, config, out / model_tag(i, model)))
                   for i, (model, name) in enumerate(models.items(), 1)]
        for name, job in pending:
            try:
                result = job.result()
            except (OSError, RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
                errors.append(f"{name} spanwise analysis failed ({error}).")
            else:
                results.append(result)
                errors.extend(result["errors"])
                print(f"Completed spanwise loads for {name}", file=sys.stderr, flush=True)
    for name, key in (
        ("totals.csv", "totals"), ("spanwise_loads.csv", "strips"), ("level_lift.csv", "level"),
        ("mesh_check.csv", "refinement"), ("section_geometry.csv", "geometry"), ("airfoil_coordinates.csv", "profiles"),
    ):
        write_csv(out / name, [row for result in results for row in result[key]])
    if results:
        plot_loads(results, out)
    report(results, errors, out, config)
    return results, errors
