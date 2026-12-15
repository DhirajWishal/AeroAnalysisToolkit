"""Run TALON span-load analysis using CAD sections, lifting line and VLM."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from scipy.optimize import brentq

from analyze import ROOT, choose_models, plt, write_csv
from geometry import load_mesh
from span_aerodynamics import SpanSolvers, fit_airplane

SOLVERS = {"Lifting line": "lifting_line", "VLM": "vlm"}
SURFACES = ("Main wing", "V-tail")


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
    residual = np.array([cases[a].lift.sum() - target for a in angles])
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


def analyze_model(model, config):
    airplane, details = fit_airplane(load_mesh(model, config), config)
    span = SpanSolvers(airplane, config, span_subdivisions=2, chordwise_resolution=6)
    finer = SpanSolvers(airplane, config, span_subdivisions=3, chordwise_resolution=8)
    angles = sorted(map(float, config["alpha_deg"]))
    target = config["mass_kg"] * 9.80665
    totals, strips, level, refinement, geometry, profiles = [], [], [], [], [], []

    for wing in airplane.wings:
        for i, section in enumerate(wing.xsecs):
            geometry.append(dict(
                model=model.name, surface=wing.name, station=i,
                x_le_m=section.xyz_le[0], y_m=section.xyz_le[1], z_le_m=section.xyz_le[2],
                chord_m=section.chord, twist_deg=section.twist,
                extrapolated=wing.name == "Main wing" and i in (0, len(wing.xsecs) - 1),
            ))
            profiles.extend(dict(model=model.name, surface=wing.name, station=i, x_c=x, z_c=z)
                            for x, z in section.airfoil.coordinates)

    for label, method in SOLVERS.items():
        solver = getattr(span, method)
        cases = {a: solver(a) for a in sorted(angles, key=abs)}
        for alpha in angles:
            prefix = dict(model=model.name, solver=label, case="sweep", alpha_deg=alpha)
            totals.append(dict(**prefix, **total_loads(label, span, cases[alpha])))
            strips.extend(dict(**prefix, **row) for row in strip_loads(span, cases[alpha]))
        alpha, case = matched_alpha(angles, cases, solver, target)
        if alpha is None:
            level.append(dict(model=model.name, solver=label, target_N=target, status="outside sweep"))
            continue
        prefix = dict(model=model.name, solver=label, case="required lift", alpha_deg=alpha)
        values = total_loads(label, span, case)
        level.append(dict(**prefix, **values, target_N=target, status="solved"))
        strips.extend(dict(**prefix, **row) for row in strip_loads(span, case))
        refined = total_loads(label, finer, getattr(finer, method)(alpha))
        refinement.append(dict(
            model=model.name, solver=label, alpha_deg=alpha,
            strips=len(span.area), refined_strips=len(finer.area),
            lift_N=values["lift_N"], refined_lift_N=refined["lift_N"],
            lift_change_pct=100 * (refined["lift_N"] / values["lift_N"] - 1),
            tail_change_N=refined["v_tail_lift_N"] - values["v_tail_lift_N"],
            main_right_moment_change_Nm=refined["right_main_lift_moment_Nm"] - values["right_main_lift_moment_Nm"],
        ))

    return dict(
        name=model.name, details=dict(**details, main_area_m2=airplane.s_ref, main_span_m=airplane.b_ref,
                                      tail_root_y_m=airplane.wings[1].xsecs[0].xyz_le[1],
                                      tail_tip_y_m=airplane.wings[1].xsecs[-1].xyz_le[1]),
        totals=totals, strips=strips, level=level, refinement=refinement, geometry=geometry, profiles=profiles,
    )


def plot_loads(results, out):
    figure, axes = plt.subplots(len(results), 2, figsize=(11, 3.1 * len(results)), squeeze=False, layout="constrained")
    for row_axes, result in zip(axes, results):
        for ax, surface in zip(row_axes, SURFACES):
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
            for i in (0, len(measured) // 2, len(measured) - 1):
                station = measured[i]
                points = [p for p in result["profiles"] if p["surface"] == surface and p["station"] == station["station"]]
                ax.plot([p["x_c"] for p in points], [p["z_c"] for p in points], label=f"y = {station['y_m']:.3f} m")
            ax.set(title=f"{result['name']} · {surface}", xlabel="x/c", ylabel="z/c", aspect="equal", ylim=(-0.10, 0.10))
            ax.grid(alpha=0.22)
            ax.legend(loc="lower right", ncol=3, fontsize=7)
    figure.savefig(out / "cad_sections.png", dpi=170)
    plt.close(figure)


def report(results, out, config):
    lines = [
        "# TALON spanwise aerodynamic loads", "",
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
                lines.append(f"{label} Outside sweep | — | — | — | — | — |")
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
        "| CAD export | V-tail cant (°) | Tail cut range from center (m) | Lifting-line lift change | VLM lift change |",
        "|---|---:|---:|---:|---:|",
    ])
    for result in results:
        detail = result["details"]
        checks = {row["solver"]: f"{row['lift_change_pct']:+.2f}%" for row in result["refinement"]}
        lines.append(f"| {result['name']} | {detail['tail_cant_deg']:.1f} | "
                     f"{detail['tail_root_y_m']:.3f}–{detail['tail_tip_y_m']:.3f} | "
                     f"{checks.get('Lifting line', '—')} | {checks.get('VLM', '—')} |")
    lines.extend([
        "", "The model mirrors 13 measured right main-wing side cuts and eight right V-tail cuts normal to the canted span. "
        "The main-wing root and tip are extrapolated. The buried V-tail root, rounded tail cap, wingtip hardware, "
        "fuselage and propulsion are outside the lifting-surface model. The exposed tail and main wing interact "
        "through the coupled vortex system.", "",
        "The analysis evaluates NeuralFoil polars at each strip’s effective incidence and Reynolds number and "
        "solves for the circulation that gives the same sectional lift. VLM uses the same fitted surfaces and "
        "sums six chordwise panel loads per span strip. The baseline discretization uses 84 strips and 504 VLM panels per export. "
        "Refinement changes from two to three subdivisions per "
        "fitted interval and from six to eight VLM chord panels, at each method’s original equal-lift incidence. "
        "The strip coefficients include the section-model confidence so low-confidence conditions can be identified.", "",
        "## Outputs", "",
        "- [Spanwise lift plots](span_loading.png), [lift sweeps](lift_sweep.png), and [CAD section overlays](cad_sections.png)",
        "- [Local strip loads and coefficients](spanwise_loads.csv), [integrated sweep](totals.csv), and [equal-lift loads](level_lift.csv)",
        "- [CAD stations](section_geometry.csv), [normalized coordinates](airfoil_coordinates.csv), and [mesh refinement](mesh_check.csv)",
        "- [AeroSandbox nonlinear lifting-line method](https://aerosandbox.readthedocs.io/en/master/autoapi/aerosandbox/aerodynamics/aero_3D/nonlinear_lifting_line/index.html)",
    ])
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "settings.json")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    models = choose_models(args.models, config)
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    angles = np.asarray(config["alpha_deg"], dtype=float)
    if len(angles) < 2 or not np.isfinite(angles).all() or len(np.unique(angles)) != len(angles):
        parser.error("alpha_deg must have at least two distinct, finite entries")
    if any(not np.isfinite(config[key]) or config[key] <= 0 for key in ("speed_m_s", "mass_kg")):
        parser.error("speed and mass must be finite and positive")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = (args.out or ROOT / "results" / f"spanwise-{stamp}").resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "settings_used.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    with ProcessPoolExecutor(max_workers=min(args.jobs, len(models))) as pool:
        pending = [(model, pool.submit(analyze_model, model, config)) for model in models]
        results = []
        for model, job in pending:
            results.append(job.result())
            print(f"Completed {model.name}", flush=True)
    for name, key in (
        ("totals.csv", "totals"), ("spanwise_loads.csv", "strips"), ("level_lift.csv", "level"),
        ("mesh_check.csv", "refinement"), ("section_geometry.csv", "geometry"), ("airfoil_coordinates.csv", "profiles"),
    ):
        write_csv(out / name, [row for result in results for row in result[key]])
    plot_loads(results, out)
    report(results, out, config)
    print(out, flush=True)


if __name__ == "__main__":
    main()
