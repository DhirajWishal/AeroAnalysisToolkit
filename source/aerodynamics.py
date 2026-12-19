"""Low-order wing and section predictions using the same flight conditions."""

from pathlib import Path

import aerosandbox as asb
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq


def normalized_foil(name, coordinates):
    return asb.Airfoil(name=name, coordinates=coordinates).normalize().repanel(n_points_per_side=81)


def make_wing(stations, sections, tip_delta=0):
    foils = [sections[0], *sections, sections[-1]]
    fractions = stations[:, 1] / stations[-1, 1]
    return asb.Wing(name="Main wing", symmetric=True, xsecs=[
        asb.WingXSec(xyz_le=row[:3], chord=row[3], twist=row[4] + tip_delta * fraction, airfoil=foil)
        for row, fraction, foil in zip(stations, fractions, foils)
    ])


def conditions(settings):
    return asb.Atmosphere(altitude=settings["altitude_m"])


def reference(wing):
    # Fixed moment reference at the root quarter-chord, shared with VSPAERO.
    root = wing.xsecs[0]
    twist = np.radians(root.twist)
    moment = root.xyz_le + 0.25 * root.chord * np.array([np.cos(twist), 0, -np.sin(twist)])
    return dict(
        area_m2=float(wing.area()), span_m=float(wing.span()),
        mac_m=float(wing.mean_aerodynamic_chord()),
        moment_xyz_m=np.asarray(moment).tolist(),
    )


def wing_sweep(wing, refs, settings, use_vlm):
    airplane = asb.Airplane(
        xyz_ref=refs["moment_xyz_m"], wings=[wing],
        s_ref=refs["area_m2"], c_ref=refs["mac_m"], b_ref=refs["span_m"],
    )
    atmosphere = conditions(settings)
    alpha = np.asarray(settings["alpha_deg"], dtype=float)
    speed = settings["speed_m_s"]
    op = asb.OperatingPoint(atmosphere=atmosphere, velocity=speed, alpha=alpha)
    buildup = asb.AeroBuildup(airplane=airplane, op_point=op).run()
    rows = [
        dict(solver="AeroBuildup", alpha_deg=float(a), CL=float(lift), CD=float(drag), Cm=float(moment))
        for a, lift, drag, moment in zip(alpha, buildup["CL"], buildup["CD"], buildup["Cm"])
    ]
    if use_vlm:
        for a in alpha:
            case = asb.OperatingPoint(atmosphere=atmosphere, velocity=speed, alpha=float(a))
            vlm = asb.VortexLatticeMethod(
                airplane=airplane, op_point=case,
                spanwise_resolution=5, chordwise_resolution=5, align_trailing_vortices_with_wind=True,
            ).run()
            rows.append(dict(solver="AeroSandbox VLM", alpha_deg=float(a),
                             CL=float(vlm["CL"]), CD=float(vlm["CD"]), Cm=float(vlm["Cm"])))
    return rows


def required_lift(rows, refs, settings):
    atmosphere = conditions(settings)
    q = 0.5 * float(atmosphere.density()) * settings["speed_m_s"] ** 2
    target = settings["mass_kg"] * 9.80665 / (q * refs["area_m2"])
    alpha = np.array([row["alpha_deg"] for row in rows])
    lift = np.array([row["CL"] for row in rows])
    info = {"CL_required": target, "q_pa": q}
    brackets = np.flatnonzero((lift[:-1] <= target) & (lift[1:] >= target) & (np.diff(lift) > 0))
    if not len(brackets):
        return info
    i = brackets[0]
    roots = PchipInterpolator(alpha, lift - target)
    incidence = brentq(roots, alpha[i], alpha[i + 1])
    drag = float(PchipInterpolator(alpha, [row["CD"] for row in rows])(incidence))
    cm = float(PchipInterpolator(alpha, [row["Cm"] for row in rows])(incidence))
    return {**info, "alpha_to_match_lift_deg": incidence, "CD_at_required_lift": drag,
            "Cm_at_required_lift": cm, "wing_drag_at_required_lift_N": drag * q * refs["area_m2"],
            "wing_L_over_D_at_required_lift": target / drag if drag > 0 else None}


def section_polar(foil, angles, re, mach, n_crit, xfoil=None, log_dir=None, *,
                  neuralfoil_model="large", xfoil_panels=279, xfoil_iterations=100, xfoil_timeout=60,
                  xfoil_start_at=0):
    if xfoil is None:
        result = foil.get_aero_from_neuralfoil(alpha=angles, Re=re, mach=mach, n_crit=n_crit,
                                             model_size=neuralfoil_model, include_360_deg_effects=False)
        return {**result, "alpha": angles}
    return asb.XFoil(
        airfoil=foil, Re=re, mach=mach, n_crit=n_crit, max_iter=xfoil_iterations, timeout=xfoil_timeout,
        xfoil_repanel_n_points=xfoil_panels,
        xfoil_command=[str(xfoil)], working_directory=log_dir,
    ).alpha(angles, start_at=xfoil_start_at)


def airfoil_sweep(foil, chord, settings, xfoil: Path | None, log_dir: Path, *, neuralfoil_model="large"):
    atmosphere = conditions(settings)
    speed = settings["speed_m_s"]
    re = float(speed * chord / atmosphere.kinematic_viscosity())
    mach = float(speed / atmosphere.speed_of_sound())
    angles = np.asarray(settings["alpha_deg"], dtype=float)
    nf = section_polar(foil, angles, re, mach, settings["n_crit"], neuralfoil_model=neuralfoil_model)
    rows = [dict(solver="NeuralFoil", alpha_deg=a, CL=l, CD=d, Cm=m, confidence=c, reynolds=re, mach=mach)
            for a, l, d, m, c in zip(angles, nf["CL"], nf["CD"], nf["CM"], nf["analysis_confidence"])]
    xfoil_rows, status = xfoil_sweep(foil, angles, re, mach, settings["n_crit"], xfoil, log_dir)
    return [*rows, *xfoil_rows], status


def xfoil_sweep(foil, angles, re, mach, n_crit, xfoil, log_dir, **polar_options):
    if xfoil is None:
        return [], "XFOIL executable unavailable"
    log_dir.mkdir(parents=True, exist_ok=True)
    try:
        result = section_polar(foil, angles, re, mach, n_crit, xfoil, log_dir.resolve(), **polar_options)
        rows = [dict(solver="XFOIL", alpha_deg=a, CL=l, CD=d, Cm=m, reynolds=re, mach=mach)
                for a, l, d, m in zip(result["alpha"], result["CL"], result["CD"], result["CM"])]
    except (asb.XFoil.XFoilError, OSError, RuntimeError, ValueError, KeyError) as error:
        return [], f"XFOIL failed ({error})"
    return rows, f"XFOIL converged at {len(rows)}/{len(angles)} requested angles"
