"""Coupled, nonlinear strip loading and a vortex-lattice cross-check."""

from dataclasses import dataclass

import aerosandbox as asb
from aerosandbox.aerodynamics.aero_3D.singularities.uniform_strength_horseshoe_singularities import (
    calculate_induced_velocity_horseshoe,
)
import neuralfoil as nf
import numpy as np
from scipy.optimize import root

from .aerodynamics import conditions, make_wing, normalized_foil, reference
from .geometry import fit_main_wing, section_from_loop, section_loops

MAIN_CUTS = (0.16, 0.20, 0.27, 0.35, 0.45, 0.55, 0.65, 0.75, 0.84, 0.90, 0.93, 0.96, 0.98)
TAIL_CUT_COUNT = 8


def tail_outline(mesh, y, x_nose, leading_min, trailing_min, chord_min):
    candidates = [
        loop for loop in section_loops(mesh, y)
        if loop[:, 0].min() - x_nose > leading_min
        and loop[:, 0].max() - x_nose > trailing_min
        and np.ptp(loop[:, 0]) > chord_min
    ]
    return max(candidates, key=lambda loop: np.ptp(loop[:, 0]), default=None)


def tail_wing(mesh, origin, settings):
    # Use vertical CAD cuts to locate the exposed tail and estimate its cant.
    length, span, _ = mesh.extents
    thresholds = (
        settings.get("leading_aft_min_m") or 0.50 * length,
        settings.get("trailing_aft_min_m") or 0.75 * length,
        settings.get("minimum_chord_m") or 0.08 * length,
    )
    start = settings.get("probe_start_m") or span / 30
    stop = min(settings.get("probe_stop_m") or span / 4, span / 4)
    step = settings.get("probe_step_m") or span / 300
    if not 0 < step < stop - start:
        raise ValueError("The V-tail probe interval is too small")
    probes = np.arange(start, stop, step)
    observed = []
    for offset in probes:
        loop = tail_outline(mesh, origin[1] + offset, origin[0], *thresholds)
        if loop is not None:
            observed.append((offset, loop[np.argmin(loop[:, 0]), 1] - origin[2]))
    if len(observed) < TAIL_CUT_COUNT:
        raise ValueError("Could not identify a continuous exposed V-tail in the CAD cuts")
    y, z = np.transpose(observed)
    if np.any(np.diff(y) > 2.002 * step):
        raise ValueError("Gap between the exposed tail cuts")
    slope, z_at_center = np.polyfit(y, z, 1)
    cant = np.arctan(slope)
    cos, sin = np.cos(cant), np.sin(cant)
    rotation = np.array([[1, 0, 0], [0, cos, sin], [0, -sin, cos]])
    rotated = mesh.copy()
    rotated.vertices = (mesh.vertices - origin) @ rotation.T

    # Sample the airfoil normal to the canted span and stop short of the edge of
    # the exposed root and the rounded cap, where a cut can include other faces.
    sections = []
    for offset in np.linspace(y[0] + step, y[-1] - step, TAIL_CUT_COUNT):
        normal_station = cos * offset + sin * (z_at_center + slope * offset)
        loop = tail_outline(rotated, normal_station, 0, *thresholds)
        if loop is None:
            raise ValueError(f"Could not extract a closed V-tail foil near y={offset:.3f} m")
        section = section_from_loop(loop, normal_station)
        sections.append(asb.WingXSec(
            xyz_le=section.leading @ rotation,
            chord=section.chord,
            twist=section.twist,
            airfoil=normalized_foil("CAD tail section", section.foil),
        ))
    return asb.Wing(name="V-tail", xsecs=sections, symmetric=True), float(np.degrees(cant))


def fit_airplane(mesh, config):
    settings = dict(config["wing_fit"], stations_fraction=config.get("span_stations_fraction", MAIN_CUTS))
    stations, sections, chord_mismatch = fit_main_wing(mesh, settings)
    baseline, baseline_sections, _ = fit_main_wing(mesh, config["wing_fit"])
    # Use the wider first-pass station spacing for the buried root extrapolation.
    stations[0] = baseline[0]
    stations[0, 2] += baseline_sections[0].leading[2] - sections[0].leading[2]
    main = make_wing(stations, [
        normalized_foil("CAD main wing section", section.foil) for section in sections
    ])
    origin = np.array([mesh.bounds[0, 0], mesh.bounds[:, 1].mean(), sections[0].leading[2]])
    wings = [main]
    tail_mode = config.get("tail_mode", "auto")
    details = dict(main_chord_mismatch_mm=chord_mismatch * 1000, tail_status="Disabled by request")
    if tail_mode != "none":
        try:
            tail, cant = tail_wing(mesh, origin, config["tail_fit"])
        except ValueError as error:
            if tail_mode == "vtail":
                raise
            details["tail_status"] = str(error)
        else:
            wings.append(tail)
            details.update(tail_cant_deg=cant, tail_root_y_m=tail.xsecs[0].xyz_le[1],
                           tail_tip_y_m=tail.xsecs[-1].xyz_le[1], tail_status="Fitted exposed V-tail")
    refs = reference(main)
    return asb.Airplane(
        wings=wings, xyz_ref=refs["moment_xyz_m"],
        s_ref=refs["area_m2"], b_ref=refs["span_m"], c_ref=refs["mac_m"],
    ), details, origin


def discretize_span(airplane, elements):
    """Retain each CAD station and divide its neighboring intervals into strips."""
    interval_widths = np.concatenate([
        np.diff([section.xyz_le[1] for section in wing.xsecs]) for wing in airplane.wings
    ])
    intervals = len(interval_widths)
    if elements % 2 or elements < 2 * intervals:
        raise ValueError(
            f"{elements} spanwise elements is incompatible with the fitted symmetric geometry. "
            f"Use an even count of at least {2 * intervals} to retain every CAD station."
        )

    # Give each half of the aircraft identical subdivisions. For counts that
    # aren't multiples of the fitted intervals, split the widest intervals first.
    divisions, extra = divmod(elements // 2, intervals)
    counts = np.full(intervals, divisions, dtype=int)
    counts[np.argsort(-interval_widths, kind="stable")[:extra]] += 1
    meshed = airplane.copy()
    meshed.wings = []
    first = 0
    for wing in airplane.wings:
        last = first + len(wing.xsecs) - 1
        sections = []
        segment = wing.copy()
        for left, right, count in zip(wing.xsecs[:-1], wing.xsecs[1:], counts[first:last]):
            if count == 1:
                sections.append(left)
            else:
                segment.xsecs = [left, right]
                sections.extend(segment.subdivide_sections(int(count)).xsecs[:-1])
        meshed_wing = wing.copy()
        meshed_wing.xsecs = [*sections, wing.xsecs[-1]]
        meshed.wings.append(meshed_wing)
        first = last
    return meshed


@dataclass
class Case:
    lift: np.ndarray
    drag: np.ndarray
    cm: float
    cdp: float | None = None
    circulation: np.ndarray | None = None
    section_data: dict | None = None
    residual: float | None = None


class SpanSolvers:
    """Use identical span strips for the lifting line and chordwise-resolved VLM."""

    def __init__(self, airplane, config, span_subdivisions, chordwise_resolution):
        self.airplane = airplane
        self.atmosphere = conditions(config)
        self.speed = config["speed_m_s"]
        self.n_crit = config["n_crit"]
        self.rho = float(self.atmosphere.density())
        self.nu = float(self.atmosphere.kinematic_viscosity())
        self.q = self.rho * self.speed**2 / 2
        self.chordwise_resolution = chordwise_resolution
        self.guesses = {}
        panels, foils, surfaces = [], [], []
        for wing in airplane.wings:
            if span_subdivisions > 1:
                wing = wing.subdivide_sections(span_subdivisions, spacing_function=np.linspace)
            points, faces = wing.mesh_thin_surface(method="quad", chordwise_resolution=1, add_camber=False)
            panels.extend(points[faces])
            kulfan = [xsec.airfoil.to_kulfan_airfoil() for xsec in wing.xsecs]
            blended = [
                {key: 0.5 * (left.kulfan_parameters[key] + right.kulfan_parameters[key])
                 for key in left.kulfan_parameters}
                for left, right in zip(kulfan[:-1], kulfan[1:])
            ]
            foils.extend(blended * 2)
            surfaces.extend([wing.name] * len(faces))
        self.parameters = {key: np.asarray([foil[key] for foil in foils]).T for key in foils[0]}
        self.surfaces = np.asarray(surfaces)
        fl, bl, br, fr = np.asarray(panels).transpose(1, 0, 2)
        self.interval_y = np.sort(np.column_stack([fl[:, 1], fr[:, 1]]), axis=1)
        self.span_width = np.diff(self.interval_y, axis=1).ravel()
        cross = np.cross(fr - bl, fl - br)
        cross_norm = np.linalg.norm(cross, axis=1)
        self.normal = cross / cross_norm[:, None]
        self.area = cross_norm / 2
        self.left = 0.75 * fl + 0.25 * bl
        self.right = 0.75 * fr + 0.25 * br
        self.center = (self.left + self.right) / 2
        self.bound = self.right - self.left
        self.chord = np.linalg.norm((bl + br - fl - fr) / 2, axis=1)
        self.forward = np.cross(self.normal, self.bound / np.linalg.norm(self.bound, axis=1)[:, None])
        self.panel_options = dict(
            spanwise_resolution=span_subdivisions, spanwise_spacing_function=np.linspace,
            align_trailing_vortices_with_wind=True,
        )

    def operating_point(self, alpha):
        return asb.OperatingPoint(atmosphere=self.atmosphere, velocity=self.speed, alpha=float(alpha))

    @staticmethod
    def wind_loads(op, forces):
        x, _, z = op.convert_axes(*forces.T, from_axes="geometry", to_axes="wind")
        return -np.asarray(z), -np.asarray(x)

    def lifting_line(self, alpha):
        op = self.operating_point(alpha)
        freestream = np.asarray(op.compute_freestream_velocity_geometry_axes())
        influence = np.asarray(calculate_induced_velocity_horseshoe(
            x_field=self.center[:, 0, None], y_field=self.center[:, 1, None], z_field=self.center[:, 2, None],
            x_left=self.left[None, :, 0], y_left=self.left[None, :, 1], z_left=self.left[None, :, 2],
            x_right=self.right[None, :, 0], y_right=self.right[None, :, 1], z_right=self.right[None, :, 2],
            trailing_vortex_direction=freestream / self.speed, gamma=1.0, vortex_core_radius=1e-8,
        ))

        def sections(gamma):
            velocity = freestream + (influence @ gamma).T
            speed = np.linalg.norm(velocity, axis=1)
            alpha_eff = np.degrees(np.arcsin(np.clip(np.sum(velocity * self.normal, axis=1) / speed, -1, 1)))
            speed_normal = -np.sum(velocity * self.forward, axis=1)
            reynolds = np.maximum(speed_normal, 1e-3) * self.chord / self.nu
            polar = nf.get_aero_from_kulfan_parameters(
                self.parameters, alpha=alpha_eff, Re=reynolds, n_crit=self.n_crit, model_size="large",
            )
            cross = np.cross(velocity, self.bound)
            cl_circulation = 2 * gamma * np.linalg.norm(cross, axis=1) / (speed_normal**2 * self.area)
            return cl_circulation - polar["CL"], velocity, speed, alpha_eff, reynolds, polar

        # Continuation keeps the solution near the attached-flow branch.
        initial = self.guesses[min(self.guesses, key=lambda a: abs(a - alpha))] if self.guesses else np.zeros(len(self.area))
        solved = root(lambda gamma: sections(gamma)[0], initial, tol=1e-9)
        residual, velocity, speed, alpha_eff, reynolds, polar = sections(solved.x)
        error = float(np.max(np.abs(residual)))
        if not np.isfinite(error) or error > 1e-6 or np.any(reynolds < 1000):
            raise ValueError(f"Lifting line at {alpha:+.3f}° did not converge to a valid strip solution (residual {error:.3g})")
        self.guesses[alpha] = solved.x
        induced = self.rho * np.cross(velocity, self.bound) * solved.x[:, None]
        profile = (self.rho / 2 * speed * self.area * polar["CD"])[:, None] * velocity
        forces = induced + profile
        lift, drag = self.wind_loads(op, forces)
        _, profile_drag = self.wind_loads(op, profile)
        moment = np.cross(self.center - self.airplane.xyz_ref, forces)[:, 1]
        moment += self.rho / 2 * speed**2 * self.chord**2 * self.bound[:, 1] * polar["CM"]
        ref_force = self.q * self.airplane.s_ref
        return Case(
            lift, drag, float(sum(moment) / (ref_force * self.airplane.c_ref)),
            cdp=float(sum(profile_drag) / ref_force), circulation=solved.x, residual=error,
            section_data=dict(alpha_eff_deg=alpha_eff, reynolds=reynolds, cl_2d=polar["CL"],
                              cd_2d=polar["CD"], cm_2d=polar["CM"], confidence=polar["analysis_confidence"]),
        )

    def vlm(self, alpha):
        op = self.operating_point(alpha)
        lattice = asb.VortexLatticeMethod(
            self.airplane, op, chordwise_resolution=self.chordwise_resolution, **self.panel_options,
        )
        result = lattice.run()
        forces = lattice.forces_geometry.reshape(len(self.area), self.chordwise_resolution, 3).sum(axis=1)
        chordwise_y = np.sort(np.column_stack([lattice.front_left_vertices[:, 1], lattice.front_right_vertices[:, 1]]), axis=1)
        # Camber displaces the geometric leading vertices slightly on canted surfaces.
        if not np.allclose(chordwise_y[::self.chordwise_resolution], self.interval_y, atol=5e-4, rtol=0):
            raise ValueError("VLM panels do not match the lifting-line span strips")
        lift, drag = self.wind_loads(op, forces)
        if not np.allclose([sum(lift), sum(drag)], [result["L"], result["D"]]):
            raise ValueError("VLM strip loads do not recover the total forces")
        return Case(lift, drag, float(result["Cm"]))
