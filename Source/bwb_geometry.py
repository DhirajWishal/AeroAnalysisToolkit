"""CAD-derived outer-mold-line sections for the fast full-airframe model."""

import aerosandbox as asb
import numpy as np

from .aerodynamics import normalized_foil
from .geometry import load_mesh, section_loops
from .span_aerodynamics import tail_wing

# Resolve the rapidly changing centerbody/wing junction as well as the outer wing.
SPAN_STATIONS = (0, .025, .05, .075, .095, .112, .125, .137, .155, .19,
                 .30, .45, .55, .65, .75, .88, .96, .993)


def envelope_section(loop, station):
    """Sample the upper and lower exterior of a CAD cut, including blunt sections."""
    first, last = loop, np.roll(loop, -1, axis=0)
    x_min, x_max = loop[:, 0].min(), loop[:, 0].max()
    width = x_max - x_min
    spacing = (1 - np.cos(np.linspace(0, np.pi, 49))) / 2
    stations = x_min + width * (0.00005 + 0.9999 * spacing)
    upper, lower = [], []
    for x in stations:
        cross = (first[:, 0] <= x) != (last[:, 0] <= x)
        a, b = first[cross], last[cross]
        heights = a[:, 1] + (x - a[:, 0]) / (b[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
        if len(heights) < 2:
            raise ValueError(f"Incomplete contour at spanwise station {station:.4f} m")
        upper.append(float(max(heights)))
        lower.append(float(min(heights)))
    leading = np.array([x_min, (upper[0] + lower[0]) / 2])
    trailing = np.array([x_max, (upper[-1] + lower[-1]) / 2])
    axis = trailing - leading
    chord = np.linalg.norm(axis)
    tangent = axis / chord
    normal = np.array([-tangent[1], tangent[0]])
    outline = np.concatenate((
        np.column_stack((stations[1:], upper[1:]))[::-1],
        leading[None, :],
        np.column_stack((stations[1:], lower[1:])),
    ))
    coordinates = (outline - leading) @ np.column_stack((tangent, normal)) / chord
    return asb.WingXSec(
        xyz_le=np.array([leading[0], station, leading[1]]),
        chord=float(chord), twist=-float(np.degrees(np.arctan2(axis[1], axis[0]))),
        airfoil=normalized_foil("CAD outer envelope", coordinates),
    )


def wing_body(mesh):
    half_span = mesh.extents[1] / 2
    sections = []
    for fraction in SPAN_STATIONS:
        station = fraction * half_span
        # A plane a small distance off center avoids planes coincident with CAD seams.
        sample = station if station else half_span * 0.0001
        for offset in (0, 0.0002, -0.0002, 0.0005, -0.0005, 0.001, -0.001, 0.002, -0.002):
            measured = sample + half_span * offset
            loops = [p for p in section_loops(mesh, measured) if np.ptp(p[:, 0]) >= 0.07 * mesh.extents[0]]
            if loops:
                break
        if not loops:
            raise ValueError(f"No closed wing-body section at {station:.3f} m from center")
        # Select the forward contour. At inboard stations it is the centerbody
        # itself, while the exposed tail is a separate, aft contour.
        foremost = min(p[:, 0].min() for p in loops)
        candidates = [p for p in loops if p[:, 0].min() <= foremost + 0.002 * mesh.extents[0]]
        loop = max(candidates, key=lambda p: np.ptp(p[:, 0]))
        sections.append(envelope_section(loop, measured if station else 0))
    return asb.Wing(name="Blended wing and centerbody", xsecs=sections, symmetric=True)


def tip_plates(mesh):
    half_span = mesh.extents[1] / 2
    fringe = mesh.vertices[mesh.vertices[:, 1] > 0.992 * half_span]
    if not len(fringe) or np.ptp(fringe[:, 2]) < 0.035 * mesh.extents[1]:
        return None

    # The plate sections are horizontal cuts through the outermost vertical skin.
    # Rotate their chord-normal coordinate into the same section reader.
    rotated = mesh.copy()
    rotated.vertices = mesh.vertices[:, [0, 2, 1]] * [1, 1, -1]
    lower, upper = fringe[:, 2].min(), fringe[:, 2].max()
    trim = 0.005 * (upper - lower)
    sections = []
    for height in np.linspace(lower + trim, upper - trim, 5):
        candidates = [p for p in section_loops(rotated, height) if
                      p[:, 1].max() < -0.96 * half_span and np.ptp(p[:, 0]) > 0.03 * mesh.extents[0]]
        if not candidates:
            raise ValueError(f"Wingtip plate detected, but its contour is open at z={height:.3f} m")
        section = envelope_section(max(candidates, key=lambda p: np.ptp(p[:, 0])), height)
        x, z, neg_y = section.xyz_le
        section.xyz_le = np.array([x, -neg_y, z])
        sections.append(section)
    return asb.Wing(name="Tip endplates", xsecs=sections, symmetric=True)


def fit_full_airframe(path, config):
    mesh = load_mesh(path, config)
    mesh.vertices -= [mesh.bounds[0, 0], mesh.bounds[:, 1].mean(), 0]
    main = wing_body(mesh)
    surfaces = [main]
    notes = []
    mode = config.get("tail_mode", "auto")
    if mode == "none":
        notes.append("Tail omitted by the selected tail setting.")
    else:
        try:
            tail, _ = tail_wing(mesh, np.zeros(3))
        except ValueError as error:
            if mode == "talon":
                raise
            notes.append(f"No separately fitted TALON V-tail ({error}). Supply a native OpenVSP model for a different empennage.")
        else:
            surfaces.append(tail)
    plates = tip_plates(mesh)
    if plates is not None:
        surfaces.append(plates)
    return mesh, surfaces, notes
