"""Fit separate lifting surfaces and a slender body from a CAD preset."""

import aerosandbox as asb
import numpy as np
import shapely

from .bwb_geometry import envelope_section, tip_plates
from .geometry import load_mesh, outline, section_loops
from .span_aerodynamics import tail_wing


def wing_section(mesh, station, aft_limit, minimum_chord):
    for y in (station, station + 0.0004, station - 0.0004):
        loops = [loop for loop in section_loops(mesh, y)
                 if np.ptp(loop[:, 0]) > minimum_chord and loop[:, 0].max() < aft_limit]
        if loops:
            return envelope_section(max(loops, key=lambda loop: np.ptp(loop[:, 0])), y)
    raise ValueError(f"No closed, exposed wing section at y={station:.4f} m")


def extend_section(a, b, station):
    fraction = (station - a.xyz_le[1]) / (b.xyz_le[1] - a.xyz_le[1])
    return asb.WingXSec(xyz_le=a.xyz_le + fraction * (b.xyz_le - a.xyz_le),
                        chord=a.chord + fraction * (b.chord - a.chord),
                        twist=a.twist + fraction * (b.twist - a.twist), airfoil=a.airfoil)


def fuselage_sections(mesh, root_y):
    center = max(section_loops(mesh, 0.00015), key=lambda loop: np.ptp(loop[:, 0]))
    fore, aft = center[:, 0].min(), center[:, 0].max()
    rotated = mesh.copy()
    rotated.vertices = mesh.vertices[:, [1, 0, 2]]
    clip = shapely.box(-root_y, center[:, 1].min() - 0.005, root_y, center[:, 1].max() + 0.005)
    fractions = (1 - np.cos(np.linspace(0, np.pi, 49))) / 2
    stations = []
    for x in fore + (aft - fore) * fractions[1:-1]:
        for offset in (0, 0.0001, -0.0001):
            sections = section_loops(rotated, x + offset)
            if sections:
                patch = max((shapely.make_valid(shapely.Polygon(loop)).intersection(clip) for loop in sections),
                            key=lambda polygon: polygon.area)
                if patch.area > 1e-8:
                    stations.append((x + offset, patch.centroid.y, np.sqrt(patch.area / np.pi)))
                    break
    if len(stations) < 43:
        raise ValueError("Too many fuselage cross-sections were open or missing")
    return np.asarray([(fore, stations[0][1], 0), *stations, (aft, stations[-1][1], 0)])


def fit_avl_airframe(path, config, preset):
    mesh = load_mesh(path, config)
    mesh.vertices -= [mesh.bounds[0, 0], mesh.bounds[:, 1].mean(), 0]
    stations = np.asarray(preset["wing_stations_half_span"]) * mesh.extents[1] / 2
    minimum_chord = preset.get("minimum_wing_chord_m", 0.01 * mesh.extents[0])
    right = [wing_section(mesh, y, preset["wing_aft_limit_m"], minimum_chord) for y in stations]
    left = [wing_section(mesh, -y, preset["wing_aft_limit_m"], minimum_chord) for y in stations]
    mismatch = max(abs(a.chord - b.chord) for a, b in zip(right, left))
    twist_mismatch = max(abs(a.twist - b.twist) for a, b in zip(right, left))
    main = asb.Wing(name="Main wing", symmetric=True,
                    xsecs=[extend_section(right[0], right[1], 0), *right])
    tail, cant = tail_wing(mesh, np.zeros(3), config["tail_fit"])
    plates = tip_plates(mesh)
    if plates is None:
        raise ValueError("The CAD fit did not find the tip endplates")
    body = fuselage_sections(mesh, preset["fuselage_half_width_m"])
    info = dict(wing_chord_mismatch_mm=1000 * mismatch, wing_twist_mismatch_deg=twist_mismatch,
                tail_cant_deg=cant, root_y_m=float(right[0].xyz_le[1]))
    return mesh, (main, tail, plates), body, info


def fit_outline(surfaces, body):
    triangles = []
    for wing in surfaces:
        points, faces = wing.mesh_thin_surface(method="tri", chordwise_resolution=6)
        triangles.extend(points[faces])
    x, _, radius = body.T
    fuselage = shapely.Polygon(np.column_stack((np.r_[x, x[::-1]], np.r_[radius, -radius[::-1]])))
    fore, span, _ = np.eye(3)
    return outline(np.asarray(triangles), fore, span).union(fuselage)
