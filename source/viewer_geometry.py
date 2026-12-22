"""Save analysis geometry that would otherwise only exist inside a solver."""

import json

import numpy as np


def vlm_panels(wings, chordwise, *, spanwise=1, camber=True):
    panels = []
    for wing in wings:
        if spanwise > 1:
            wing = wing.subdivide_sections(ratio=spanwise)
        points, faces = wing.mesh_thin_surface(method="quad", chordwise_resolution=chordwise, add_camber=camber)
        panels.append(points[faces])
    return np.concatenate(panels)


def save_panels(folder, label, panels, offset=0):
    """Write an OBJ with the original polygon boundaries, including quads."""
    folder.mkdir(parents=True, exist_ok=True)
    panels = np.asarray(panels)
    points, indices = np.unique((panels + offset).reshape(-1, 3), axis=0, return_inverse=True)
    with (folder / f"{label}.obj").open("w", encoding="ascii") as stream:
        np.savetxt(stream, points, fmt="v %.12g %.12g %.12g")
        np.savetxt(stream, indices.reshape(panels.shape[:2]) + 1, fmt="f " + " ".join(["%d"] * panels.shape[1]))


def save_sections(folder, wings, offset=0, *, measured=()):
    """Keep each section in body coordinates and in its original chord coordinates."""
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, section in enumerate(measured, 1):
        x, z = section.foil.T
        angle = np.radians(section.twist)
        xyz = section.leading + section.chord * np.column_stack((
            x * np.cos(angle) + z * np.sin(angle), np.zeros(len(x)),
            z * np.cos(angle) - x * np.sin(angle),
        ))
        rows.append(section_record(f"Measured cut {index}", xyz, section.foil,
                                   section.leading, section.chord, section.twist))
    for wing in wings:
        for index, section in enumerate(wing.xsecs):
            foil = np.asarray(section.airfoil.coordinates)
            origin = section.xyz_le + offset
            # Use the solver's own section frame for canted and vertical surfaces.
            x, _, z = wing._compute_frame_of_WingXSec(index)
            xyz = origin + section.chord * (foil[:, :1] * x + foil[:, 1:] * z)
            rows.append(section_record(f"{wing.name} · Station {index}", xyz, foil,
                                       origin, section.chord, section.twist))
            if wing.symmetric and np.any(np.abs(xyz[:, 1]) > 1e-9):
                rows[-1]["mirror"] = True
    (folder / "profiles.json").write_text(json.dumps(rows, allow_nan=False), encoding="utf-8")


def section_record(label, xyz, foil, origin, chord, twist):
    return dict(label=label, xyz=xyz.tolist(), xy=np.asarray(foil).tolist(),
                origin=np.asarray(origin).tolist(), chord=float(chord), twist=float(twist))
