"""CAD geometry diagnostics and section extraction in body coordinates."""

from dataclasses import dataclass
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree
import shapely
import trimesh


STL_UNITS = {"mm": 0.001, "cm": 0.01, "m": 1, "in": 0.0254, "ft": 0.3048}


def body_transform(forward: str, up: str) -> np.ndarray:
    """Map signed CAD axes into the right-handed aft/span/up convention."""
    axes = dict(zip("xyz", np.eye(3)))

    def vector(axis):
        key = axis.lower().lstrip("+-")
        if axis.lower() not in (key, "+" + key, "-" + key) or key not in axes:
            raise ValueError(f"Invalid CAD axis {axis!r}. Use x, y, z, or their signed forms.")
        return axes[key] * (-1 if axis.startswith("-") else 1)

    aft = -vector(forward)
    vertical = vector(up)
    if np.dot(aft, vertical):
        raise ValueError("CAD forward and up must use different axes")
    return np.stack((aft, np.cross(vertical, aft), vertical))


def load_mesh(path: Path, settings: dict) -> trimesh.Trimesh:
    if path.suffix.lower() == ".stl":
        scale = STL_UNITS[settings.get("stl_units", "mm")]
        with path.open("rb") as source:
            native = trimesh.load_mesh(source, file_type="stl", process=False)
    elif path.suffix.lower() in {".step", ".stp"}:
        if verified := settings.get("_verified_step_meshes", {}).get(str(path.resolve())):
            return load_mesh(Path(verified), dict(settings, stl_units="mm"))
        # FreeCAD's tessellator exports coordinates in millimetres.
        scale = 0.001
        if not settings.get("freecad_python"):
            raise ValueError("STEP input requires freecad_python in the settings or AERO_FREECAD_PYTHON")
        step_python = Path(settings["freecad_python"])
        worker = Path(__file__).resolve().with_name("step_worker.py")
        with TemporaryDirectory(prefix="aero-step-") as temporary:
            mesh_path = Path(temporary) / "surface.stl"
            command = [str(step_python), str(worker), str(path.resolve()), str(mesh_path),
                       str(settings["step_deflection_mm"]), str(settings["step_angular_deflection_rad"])]
            try:
                process = subprocess.run(command, capture_output=True, text=True, timeout=90, check=False)
            except subprocess.TimeoutExpired as error:
                raise ValueError(f"STEP tessellation timed out for {path.name}") from error
            if process.returncode or not mesh_path.is_file():
                raise ValueError(f"STEP tessellation failed: {process.stderr.strip() or process.stdout.strip()}")
            with mesh_path.open("rb") as source:
                native = trimesh.load_mesh(source, file_type="stl", process=False)
    else:
        raise ValueError(f"Unsupported model format: {path.suffix}")
    vertices, faces = native.vertices * scale, native.faces
    if not len(faces) or not np.isfinite(vertices).all():
        raise ValueError(f"{path.name} has no finite triangular surface")
    transform = body_transform(settings.get("forward_axis", "-x"), settings.get("up_axis", "z"))
    body_vertices = vertices @ transform.T
    mesh = trimesh.Trimesh(body_vertices, faces, process=False)
    mesh.merge_vertices(digits_vertex=7)
    mesh.remove_unreferenced_vertices()
    return mesh


def outline(triangles: np.ndarray, direction_a: np.ndarray, direction_b: np.ndarray):
    """Project every triangle and union its footprint, counting overlaps once."""
    projected = triangles @ np.stack((direction_a, direction_b), axis=1)
    edges = projected[:, 1:] - projected[:, :1]
    determinant = edges[:, 0, 0] * edges[:, 1, 1] - edges[:, 0, 1] * edges[:, 1, 0]
    polygons = shapely.polygons(projected[np.abs(determinant) > 1e-13])
    return shapely.union_all(polygons, grid_size=1e-7)


def geometry_metrics(mesh, angles):
    usable = mesh.nondegenerate_faces(height=1e-8)
    unique = mesh.unique_faces()
    edges = mesh.edges_unique_inverse.reshape(-1, 3)[usable & unique]
    counts = np.bincount(edges.ravel(), minlength=len(mesh.edges_unique))
    x, y, z = np.eye(3)
    top = outline(mesh.triangles[usable & unique], x, y)
    side = outline(mesh.triangles[usable & unique], x, z)
    front = []
    for angle in angles:
        alpha = np.radians(angle)
        lift_direction = z * np.cos(alpha) - x * np.sin(alpha)
        front.append(outline(mesh.triangles[usable & unique], y, lift_direction).area)
    span, length, height = mesh.extents[[1, 0, 2]]
    stats = {
        "span_m": span,
        "length_m": length,
        "height_m": height,
        "planform_silhouette_m2": top.area,
        "side_silhouette_m2": side.area,
        "surface_triangle_area_m2": float(mesh.area_faces[usable & unique].sum()),
        "triangles": len(mesh.faces),
        "degenerate_triangles": int((~usable).sum()),
        "duplicate_triangles": int((~unique).sum()),
        "boundary_edges": int((counts == 1).sum()),
        "nonmanifold_edges": int((counts > 2).sum()),
    }
    return stats, top, side, front


@dataclass
class Section:
    leading: np.ndarray
    chord: float
    twist: float
    foil: np.ndarray


def section_loops(mesh, y):
    # Intersect the surface with a spanwise station. Weld only section endpoints.
    segments = trimesh.intersections.mesh_plane(mesh, [0, 1, 0], [0, y, 0])
    if len(segments) == 0:
        return []
    points = segments[:, :, [0, 2]].reshape(-1, 2)
    parents = list(range(len(points)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for i, j in cKDTree(points).query_pairs(2e-6):
        parents[root(i)] = root(j)
    keys = [root(i) for i in range(len(points))]
    edges = {tuple(sorted((a, b))) for a, b in zip(keys[::2], keys[1::2]) if a != b}
    lines = shapely.linestrings(points[np.asarray(sorted(edges), dtype=int)]) if edges else []
    polygons = shapely.polygonize(lines)
    return [np.asarray(polygon.exterior.coords)[:-1] for polygon in polygons.geoms]


def read_section(mesh, y, minimum_chord, aft_max):
    loops = section_loops(mesh, y)
    candidates = [loop for loop in loops if np.ptp(loop[:, 0]) >= minimum_chord
                  and np.max(loop[:, 0]) <= aft_max]
    if not candidates:
        raise ValueError(f"no closed main-wing outline at body y={y:.4f} m")
    return section_from_loop(max(candidates, key=lambda pts: np.ptp(pts[:, 0])), y)


def section_from_loop(loop, y):
    """Convert a closed chord-normal outline into a station and Selig coordinates."""
    leading = loop[np.argmin(loop[:, 0])]
    trailing = loop[np.argmax(loop[:, 0])]
    axis = trailing - leading
    chord = float(np.linalg.norm(axis))
    tangent = axis / chord
    normal = np.array([-tangent[1], tangent[0]])
    foil = (loop - leading) @ np.stack((tangent, normal), axis=1) / chord
    # Selig coordinates run from upper trailing edge around the leading edge.
    foil = np.roll(foil, -np.argmax(foil[:, 0]), axis=0)
    if np.sum(foil[:, 0] * np.roll(foil[:, 1], -1) - foil[:, 1] * np.roll(foil[:, 0], -1)) < 0:
        foil = np.concatenate((foil[:1], foil[:0:-1]))
    return Section(np.array([leading[0], y, leading[1]]),
                   chord, -float(np.degrees(np.arctan2(axis[1], axis[0]))),
                   np.vstack((foil, foil[0])))


def fit_main_wing(mesh, settings):
    """Use the two wing halves to audit the symmetric, centerline-extrapolated fit."""
    span = mesh.extents[1]
    center = float(mesh.bounds[:, 1].mean())
    half_span = span * 0.5
    fractions = np.asarray(settings["stations_fraction"], dtype=float)
    if len(fractions) < 3 or not np.all(np.diff(fractions) > 0) or fractions[0] <= 0 or fractions[-1] >= 1:
        raise ValueError("stations_fraction needs at least three increasing values between 0 and 1")
    minimum_chord = settings["minimum_chord_m"]
    if minimum_chord is None:
        minimum_chord = 0.01 * mesh.extents[0]
    aft_limit = settings["aft_limit_m"]
    aft_max = mesh.bounds[0, 0] + aft_limit if aft_limit is not None else mesh.bounds[1, 0]
    right, left = [
        [read_section(mesh, center + sign * f * half_span, minimum_chord, aft_max)
         for f in fractions]
        for sign in (1, -1)
    ]
    xyz = np.stack([section.leading for section in right])
    xyz[:, 0] -= mesh.bounds[0, 0]
    xyz[:, 1] -= center
    xyz[:, 2] -= xyz[0, 2]
    chords = np.array([section.chord for section in right])
    twists = np.array([section.twist for section in right])
    # Extrapolate short end regions from adjacent measured stations.
    values = np.column_stack((xyz, chords, twists))
    root = values[0] - fractions[0] * (values[1] - values[0]) / (fractions[1] - fractions[0])
    tip_fraction = settings["tip_fraction"]
    if not fractions[-1] < tip_fraction <= 1:
        raise ValueError("tip_fraction must exceed the last measured station and be at most 1")
    tip = values[-1] + (tip_fraction - fractions[-1]) * (values[-1] - values[-2]) / (fractions[-1] - fractions[-2])
    if min(root[3], tip[3]) <= 0:
        raise ValueError("wing end extrapolation produced a nonpositive chord")
    root[1] = 0.0
    mismatch = max(abs(a.chord - b.chord) for a, b in zip(right, left))
    return np.vstack((root, values, tip)), right, mismatch
