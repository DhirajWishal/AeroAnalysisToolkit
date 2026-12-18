"""Prepare and check a closed CAD exterior for the thick-panel solver."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
import trimesh

from .geometry import load_mesh


def closed_exterior(path, config):
    mesh = load_mesh(path, config)
    mesh.update_faces(mesh.nondegenerate_faces(height=1e-10) & mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    if mesh.is_winding_consistent and mesh.volume < 0:
        mesh.invert()
    if not mesh.is_volume or mesh.body_count != 1 or not mesh.nondegenerate_faces(height=1e-10).all():
        incidence = np.bincount(mesh.edges_unique_inverse)
        boundary = np.count_nonzero(incidence == 1)
        nonmanifold = np.count_nonzero(incidence > 2)
        raise ValueError(f"Expected one watertight, oriented exterior. Found {boundary} boundary edges "
                         f"and {nonmanifold} nonmanifold edges")
    origin = np.array([mesh.bounds[0, 0], mesh.bounds[:, 1].mean(), 0])
    mesh.vertices -= origin
    metrics = dict(vertices=len(mesh.vertices), triangles=len(mesh.faces), surface_m2=float(mesh.area),
                   volume_m3=float(mesh.volume), euler_number=int(mesh.euler_number),
                   origin_m=origin.tolist())
    return mesh, metrics


def write_cart3d(path, mesh):
    with path.open("w", encoding="ascii") as file:
        file.write(f"{len(mesh.vertices)} {len(mesh.faces)}\n")
        np.savetxt(file, mesh.vertices, fmt="%.13g")
        np.savetxt(file, mesh.faces + 1, fmt="%d")
        file.write("1\n" * len(mesh.faces))


def edge_path(mesh, curve, tolerance=0.0008):
    """Follow connected mesh edges along a sampled STEP curve."""
    tree = cKDTree(curve)
    _, nearest = tree.query(mesh.vertices)
    sides = np.clip(nearest[:, None] + [-1, 0], 0, len(curve) - 2)
    vector = curve[sides + 1] - curve[sides]
    offset = mesh.vertices[:, None] - curve[sides]
    length2 = np.einsum("...i,...i->...", vector, vector)
    fraction = np.divide(np.einsum("...i,...i->...", offset, vector), length2,
                         out=np.zeros_like(length2), where=length2 > 0)
    error = np.linalg.norm(offset - np.clip(fraction, 0, 1)[:, :, None] * vector, axis=2).min(axis=1)
    edges = mesh.edges_unique[np.all(error[mesh.edges_unique] <= tolerance, axis=1)]
    cost = np.linalg.norm(np.diff(mesh.vertices[edges], axis=1)[:, 0], axis=1)
    cost *= 1 + 30 * error[edges].mean(axis=1) / tolerance
    graph = coo_matrix((cost, edges.T), shape=(len(mesh.vertices), len(mesh.vertices))).tocsr()
    distances, (start, end) = cKDTree(mesh.vertices).query(curve[[0, -1]])
    if start == end or distances.max() > tolerance:
        raise ValueError("CAD wake endpoints did not match surface vertices")
    lengths, predecessor = dijkstra(graph, directed=False, indices=start, return_predecessors=True)
    if not np.isfinite(lengths[end]):
        raise ValueError("CAD wake curve did not match a connected surface edge path")
    nodes = [int(end)]
    while nodes[-1] != start:
        nodes.append(int(predecessor[nodes[-1]]))
    return nodes[::-1]


def wake_paths(mesh, curves, groups, tolerance=0.0008):
    result = {}
    for name, edges in groups.items():
        path = []
        for edge in edges:
            try:
                segment = edge_path(mesh, curves[str(abs(edge))], tolerance)
            except ValueError as error:
                raise ValueError(f"{name}, STEP edge {abs(edge)}. {error}") from error
            if edge < 0:
                segment.reverse()
            if path and path[-1] != segment[0]:
                raise ValueError(f"STEP edges in wake {name} do not join")
            path.extend(segment if not path else segment[1:])
        if len(path) < 2 or len(set(path)) != len(path):
            raise ValueError(f"Expected a simple open edge path for wake {name}")
        result[name] = path
    return result


def isolate_wake_edges(mesh, wakes):
    """Prevent VSPAERO from joining adjacent wakes through ordinary surface edges."""
    intended = {tuple(sorted((a, b))) for path in wakes.values() for a, b in zip(path, path[1:])}
    nodes = {node for path in wakes.values() for node in path}
    if len(nodes) != sum(map(len, wakes.values())):
        raise ValueError("Wake lines meet at a common vertex. Define a single continuous line or separate the attachments")
    unintended = [tuple(edge) for edge in mesh.edges_unique if edge[0] in nodes and edge[1] in nodes
                  and tuple(edge) not in intended]
    if not unintended:
        return mesh, 0
    separated, _ = split_surface_edges(mesh, {edge: 2 for edge in unintended})
    return separated, len(unintended)


def refine_wake_edges(mesh, wakes, max_length):
    """Resample the wake attachments without moving the surface."""
    segments = {(a, b): int(np.ceil(np.linalg.norm(mesh.vertices[b] - mesh.vertices[a]) / max_length))
                for path in wakes.values() for a, b in zip(path, path[1:])}
    long = {edge: count for edge, count in segments.items() if count > 1}
    if not long:
        return mesh, wakes
    mesh, subdivisions = split_surface_edges(mesh, long)
    return mesh, {name: [path[0], *(node for edge in zip(path, path[1:])
                                   for node in (*subdivisions.get(edge, ()), edge[1]))]
                  for name, path in wakes.items()}


def split_surface_edges(mesh, divisions):
    vertices = mesh.vertices.tolist()
    faces = mesh.faces.copy()
    subdivisions = {}
    for (start, end), count in divisions.items():
        touching = np.flatnonzero(np.any(faces == start, axis=1) & np.any(faces == end, axis=1))
        if len(touching) != 2:
            raise ValueError("A wake edge does not have two incident surface faces")
        nodes = list(range(len(vertices), len(vertices) + count - 1))
        vertices.extend(np.linspace(mesh.vertices[start], mesh.vertices[end], count + 1)[1:-1].tolist())
        subdivisions[start, end] = nodes
        new_faces = []
        for index in touching:
            a, b, c = faces[index]
            while c in (start, end):
                a, b, c = b, c, a
            chain = [a, *(nodes if a == start else nodes[::-1]), b]
            faces[index] = (chain[0], chain[1], c)
            new_faces.extend((i, j, c) for i, j in zip(chain[1:], chain[2:]))
        faces = np.vstack((faces, new_faces))
    separated = trimesh.Trimesh(vertices, faces, process=False)
    if not separated.is_volume:
        raise ValueError("The wake edge subdivision did not preserve the watertight exterior")
    return separated, subdivisions


def polygon_panels(mesh, wakes):
    """Pair locally flat triangles into convex panels and preserve wake edges."""
    trailing = {tuple(sorted((a, b))) for path in wakes.values() for a, b in zip(path, path[1:])}
    paired = np.zeros(len(mesh.faces), dtype=bool)
    panels = []
    triangles = []
    angles = mesh.face_adjacency_angles
    for index in np.argsort(angles):
        if angles[index] > np.radians(12):
            break
        f, g = mesh.face_adjacency[index]
        shared = tuple(mesh.face_adjacency_edges[index])
        if paired[f] or paired[g] or shared in trailing:
            continue
        a, b, c = mesh.faces[f]
        while a in shared:
            a, b, c = b, c, a
        d = next(node for node in mesh.faces[g] if node not in shared)
        panel = np.array([a, b, d, c])
        points = mesh.vertices[panel]
        sides = np.roll(points, -1, axis=0) - points
        turns = np.cross(sides, np.roll(sides, -1, axis=0)) @ mesh.face_normals[f]
        if np.any(turns <= 1e-12):
            continue
        paired[[f, g]] = True
        panels.append(panel)
        triangles.append(mesh.faces[[f, g]])
    for face in mesh.faces[~paired]:
        panels.append(face)
        triangles.append(face[None, :])
    return panels, triangles


def write_vspgeom(path, mesh, wakes):
    """Write VSPGEOM v3 with thick panels, their triangulation, and attached wakes."""
    panels, triangles = polygon_panels(mesh, wakes)
    face_count = len(panels)
    face_ids = np.arange(1, face_count + 1)
    # The external CAD has no OpenVSP U/V patch coordinates. Supply projected
    # span and chord coordinates for the solver's auxiliary strip bookkeeping.
    uv = (mesh.vertices[:, [1, 0]] - mesh.bounds[0, [1, 0]]) / mesh.extents[[1, 0]]
    uv_text = [f"{u:.11g} {v:.11g}" for u, v in uv]
    with path.open("w", encoding="ascii") as file:
        file.write(f"# vspgeom v3\n1\n{len(mesh.vertices)} {face_count} {len(wakes)}\n")
        np.savetxt(file, mesh.vertices, fmt="%.13g")
        file.write(f"{face_count}\n")
        file.writelines(f"{len(face)} " + " ".join(str(node + 1) for node in face) + "\n" for face in panels)
        file.writelines("1 1 " + " ".join(uv_text[node] for node in face) + "\n" for face in panels)
        np.savetxt(file, np.column_stack((face_ids, face_ids)), fmt="%d")
        file.write(f"{len(wakes)}\n")
        for nodes in wakes.values():
            file.write(f"{len(nodes)} 1 " + " ".join(str(node + 1) for node in nodes) + "\n")
        file.writelines(f"{index} {len(group)} " + " ".join(str(node + 1) for node in group.ravel()) + "\n"
                        for index, group in zip(face_ids, triangles))
        file.writelines(f"{index} 1 1 " + " ".join(uv_text[node] for node in face) + "\n"
                        for index, face in enumerate((face for group in triangles for face in group), 1))
    path.with_suffix(".vkey").write_text(
        f"# VSPGEOM v3 Tag Key File\n{path.name}\n1\n\n"
        "# part#,geom#,surf#,gname,gid,thick,plate,copy#,geomcopy#\n"
        "1,0,0,CAD exterior,CADMESH,1,0,0,1\n\n1\n\n"
        "# tag#,part#,ssname1,ssname2,...,ssid1,ssid2,...\n1,1\n", encoding="ascii")
    path.with_suffix(".csf").write_text("0 Control Surfaces\n", encoding="ascii")
    return face_count
