"""Join mismatched tessellations of the same circular CAD seam."""

import numpy as np
from scipy.spatial import cKDTree
import trimesh


def stitch_circular_seams(mesh, circles):
    mesh.update_faces(mesh.unique_faces() & mesh.nondegenerate_faces(height=1e-10))
    mesh.remove_unreferenced_vertices()
    vertices = mesh.vertices.copy()
    tube_width = 0.00012
    plane_width = 0.00002
    weld = 0.0000015
    descriptions = []
    flange = np.zeros(len(mesh.faces), dtype=bool)
    for center, normal, radius in circles:
        basis = np.eye(3)[np.argmin(np.abs(normal))]
        first = np.cross(normal, basis)
        first /= np.linalg.norm(first)
        second = np.cross(normal, first)
        offset = vertices - center
        xy = np.column_stack((offset @ first, offset @ second))
        plane_distance = offset @ normal
        on_ring = (np.abs(plane_distance) < plane_width) & (np.abs(np.linalg.norm(xy, axis=1) - radius) < tube_width)
        flange |= on_ring[mesh.faces].all(axis=1)
        descriptions.append((center, radius, first, second, xy, on_ring))

    mesh.update_faces(~flange)
    counts = np.bincount(mesh.edges_unique_inverse)
    if np.any(counts > 2) or not mesh.is_winding_consistent:
        raise ValueError("The tessellation has defects beyond the configured circular seams")
    edges = mesh.edges_unique[counts == 1]
    mapped = np.arange(len(vertices))
    cuts = {}
    handled = set()
    for center, radius, first, second, xy, on_ring in descriptions:
        boundary = edges[on_ring[edges].all(axis=1)]
        ids = np.unique(boundary)
        if not len(ids):
            continue
        angles = np.arctan2(xy[ids, 1], xy[ids, 0])
        order = angles.argsort()
        ids, angles = ids[order], angles[order]
        groups = np.split(np.arange(len(ids)), np.flatnonzero(np.diff(angles) * radius > weld) + 1)
        if len(groups) > 1 and (angles[0] + 2 * np.pi - angles[-1]) * radius <= weld:
            groups[0] = np.r_[groups.pop(), groups[0]]
        keep = np.array([ids[group[0]] for group in groups])
        phases = np.array([np.angle(np.exp(1j * angles[group]).sum()) for group in groups])
        for group, k, angle in zip(groups, keep, phases):
            mapped[ids[group]] = k
            vertices[k] = center + radius * (np.cos(angle) * first + np.sin(angle) * second)
        extra = np.setdiff1d(np.flatnonzero(on_ring), ids)
        distance, nearest = cKDTree(vertices[keep]).query(vertices[extra])
        close = distance < weld
        mapped[extra[close]] = keep[nearest[close]]
        phase = dict(zip(keep, phases))

        for i, j in boundary:
            handled.add((i, j))
            a, b = mapped[[i, j]]
            if a == b:
                continue
            arc = (phase[b] - phase[a] + np.pi) % (2 * np.pi) - np.pi
            distance = ((phases - phase[a] + np.pi) % (2 * np.pi) - np.pi) * np.sign(arc)
            middle = (distance > 1e-9) & (distance < abs(arc) - 1e-9)
            cuts[i, j] = keep[middle][distance[middle].argsort()].tolist()
            cuts[j, i] = cuts[i, j][::-1]
    if len(handled) != len(edges):
        raise ValueError("Unmatched mesh openings remain outside the circular seams")

    output_vertices = vertices.tolist()
    faces = []
    for tri in mesh.faces:
        ring = list(dict.fromkeys(node for i, j in zip(tri, np.roll(tri, -1))
                                  for node in (mapped[i], *cuts.get((i, j), ()))))
        if len(ring) == 3:
            faces.append(ring)
        elif len(ring) > 3:
            hub = len(output_vertices)
            output_vertices.append(vertices[mapped[tri]].mean(axis=0).tolist())
            faces.extend((a, b, hub) for a, b in zip(ring, ring[1:] + ring[:1]))
    result = trimesh.Trimesh(output_vertices, faces, process=False)
    result.update_faces(result.unique_faces() & result.nondegenerate_faces(height=1e-10))
    result.remove_unreferenced_vertices()
    if not result.is_volume:
        raise ValueError("The circular seams did not close into an oriented shell")
    displacement = np.linalg.norm(vertices[mapped] - mesh.vertices, axis=1).max()
    return result, float(displacement)
