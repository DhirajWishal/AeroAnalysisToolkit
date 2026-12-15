"""Vortex-ring lattice with a prescribed wake and Trefftz-plane induced drag."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve


def filament_normal(points, normals, start, end, core):
    """Normal velocity from a unit finite vortex on each collocation point."""
    r1 = points[:, None, :] - start
    r2 = points[:, None, :] - end
    cross = np.cross(r1, r2)
    segment = end - start
    norm1 = np.sqrt(np.sum(r1**2, axis=2) + core**2)
    norm2 = np.sqrt(np.sum(r2**2, axis=2) + core**2)
    numerator = np.sum((r1 / norm1[:, :, None] - r2 / norm2[:, :, None]) * segment, axis=2)
    denominator = 4 * np.pi * (np.sum(cross**2, axis=2) + core**2 * np.sum(segment**2, axis=1))
    return np.sum(cross * normals[:, None, :], axis=2) * numerator / denominator


def camber_incidence(wing):
    """Thin-airfoil incidence correction from a smooth fit of each CAD camber line."""
    x = np.linspace(0.02, 0.98, 49)
    u = 1 - 2 * x
    basis = x[:, None] * (1 - x[:, None]) * np.column_stack((np.ones_like(u), u, u**2))
    cambers = np.column_stack([section.airfoil.local_camber(x) for section in wing.xsecs])
    a, b, c = np.linalg.lstsq(basis, cambers, rcond=None)[0]
    # Minus the thin-airfoil zero-lift angle, from the first two Fourier terms of dz/dx.
    correction = a / 2 - b / 4 + c / 4
    strips = (correction[:-1] + correction[1:]) / 2
    return np.tile(strips, 2) if wing.symmetric else strips


@dataclass
class RingLattice:
    panels: np.ndarray
    circulation: np.ndarray
    bound_centers: np.ndarray
    bound_legs: np.ndarray
    trailing_edges: np.ndarray
    chordwise_count: int

    @classmethod
    def build(cls, surfaces, spanwise_count, chordwise_count, span, *, strip_theory=False):
        if strip_theory and chordwise_count != 1:
            raise ValueError("The thin-airfoil strip model uses one vortex ring per spanwise strip")
        meshes = []
        corrections = []
        for wing in surfaces:
            if spanwise_count > 1:
                wing = wing.subdivide_sections(ratio=spanwise_count)
            points, faces = wing.mesh_thin_surface(
                method="quad", chordwise_resolution=chordwise_count, add_camber=not strip_theory,
            )
            meshes.append(points[faces])
            if strip_theory:
                corrections.append(camber_incidence(wing))
        panels = np.concatenate(meshes)
        fl, bl, br, fr = panels.transpose(1, 0, 2)
        left = 0.75 * fl + 0.25 * bl
        right = 0.75 * fr + 0.25 * br
        normals = np.cross(br - fl, fr - bl)
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        points = (fl + fr) / 8 + (bl + br) * 3 / 8

        trailing = np.arange(chordwise_count - 1, len(panels), chordwise_count)
        aft_left = np.roll(left, -1, axis=0)
        aft_right = np.roll(right, -1, axis=0)
        aft_left[trailing] = bl[trailing] + [50 * span, 0, 0]
        aft_right[trailing] = br[trailing] + [50 * span, 0, 0]
        wake_right = right.copy()
        wake_left = left.copy()
        wake_right[trailing] = br[trailing]
        wake_left[trailing] = bl[trailing]

        # Use a small finite core to regularize collocation close to a filament.
        core = 0.001 * span
        matrix = np.empty((len(points), len(panels)))
        for start in range(0, len(points), 128):
            rows = slice(start, start + 128)
            p, n = points[rows], normals[rows]
            matrix[rows] = filament_normal(p, n, left, right, core)
            matrix[rows] += filament_normal(p, n, wake_right, aft_right, core)
            matrix[rows] += filament_normal(p, n, aft_right, aft_left, core)
            matrix[rows] += filament_normal(p, n, aft_left, wake_left, core)
            matrix[rows, trailing] += filament_normal(p, n, right[trailing], br[trailing], core)
            matrix[rows, trailing] += filament_normal(p, n, bl[trailing], left[trailing], core)
        # The fixed wake lets the same matrix give independent responses to the x and z freestream.
        freestream_normal = normals[:, [0, 2]].copy()
        if strip_theory:
            chord = (bl + br - fl - fr) / 2
            chord_x = chord[:, 0] / np.linalg.norm(chord, axis=1)
            freestream_normal[:, 0] += np.concatenate(corrections) * chord_x
        response = solve(matrix, -freestream_normal)
        return cls(panels, response, (left + right) / 2, right - left,
                   np.stack((bl[trailing], br[trailing]), axis=1), chordwise_count)

    def forces(self, speed, alpha, density):
        direction = np.array([np.cos(alpha), 0, np.sin(alpha)])
        velocity = speed * direction
        gamma = (self.circulation @ velocity[[0, 2]]).reshape(-1, self.chordwise_count)
        # Adjacent rings share a spanwise filament with opposing orientation.
        bound_gamma = np.diff(gamma, axis=1, prepend=0).ravel()
        force = density * bound_gamma[:, None] * np.cross(velocity, self.bound_legs)
        return force, self.induced_drag(gamma[:, -1], density)

    def induced_drag(self, trailing_gamma, density):
        start, end = self.trailing_edges[:, :, 1:].transpose(1, 0, 2)
        mid = (start + end) / 2
        delta_end = mid[:, None, :] - end
        delta_start = mid[:, None, :] - start
        dy, dz = (end - start).T
        # A pair of opposite streamwise vortices induces velocity in the far wake.
        radius = 0.05 * np.min(np.hypot(dy, dz))
        radial = (delta_end / (np.sum(delta_end**2, axis=2) + radius**2)[:, :, None]
                  - delta_start / (np.sum(delta_start**2, axis=2) + radius**2)[:, :, None])
        induced = np.einsum("ijk,j->ik", radial, trailing_gamma) / (2 * np.pi)
        # The velocity at the lifting surface is half the Trefftz-plane value.
        return float(-0.5 * density * np.sum(trailing_gamma * (induced[:, 0] * dy + induced[:, 1] * dz)))
