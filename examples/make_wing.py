"""Write a symmetric rectangular NACA 0012 wing as a metre-based STL."""

import argparse
from pathlib import Path

import numpy as np
import trimesh


def write_wing(path: Path) -> None:
    chord, span = 0.30, 1.50
    theta = np.linspace(0, np.pi, 65)
    x = (1 - np.cos(theta)) / 2
    z = 5 * 0.12 * (
        0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2
        + 0.2843 * x**3 - 0.1036 * x**4
    )
    profile = chord * np.column_stack((np.r_[x, x[-2:0:-1]], np.r_[z, -z[-2:0:-1]]))
    count = len(profile)
    vertices = np.vstack([
        np.column_stack((profile[:, 0], np.full(count, y), profile[:, 1]))
        for y in (-span / 2, span / 2)
    ])
    faces = []
    for left in range(count):
        right = (left + 1) % count
        faces.extend(((left, right, count + right), (left, count + right, count + left)))
    for index in range(1, count - 1):
        faces.extend(((0, index + 1, index), (count, count + index, count + index + 1)))
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
    mesh.fix_normals()
    path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Output .stl path")
    args = parser.parse_args()
    write_wing(args.output)
