"""Tessellate CAD with the Open CASCADE kernel bundled with FreeCAD."""

import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(sys.executable).resolve().parent))
import FreeCAD
import Mesh
import MeshPart
import Part


def decimate_grids(surface, grids):
    for grid in grids:
        simplified = surface.copy()
        simplified.decimate(grid["tolerance_mm"], grid["reduction"])
        simplified.write(grid["path"])


if sys.argv[1] == "--mesh-levels":
    shape = Part.read(sys.argv[2])
    solids = shape.Solids
    if not solids or any(not solid.isValid() or not solid.isClosed() for solid in solids):
        raise ValueError("Expected valid, closed STEP solids")
    exterior = solids[0].fuse(solids[1:]).removeSplitter() if len(solids) > 1 else solids[0]
    if not exterior.isValid() or not exterior.isClosed():
        raise ValueError("Could not form a closed STEP exterior")
    bounds = exterior.BoundBox
    scale_mm = min(bounds.XLength, bounds.YLength, bounds.ZLength)
    if not math.isfinite(scale_mm) or scale_mm <= 0:
        raise ValueError("STEP exterior must have positive dimensions in three axes")
    job = json.load(sys.stdin)
    for entry in job["meshes"]:
        surface = MeshPart.meshFromShape(
            Shape=exterior, LinearDeflection=scale_mm * entry["linear_fraction"],
            AngularDeflection=entry["angular_deflection_rad"], Relative=False,
        )
        if surface.CountFacets and surface.isSolid():
            surface.write(entry["path"])
    Path(job["metadata"]).write_text(json.dumps({"scale_mm": scale_mm}), encoding="utf-8")
    raise SystemExit(0)


if sys.argv[1] == "--decimate":
    source, job_file = sys.argv[2:]
    job = json.loads(Path(job_file).read_text(encoding="utf-8"))
    decimate_grids(Mesh.Mesh(source), job["decimations"])
    raise SystemExit(0)

source, output, deflection, angular, *options = sys.argv[1:]
shape = Part.read(source)
if shape.isNull():
    raise ValueError(f"No shape read from {source}")
if options:
    job = json.loads(Path(options[0]).read_text(encoding="utf-8"))
    initial_area, initial_volume = shape.Area, shape.Volume
    faces = job.get("trim_faces", [])
    for index in faces:
        if not 1 <= index <= len(shape.Faces):
            raise ValueError(f"CAD face {index} is outside the STEP face inventory")
        original = shape.Faces[index - 1]
        fixed = Part.Face(original.Surface, original.OuterWire)
        fixed.fix(0.001, 0.00001, 0.05)
        shape = shape.replaceShape([(original, fixed)])
    if len(shape.Solids) != 1 or not shape.isClosed() or not shape.isValid():
        raise ValueError("Expected one valid, closed STEP solid")
    curves = {}
    for index in job["edge_ids"]:
        if not 1 <= index <= len(shape.Edges):
            raise ValueError(f"CAD edge {index} is outside the STEP edge inventory")
        edge = shape.Edges[index - 1]
        count = max(2, math.ceil(edge.Length / 0.25) + 1)
        curves[index] = [tuple(point) for point in edge.discretize(Number=count)]
    circles = []
    for index in job.get("seam_edges", []):
        if not 1 <= index <= len(shape.Edges):
            raise ValueError(f"CAD seam edge {index} is outside the STEP edge inventory")
        circle = shape.Edges[index - 1].Curve
        if not isinstance(circle, Part.Circle):
            raise ValueError(f"STEP seam edge {index} must be a circle")
        circles.append(dict(center_mm=tuple(circle.Center), normal=tuple(circle.Axis), radius_mm=circle.Radius))
    metadata = dict(curves_mm=curves, area_m2=shape.Area * 1e-6, volume_m3=shape.Volume * 1e-9,
                    trim_faces=faces, circular_seams=circles, source_area_m2=initial_area * 1e-6,
                    source_volume_m3=initial_volume * 1e-9)
    Path(job["metadata"]).write_text(json.dumps(metadata), encoding="utf-8")
    if circles:
        surface = MeshPart.meshFromShape(Shape=shape, LinearDeflection=float(deflection),
                                         AngularDeflection=float(angular), Relative=False)
    else:
        surface = MeshPart.meshFromShape(Shape=shape, MaxLength=job["target_mm"])
        decimate_grids(surface, job["decimations"])
else:
    surface = MeshPart.meshFromShape(Shape=shape, LinearDeflection=float(deflection),
                                     AngularDeflection=float(angular), Relative=False)
if not surface.CountFacets:
    raise ValueError(f"No triangles generated from {source}")
surface.write(output)
