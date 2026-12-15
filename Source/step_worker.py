"""Tessellate CAD with the Open CASCADE kernel bundled with FreeCAD."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(sys.executable).resolve().parent))
import FreeCAD
import Mesh
import MeshPart
import Part

source, output, deflection, angular = sys.argv[1:]
shape = Part.read(source)
if shape.isNull():
    raise ValueError(f"No shape read from {source}")
surface = MeshPart.meshFromShape(Shape=shape, LinearDeflection=float(deflection),
                                 AngularDeflection=float(angular), Relative=False)
if not surface.CountFacets:
    raise ValueError(f"No triangles generated from {source}")
surface.write(output)
