"""Generate and qualify STEP tessellations before aerodynamic analysis."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from .geometry import load_mesh, outline
from .screening import model_tag, write_csv


MESH_LEVELS = {"coarse": 10.0, "medium": 5.0, "fine": 1.0}
REFERENCE_LIMIT_PCT = MESH_LEVELS["fine"] / 10
INITIAL_LINEAR_FRACTION = 1 / 16
INITIAL_ANGULAR_DEFLECTION_RAD = 0.45
MAX_PROBES = 12


@dataclass(frozen=True)
class MeshProbe:
    path: Path
    deflection_mm: float
    angular_deflection_rad: float
    triangles: int
    outlines: dict


def tessellate_probes(model, requests, freecad, metadata):
    worker = Path(__file__).with_name("step_worker.py")
    command = [str(freecad), str(worker), "--mesh-levels", str(model)]
    job = dict(meshes=requests, metadata=str(metadata))
    try:
        result = subprocess.run(command, input=json.dumps(job), capture_output=True, text=True, timeout=240)
    except subprocess.TimeoutExpired as error:
        raise ValueError("STEP mesh level generation timed out") from error
    if result.returncode:
        raise ValueError(result.stderr.strip() or result.stdout.strip() or f"FreeCAD exited with code {result.returncode}")
    return json.loads(metadata.read_text(encoding="utf-8"))["scale_mm"]


def projections(mesh, origin, scale_m):
    x, y, z = np.eye(3)
    triangles = (mesh.triangles - origin) / scale_m
    return {"top": outline(triangles, x, y), "side": outline(triangles, x, z)}


def compare_projections(reference, candidate, limit_pct):
    for view, expected in reference.items():
        actual = candidate[view]
        if not all(math.isfinite(area) and area > 0 for area in (expected.area, actual.area)):
            raise ValueError(f"Empty or nonfinite {view}-view projection")
        difference_pct = 100 * expected.symmetric_difference(actual).area / expected.area
        yield dict(view=view, difference_pct=difference_pct, limit_pct=limit_pct,
                   passed=math.isfinite(difference_pct) and difference_pct < limit_pct)


def reference_changes(probes):
    """Measure the last two valid refinement steps against their respective finer meshes."""
    changes = []
    for coarse, fine in zip(probes[-3:-1], probes[-2:]):
        changes.extend(compare_projections(fine.outlines, coarse.outlines, REFERENCE_LIMIT_PCT))
    return changes


def select_levels(probes):
    """Select the first passing probe for each tier in increasing refinement order."""
    reference = probes[-1]
    candidates = iter(probes[:-1])
    selected = {}
    for level, limit_pct in MESH_LEVELS.items():
        for probe in candidates:
            rows = list(compare_projections(reference.outlines, probe.outlines, limit_pct))
            if all(row["passed"] for row in rows):
                selected[level] = (probe, rows)
                break
        else:
            return {}
    return selected


def measure_model(model, name, folder, config):
    folder.mkdir()
    mesh_settings = dict(config, stl_units="mm")
    probes, origin = [], None
    with TemporaryDirectory(prefix="probes-", dir=folder) as scratch:
        scratch = Path(scratch)
        # Start with enough probes for the three tiers and one independent reference.
        count = len(MESH_LEVELS) + 1
        index = 0
        while index < MAX_PROBES:
            requests = [
                dict(path=str(scratch / f"{i}.stl"),
                     linear_fraction=INITIAL_LINEAR_FRACTION / 2**i,
                     angular_deflection_rad=INITIAL_ANGULAR_DEFLECTION_RAD / math.sqrt(2**i))
                for i in range(index, index + count)
            ]
            scale_mm = tessellate_probes(model, requests, config["freecad_python"], scratch / "scale.json")
            for request in requests:
                path = Path(request["path"])
                if not path.is_file():
                    continue
                mesh = load_mesh(path, mesh_settings)
                if not (mesh.is_watertight and mesh.is_winding_consistent):
                    continue
                if origin is None:
                    origin = mesh.bounds.mean(axis=0)
                probes.append(MeshProbe(
                    path, scale_mm * request["linear_fraction"], request["angular_deflection_rad"],
                    len(mesh.faces), projections(mesh, origin, scale_mm / 1000),
                ))
            index += count
            count = 1
            if len(probes) < len(MESH_LEVELS) + 1:
                continue
            changes = reference_changes(probes)
            if not changes or not all(row["passed"] for row in changes):
                continue
            if selected := select_levels(probes):
                return save_levels(name, folder, selected, probes[-1], changes)
    raise ValueError(f"No converged reference and three ordered, passing meshes after {MAX_PROBES} trials")


def save_levels(name, folder, selected, reference, changes):
    paths = {level: folder / f"{level}.stl" for level in (*selected, "reference")}
    by_view = {view: max(row["difference_pct"] for row in changes if row["view"] == view)
               for view in reference.outlines}
    reference.path.replace(paths["reference"])
    rows = []
    for level, (probe, measured) in selected.items():
        probe.path.replace(paths[level])
        rows.extend(dict(
            model=name, tier=level, triangles=probe.triangles, deflection_mm=probe.deflection_mm,
            angular_deflection_rad=probe.angular_deflection_rad, reference_triangles=reference.triangles,
            reference_deflection_mm=reference.deflection_mm,
            reference_angular_deflection_rad=reference.angular_deflection_rad,
            reference_max_change_pct=by_view[row["view"]], **row,
        ) for row in measured)
    return paths, rows


def run_mesh_quality(models, config, out, selected):
    out.mkdir()
    rows, meshes, errors = [], {}, []
    for index, (model, name) in enumerate(models.items(), 1):
        print(f"Checking the three STEP mesh levels for {name}", file=sys.stderr, flush=True)
        try:
            paths, measured = measure_model(model, name, out / model_tag(index, model), config)
        except (OSError, ValueError) as error:
            errors.append(f"{name} — {error}")
            continue
        rows.extend(measured)
        meshes[str(model)] = str(paths[selected])
    write_csv(out / "mesh_acceptance.csv", rows)
    lines = [
        "# STEP mesh acceptance", "",
        "Top and side differences use the area of the symmetric difference divided by the reference area. "
        f"The search starts from the STEP bounding dimensions. The reference requires two successive valid refinements "
        f"with less than {REFERENCE_LIMIT_PCT:g}% change in both views.", "",
        f"Selected level for analysis is **{selected}**. Every level must meet its strict limit in both views.", "",
    ]
    if rows:
        lines += [
            "| Model | Level | Deflection (mm) | Reference (mm) | View | Difference | Limit |",
            "| --- | --- | ---: | ---: | --- | ---: | ---: |",
            *(f"| {row['model']} | {row['tier']} | {row['deflection_mm']:.6g} | "
              f"{row['reference_deflection_mm']:.6g} | {row['view']} | {row['difference_pct']:.6g}% | "
              f"< {row['limit_pct']:g}% |" for row in rows),
            "", "[Mesh acceptance data](mesh_acceptance.csv)", "",
        ]
    if errors:
        lines += ["The mesh checks failed. Aerodynamic analysis did not start.", "",
                  *(f"- {error}" for error in errors), ""]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    return meshes, len(errors)
