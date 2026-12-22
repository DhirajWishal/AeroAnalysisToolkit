"""Run analyses from Python and locate the generated data."""

from collections import Counter
from dataclasses import dataclass, field, fields, replace
from datetime import UTC, datetime
import json
import math
import os
from pathlib import Path
from typing import Iterable, Mapping, Sequence


def available_cpu_count() -> int:
    """Prefer CPUs available to the current process."""
    process_count = getattr(os, "process_cpu_count", None)
    if process_count is not None and (count := process_count()):
        return count
    try:
        return len(os.sched_getaffinity(0)) or 1
    except (AttributeError, OSError):
        return os.cpu_count() or 1


@dataclass(frozen=True)
class AnalysisOptions:
    """Overrides for the flight conditions, geometry fit, and solver."""

    config: str | Path | Mapping[str, object] | None = None
    forward: str | None = None
    up: str | None = None
    stl_units: str | None = None
    speed: float | None = None
    altitude: float | None = None
    mass: float | None = None
    alpha: Sequence[float] | None = None
    tip_twist_delta: Sequence[float] | None = None
    tail: str | None = None
    geometry_fit: str | None = None
    wing_aft_limit: float | None = None
    minimum_chord: float | None = None
    span_elements: int | None = None
    lattice_span: int | None = None
    lattice_chord: int | None = None
    jobs: int = field(default_factory=available_cpu_count)
    analysis_scope: str = "full-airframe"
    airframe_solver: str | None = None
    cg: Sequence[float] | None = None
    elevator_hinge: float | None = None
    vspaero: bool = False
    wing_baseline: bool = False
    geometry_only: bool = False
    skip_spanwise: bool = False
    skip_refinement: bool = False
    skip_xfoil: bool = False
    skip_vsp: bool = False
    no_library: bool = False
    vsp_project: str | Path | None = None
    vsp_thick_set: int = 0
    vsp_thin_set: int = -1
    mesh_level: str | None = None
    check_meshes_only: bool = False


@dataclass(frozen=True)
class AnalysisResult:
    """Paths and stage outcomes from a run, including runs with solver failures."""

    output_dir: Path
    markdown_report: Path
    pdf_report: Path
    models: dict[Path, str]
    stage_failures: dict[str, int]
    tables: tuple[Path, ...]

    @property
    def manifest(self) -> Path:
        return self.output_dir / "run.json"

    @property
    def html_report(self) -> Path:
        return self.output_dir / "index.html"

    @property
    def archive(self) -> Path:
        return self.output_dir / "results.zip"

    @property
    def failure_count(self) -> int:
        return sum(self.stage_failures.values())

    def to_dict(self) -> dict:
        """Return the JSON representation written to run.json."""
        return {
            "schema_version": 1,
            "status": "completed_with_errors" if self.failure_count else "completed",
            "failure_count": self.failure_count,
            "output_dir": str(self.output_dir),
            "manifest": str(self.manifest),
            "reports": {"markdown": str(self.markdown_report), "pdf": str(self.pdf_report),
                        "html": str(self.html_report)},
            "archive": str(self.archive),
            "settings": str(self.output_dir / "settings_used.json"),
            "models": [{"path": str(path), "name": name} for path, name in self.models.items()],
            "stages": {name: {"failure_count": count} for name, count in self.stage_failures.items()},
            "tables": [path.relative_to(self.output_dir).as_posix() for path in self.tables],
        }


def analyze(
    models: str | Path | Iterable[str | Path],
    output: str | Path,
    *,
    options: AnalysisOptions | None = None,
    base_dir: str | Path | None = None,
) -> AnalysisResult:
    """Analyze STEP/STL files and write reports, an offline explorer, and a ZIP.

    The output must be a new or empty directory or a new .pdf or .md path.
    Relative paths resolve from base_dir, which defaults to the working directory.
    Invalid inputs raise an exception. Solver stage failures are reported in the result.
    """
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from source.config import load_config
    from source.html_report import write_html_report
    from source.pdf_report import render_pdf
    from source.run_report import output_paths, write_report
    from source.screening import choose_models

    base = Path(base_dir).resolve() if base_dir is not None else Path.cwd()
    args = options if options is not None else AnalysisOptions()
    project = (base / args.vsp_project).resolve() if args.vsp_project else None
    if project is not None:
        args = replace(args, vsp_project=project)
    candidates = [models] if isinstance(models, (str, os.PathLike)) else models
    paths = choose_models(base / model for model in candidates)
    config = load_config(args, paths, base=base)
    config.pop("_verified_step_meshes", None)
    mesh_level = "fine" if args.check_meshes_only and args.mesh_level is None else args.mesh_level
    if mesh_level is not None:
        from source.step_mesh_quality import MESH_LEVELS

        if not isinstance(mesh_level, str) or mesh_level not in MESH_LEVELS:
            raise ValueError("mesh_level must be coarse, medium, or fine")
        if any(path.suffix.lower() not in (".step", ".stp") for path in paths):
            raise ValueError("STEP mesh tolerance checks require STEP models")
        if not config["freecad_python"]:
            raise ValueError("Configure freecad_python or AERO_FREECAD_PYTHON to check STEP mesh tolerances")
        if (args.vspaero or project) and not args.check_meshes_only:
            raise ValueError("The selected STEP mesh applies to CAD-based analysis without a native VSPAERO mesh")
    if project and args.analysis_scope == "full-airframe" and len(paths) != 1:
        raise ValueError("Use one CAD reference model per native full-airframe --vsp-project")
    if args.vspaero:
        validate_wake_edges(paths, config)

    copies = Counter(path.name for path in paths)
    named = {path: path.name if copies[path.name] == 1 else f"{i}: {path.name}" for i, path in enumerate(paths, 1)}
    resolved = dict(
        config, models=[str(path) for path in named], analysis_scope=args.analysis_scope,
        analysis_started_at=datetime.now(UTC).isoformat(timespec="seconds"),
        vspaero=args.vspaero, wing_baseline=args.wing_baseline, vsp_project=str(project) if project else None,
        vsp_thick_set=args.vsp_thick_set, vsp_thin_set=args.vsp_thin_set, geometry_only=args.geometry_only,
        skip_xfoil=args.skip_xfoil, skip_vsp=args.skip_vsp, skip_spanwise=args.skip_spanwise,
        skip_refinement=args.skip_refinement, no_library=args.no_library, jobs=args.jobs,
    )
    if mesh_level is not None:
        resolved.update(mesh_level=mesh_level, check_meshes_only=args.check_meshes_only)
    settings = json.dumps(resolved, indent=2, allow_nan=False) + "\n"
    out, report, pdf = output_paths(base / output)
    # Claim the output directory even when two callers choose the same empty path.
    with (out / "settings_used.json").open("x", encoding="utf-8") as file:
        file.write(settings)

    sections, refinement, stage_failures = [], [], {}
    if mesh_level is not None:
        from source.step_mesh_quality import run_mesh_quality

        folder = out / "step-mesh"
        verified, failures = run_mesh_quality(named, config, folder, mesh_level)
        sections.append(folder / "REPORT.md")
        stage_failures["step-mesh"] = failures
        config["_verified_step_meshes"] = verified
    if not args.check_meshes_only and not any(stage_failures.values()):
        reports, refinement, failures = run_stages(named, config, out, args, project)
        sections.extend(reports)
        stage_failures.update(failures)
    write_report(report, out, resolved, named, refinement, sections, sum(stage_failures.values()))
    attachments = None
    if (out / "avl").is_dir():
        from source.avl_report import avl_data_files

        attachments = avl_data_files(sorted(path for path in (out / "avl").iterdir() if path.is_dir()))
    render_pdf(report, pdf, attachments=attachments)
    result = AnalysisResult(out, report, pdf, named, stage_failures, tuple(sorted(out.rglob("*.csv"))))
    result.manifest.write_text(json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8")
    write_html_report(out, report, pdf, resolved, named, stage_failures, attachments=attachments)
    return result


def analyze_request(request: Mapping[str, object], *, base_dir: str | Path | None = None) -> AnalysisResult:
    """Run a JSON-compatible object with models, output, and optional AnalysisOptions fields."""
    if not isinstance(request, Mapping):
        raise ValueError("The analysis request must be a JSON object")
    unknown = request.keys() - {"models", "output", "options"}
    if unknown:
        names = ", ".join(sorted(map(str, unknown)))
        raise ValueError(f"Unknown analysis request fields ({names})")
    models, output = request.get("models"), request.get("output")
    candidates = [models] if isinstance(models, str) else models
    if not isinstance(candidates, list) or not candidates or not all(
        isinstance(path, str) and path.strip() for path in candidates
    ):
        raise ValueError("models must be a path or a nonempty array of paths")
    if not isinstance(output, str) or not output.strip():
        raise ValueError("output must be a nonempty path")
    options = request.get("options", {})
    if not isinstance(options, Mapping):
        raise ValueError("options must be a JSON object")
    for option in fields(AnalysisOptions):
        if type(option.default) is bool and option.name in options and type(options[option.name]) is not bool:
            raise ValueError(f"options.{option.name} must be a JSON boolean")
    return analyze(candidates, output, options=AnalysisOptions(**options), base_dir=base_dir)


def validate_wake_edges(paths, config):
    mapping = config.get("vspaero_cad_wakes", {})
    size = config.get("vspaero_seed_length_mm", 16)
    if type(size) not in (float, int) or not math.isfinite(size) or size <= 0:
        raise ValueError("vspaero_seed_length_mm must be positive and finite")
    for path in paths:
        groups = mapping.get(path.stem)
        if path.suffix.lower() not in {".step", ".stp"} or not isinstance(groups, dict) or not groups or any(
            not isinstance(edges, list) or not edges or any(type(edge) is not int or edge == 0 for edge in edges)
            for edges in groups.values()
        ):
            raise ValueError(f"{path.name} needs a STEP solid and signed CAD wake-edge lists in vspaero_cad_wakes")


def run_stages(models, config, out, args, project):
    if args.vspaero:
        from source.cad_vspaero import run_cad_vspaero

        folder = out / "vspaero"
        failures = run_cad_vspaero(models, config, folder, args)
        return [folder / "REPORT.md"], [], {"vspaero": failures}

    if config["airframe_solver"] == "avl":
        from source.avl_airframe import run_avl_airframe
        from source.avl_report import avl_details
        from source.screening import model_tag

        folder = out / "avl"
        failures = run_avl_airframe(models, config, folder, args)
        report = folder / "REPORT.md"
        cases = {name: folder / model_tag(i, model) for i, (model, name) in enumerate(models.items(), 1)}
        details = avl_details(cases, report, config, failures, level=1)
        report.write_text(details, encoding="utf-8")
        return [report], [], {"avl": len(failures)}

    from source.run_report import refinement_summary
    from source.screening import run_screening

    full_airframe = args.analysis_scope == "full-airframe"
    baseline = not full_airframe or args.wing_baseline
    vsp_sets = (args.vsp_thick_set, args.vsp_thin_set)
    screening = run_screening(
        models, config, out / "screening", geometry_only=args.geometry_only or not baseline,
        tip_twist_delta=config["tip_twist_delta_deg"], skip_xfoil=args.skip_xfoil,
        skip_vsp=args.skip_vsp, no_library=args.no_library,
        vsp_project=None if full_airframe else project, vsp_sets=vsp_sets,
    )
    sections = [out / "screening" / "REPORT.md"]
    stage_failures = {"screening": screening["failures"]}
    if full_airframe and not args.geometry_only:
        from source.full_airframe import run_full_airframe

        stage_failures["full-airframe"] = run_full_airframe(
            models, config, out / "full-airframe", jobs=args.jobs,
            project=project, sets=vsp_sets, pressure=not args.skip_spanwise,
        )
        sections.insert(0, out / "full-airframe" / "REPORT.md")
    if baseline and not (args.geometry_only or args.skip_spanwise):
        from source.span_analysis import run_spanwise

        _, errors = run_spanwise(models, config, out / "spanwise", args.jobs)
        stage_failures["spanwise"] = len(errors)
        sections.append(out / "spanwise" / "REPORT.md")
    refinement = []
    step_models = {path: name for path, name in models.items() if path.suffix.lower() in {".step", ".stp"}}
    if step_models and not (args.skip_refinement or args.mesh_level is not None):
        fine_config = dict(config, step_deflection_mm=config["step_deflection_mm"] / 2,
                           step_angular_deflection_rad=config["step_angular_deflection_rad"] * 2 / 3)
        fine = run_screening(
            step_models, fine_config, out / "refinement", geometry_only=args.geometry_only or not baseline,
            skip_xfoil=True, skip_vsp=True, no_library=True,
        )
        stage_failures["refinement"] = fine["failures"]
        refinement = refinement_summary(screening, fine, out)
        sections.append(out / "refinement" / "REPORT.md")
    return sections, refinement, stage_failures
