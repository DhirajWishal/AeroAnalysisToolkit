"""Resolve and validate analysis settings."""

from collections.abc import Mapping
import json
import math
import os
from pathlib import Path
from shutil import which


def load_config(args, models=(), *, base=None):
    from .geometry import STL_UNITS, body_transform

    package_dir = Path(__file__).resolve().parent
    defaults = package_dir / "data" / "defaults.json"
    if not defaults.is_file():
        defaults = package_dir.parent / "data" / "defaults.json"
    config = json.loads(defaults.read_text(encoding="utf-8"))
    base = Path.cwd() if base is None else base
    if args.config is not None:
        if isinstance(args.config, Mapping):
            overrides = dict(args.config)
        else:
            path = (base / args.config).resolve()
            overrides = json.loads(path.read_text(encoding="utf-8-sig"))
            base = path.parent
        if not isinstance(overrides, dict):
            raise ValueError("The settings file must contain a JSON object")
        for key in ("wing_fit", "tail_fit"):
            if key in overrides:
                if not isinstance(overrides[key], dict):
                    raise ValueError(f"{key} must be a JSON object")
                overrides[key] = dict(config[key], **overrides[key])
        config.update(overrides)
    for key in ("avl_cad_fits", "vspaero_cad_wakes", "vspaero_cad_preparation"):
        if not isinstance(config.get(key, {}), dict):
            raise ValueError(f"{key} must be a JSON object keyed by model stem")
    previous_forward = config["forward_axis"]
    previous_up = config["up_axis"]
    if args.vspaero or (args.airframe_solver or config.get("airframe_solver")) == "avl":
        prep_key = "vspaero_cad_preparation" if args.vspaero else "avl_cad_fits"
        preparation = config.get(prep_key, {})
        presets = [preparation.get(path.stem, {}) for path in models]
        if any(not isinstance(preset, dict) for preset in presets):
            raise ValueError(f"Each {prep_key} preset must be a JSON object")
        axes = {(preset.get("forward_axis", previous_forward), preset.get("up_axis", previous_up))
                for preset in presets}
        if len(axes) == 1:
            previous_forward, previous_up = axes.pop()
    forward = previous_forward if args.forward is None else args.forward
    up = args.up
    if not isinstance(forward, str) or not isinstance(previous_forward, str):
        raise ValueError("forward_axis must be a signed CAD axis")
    forward = forward.lower()
    if up is None:
        if forward.lstrip("+-") == previous_forward.lower().lstrip("+-"):
            up = previous_up
        else:
            up = "y" if forward.lstrip("+-") == "z" else "z"
    if not isinstance(up, str):
        raise ValueError("up_axis must be a signed CAD axis")
    up = up.lower()
    body_transform(forward, up)
    config.update(forward_axis=forward, up_axis=up)
    for argument, setting in (
        ("speed", "speed_m_s"), ("altitude", "altitude_m"), ("mass", "mass_kg"),
        ("alpha", "alpha_deg"), ("stl_units", "stl_units"), ("tail", "tail_mode"), ("geometry_fit", "geometry_fit"),
        ("span_elements", "span_elements"), ("lattice_span", "lattice_span"), ("lattice_chord", "lattice_chord"),
    ):
        value = getattr(args, argument)
        if value is not None:
            config[setting] = value
    if args.analysis_scope not in ("full-airframe", "lifting-surfaces"):
        raise ValueError("analysis_scope must be full-airframe or lifting-surfaces")
    if config["geometry_fit"] not in ("wing", "bwb"):
        raise ValueError("geometry_fit must be wing or bwb")
    if args.vspaero and (args.vsp_project or args.skip_vsp or args.wing_baseline or args.airframe_solver in ("vlm", "avl")
                         or args.analysis_scope != "full-airframe"):
        raise ValueError("--vspaero requires the direct full-airframe STEP workflow with VSPAERO enabled")
    config["airframe_solver"] = ("panel" if args.vspaero else
                                 args.airframe_solver or ("panel" if args.vsp_project else config.get("airframe_solver", "vlm")))
    if config["airframe_solver"] not in ("vlm", "panel", "avl"):
        raise ValueError("airframe_solver must be vlm, panel, or avl")
    if config["airframe_solver"] == "avl":
        if args.analysis_scope != "full-airframe" or args.wing_baseline or args.vsp_project:
            raise ValueError("AVL requires the direct CAD-derived full-airframe workflow")
        fits = config.get("avl_cad_fits", {})
        if missing := [p.name for p in models if p.stem not in fits]:
            raise ValueError(f"No AVL CAD fit configured for {', '.join(missing)}")
    if args.cg is not None or args.elevator_hinge is not None:
        if config["airframe_solver"] != "avl":
            raise ValueError("--cg and --elevator-hinge apply to the AVL workflow")
        if args.cg is not None and (len(args.cg) != 3 or not all(math.isfinite(value) for value in args.cg)):
            raise ValueError("--cg requires three finite coordinates in metres")
        if args.elevator_hinge is not None and (args.cg is None or not 0 < args.elevator_hinge < 1):
            raise ValueError("--elevator-hinge requires --cg and a chord fraction strictly between zero and one")
    if config["airframe_solver"] == "avl":
        config.update(avl_cg_m=list(args.cg) if args.cg is not None else None, avl_elevator_hinge=args.elevator_hinge)
    if args.analysis_scope == "full-airframe" and args.vsp_project and config["airframe_solver"] != "panel":
        raise ValueError("A native --vsp-project requires --airframe-solver=panel")
    if (args.analysis_scope == "full-airframe" and config["airframe_solver"] == "panel"
            and args.vsp_project is None and not (args.geometry_only or args.vspaero)):
        raise ValueError("Native panel analysis requires a full-airframe --vsp-project.")
    for key in ("lattice_span", "lattice_chord"):
        if key in config and (type(config[key]) is not int or config[key] < 1):
            raise ValueError(f"--{key.replace('_', '-')} must be a positive integer.")
    elements = config.setdefault("span_elements", None)
    if elements is not None and (type(elements) is not int or elements < 2 or elements % 2):
        raise ValueError("--span-elements must be a positive even integer")
    if config["stl_units"] not in STL_UNITS:
        raise ValueError("Invalid STL units in the configuration")
    if config["tail_mode"] == "talon":
        config["tail_mode"] = "vtail"
        for key, value in TALON_TAIL_FIT.items():
            if config["tail_fit"][key] is None:
                config["tail_fit"][key] = value
    if config["tail_mode"] not in ("auto", "vtail", "none"):
        raise ValueError("tail_mode must be auto, vtail or none")
    for argument, setting in (("wing_aft_limit", "aft_limit_m"), ("minimum_chord", "minimum_chord_m")):
        value = getattr(args, argument)
        if value is not None:
            config["wing_fit"][setting] = value
        limit = config["wing_fit"][setting]
        if limit is not None and (not math.isfinite(limit) or limit <= 0):
            raise ValueError(f"{setting} must be finite and positive")
    for key, value in config["tail_fit"].items():
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError(f"tail_fit.{key} must be finite and positive")
    resolve_tools(config, base)
    for key in ("speed_m_s", "mass_kg", "step_deflection_mm", "step_angular_deflection_rad", "n_crit"):
        if not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if not math.isfinite(config["altitude_m"]):
        raise ValueError("Altitude must be finite")
    angles = list(config["alpha_deg"])
    steps = [right - left for left, right in zip(angles, angles[1:])]
    if len(angles) < 3 or not all(map(math.isfinite, angles)) or min(steps) <= 0:
        raise ValueError("Supply at least three finite, increasing angle-of-attack values")
    config["alpha_deg"] = angles
    lifting_surfaces = args.analysis_scope == "lifting-surfaces" or args.wing_baseline
    if args.analysis_scope == "full-airframe" and config["airframe_solver"] == "panel" and args.skip_vsp and not args.geometry_only:
        raise ValueError("The thick panel solve uses VSPAERO. Use --airframe-solver=vlm with --skip-vsp.")
    if (lifting_surfaces and not (args.geometry_only or args.skip_vsp)
            and (config["openvsp"] or args.vsp_project) and not all(math.isclose(s, steps[0]) for s in steps)):
        raise ValueError("The lifting-surface VSPAERO sweep requires regular angle increments.")
    twists = list(args.tip_twist_delta if args.tip_twist_delta is not None else config["tip_twist_delta_deg"])
    if not all(map(math.isfinite, twists)):
        raise ValueError("Tip twist changes must be finite")
    if args.tip_twist_delta is not None and not lifting_surfaces:
        raise ValueError("Tip twist deltas apply to --wing-baseline or --analysis-scope=lifting-surfaces. "
                         "Supply each full-airframe CAD variant as a model to compare its actual geometry.")
    config["tip_twist_delta_deg"] = twists
    if type(args.jobs) is not int or args.jobs < 1:
        raise ValueError("--jobs must be positive")
    if args.vsp_project and (args.skip_vsp or args.geometry_only or not Path(args.vsp_project).is_file()
                             or Path(args.vsp_project).suffix.lower() != ".vsp3"):
        raise ValueError("--vsp-project requires an existing .vsp3 file with VSPAERO enabled")
    if args.vsp_project and not (config["openvsp"] and config["openvsp_python"]):
        raise ValueError("A native OpenVSP project requires openvsp and openvsp_python in the settings")
    return config


TALON_TAIL_FIT = {
    "leading_aft_min_m": 0.385,
    "trailing_aft_min_m": 0.595,
    "minimum_chord_m": 0.11,
    "probe_start_m": 0.05,
    "probe_stop_m": 0.36,
    "probe_step_m": 0.005,
}


def resolve_tools(config, base):
    for key in ("airfoil_folder", "freecad_python", "xfoil", "openvsp", "avl_executable", "vspaero_executable"):
        env = os.environ.get(f"AERO_{key.upper()}")
        value = env or config.get(key)
        if value:
            path = Path(value).expanduser()
            command = which(value) if key not in {"airfoil_folder", "openvsp"} and path.name == value else None
            value = str(Path(command).resolve() if command else ((Path.cwd() if env else base) / path).resolve())
        config[key] = value
    launcher = config.get("openvsp_python")
    if launcher is None:
        return
    if not isinstance(launcher, list) or not launcher or not all(isinstance(arg, str) and arg for arg in launcher):
        raise ValueError("openvsp_python must be a nonempty JSON array of command arguments")
    executable, *arguments = launcher
    command = which(executable) if Path(executable).name == executable else None
    config["openvsp_python"] = [str(Path(command).resolve() if command else (base / executable).resolve()), *arguments]


def vspaero_executable(config):
    if config["vspaero_executable"]:
        return Path(config["vspaero_executable"])
    if config["openvsp"]:
        return Path(config["openvsp"]) / ("vspaero.exe" if os.name == "nt" else "vspaero")
    raise ValueError("Configure openvsp or vspaero_executable to run VSPAERO")
