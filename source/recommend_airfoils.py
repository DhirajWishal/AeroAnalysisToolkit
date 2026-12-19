"""Rank single-element airfoils at one or more section design points."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from fnmatch import fnmatchcase
from functools import partial
import math
import os
from pathlib import Path
from shutil import which
import sys

import aerosandbox as asb
from aerosandbox.geometry.airfoil.airfoil_families import get_coordinates_from_raw_dat
import numpy as np

from .aerodynamics import section_polar


PROJECT_ROOT = Path(__file__).resolve().parents[1]
GEOMETRY_ERRORS = (OSError, ValueError, FloatingPointError, np.linalg.LinAlgError)
SOLVER_ERRORS = (*GEOMETRY_ERRORS, asb.XFoil.XFoilError, RuntimeError, KeyError)


def read_airfoil(path):
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    coordinates = get_coordinates_from_raw_dat([line.partition("#")[0] for line in lines])
    coordinates = coordinates[np.r_[True, np.any(np.diff(coordinates, axis=0) != 0, axis=1)]]
    if len(coordinates) < 5 or not np.isfinite(coordinates).all():
        raise ValueError("Too few distinct points or non-finite coordinates")

    x, y = coordinates.T
    signed_area = np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))
    if signed_area < 0:
        coordinates = coordinates[::-1]
    foil = asb.Airfoil(name=path.stem, coordinates=coordinates).normalize()
    x = foil.x()
    leading = foil.LE_index()
    if not 1 < leading < len(x) - 2 or min(x[0], x[-1]) < 0.95:
        raise ValueError("Expected a single upper-trailing-edge to lower-trailing-edge contour")
    # Rounded noses and blunt trailing edges can have small chordwise reversals.
    for surface in (x[:leading + 1][::-1], x[leading:]):
        if np.max(np.maximum.accumulate(surface) - surface) > 0.01:
            raise ValueError("Chordwise ordering is inconsistent with a single-element airfoil")
    foil = foil.repanel(n_points_per_side=81)
    thickness = foil.local_thickness(np.linspace(0, 1, 501))
    if not np.isfinite(thickness).all() or thickness.min() < -0.0005 or thickness.max() <= 0:
        raise ValueError("Upper and lower surfaces cross or have no thickness")
    return foil, float(thickness.max() * 100)


def at_target_lift(polar, angles, target_cl, min_confidence):
    """Interpolate the first rising crossing between consecutive valid sweep samples."""
    values = np.column_stack([polar[key] for key in ("CL", "CD", "CM")])
    confidence = polar.get("analysis_confidence")
    if confidence is not None:
        values = np.column_stack((values, confidence))
    samples = np.full((len(angles), values.shape[1]), np.nan)
    for angle, sample in zip(polar["alpha"], values):
        if not np.isfinite(angle):
            continue
        index = np.argmin(np.abs(angles - angle))
        # XFOIL writes polar angles to three decimal places.
        if abs(angles[index] - angle) <= 0.000501:
            samples[index] = sample

    lift, drag, moment = samples[:, :3].T
    valid = np.isfinite(samples).all(axis=1) & (drag > 0)
    if confidence is not None:
        valid &= samples[:, 3] >= min_confidence
    crossings = np.flatnonzero(valid[:-1] & valid[1:] & (np.diff(lift) > 0)
                              & (lift[:-1] <= target_cl) & (target_cl <= lift[1:]))
    if not len(crossings):
        return None
    i = crossings[0]
    bracket = lift[i:i + 2]
    result = {key: float(np.interp(target_cl, bracket, series[i:i + 2]))
              for key, series in (("alpha_deg", angles), ("CD", drag), ("CM", moment))}
    result["confidence"] = None if confidence is None else float(min(samples[i:i + 2, 3]))
    return result


def rank_one(path, args, angles, weights, xfoil, point_sweeps):
    try:
        foil, thickness = read_airfoil(path)
    except GEOMETRY_ERRORS:
        return None, "invalid or unsupported coordinates", None
    if not args.thickness[0] <= thickness <= args.thickness[1]:
        return None, "thickness outside limits", None

    points = []
    operating_points = getattr(args, "operating_points", None)
    for index, ((reynolds, lift), weight) in enumerate(zip(args.point, weights)):
        sweeps = point_sweeps[path][index] if point_sweeps is not None else (angles,)
        operating = operating_points[index] if operating_points is not None else {}
        mach = operating.get("mach", args.mach)
        n_crit = operating.get("n_crit", args.n_crit)
        result = None
        failures = []
        for sweep in sweeps:
            try:
                polar = section_polar(foil, sweep, reynolds, mach, n_crit, xfoil)
                result = at_target_lift(polar, sweep, lift, args.min_confidence)
            except SOLVER_ERRORS as error:
                failures.append(str(error))
            if result is not None:
                break
        if result is None:
            if len(failures) == len(sweeps):
                return None, "solver errors", failures[-1]
            return None, "no valid rising lift bracket", None
        if not args.cm[0] <= result["CM"] <= args.cm[1]:
            return None, "pitching moment outside limits", None
        if operating:
            result.update(case=operating["case"], section=operating["name"], mach=mach, n_crit=n_crit)
        points.append(dict(reynolds=reynolds, CL=lift, weight=weight, **result))
    mean_drag = math.fsum(point["weight"] * point["CD"] for point in points)
    return (mean_drag, path, thickness, points), None, None


def rank_airfoils(paths, args, angles, weights, xfoil, *, workers=1, point_sweeps=None, outcomes=None):
    paths = list(paths)
    evaluate = partial(rank_one, args=args, angles=angles, weights=weights, xfoil=xfoil,
                       point_sweeps=point_sweeps)
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(evaluate, paths))
    else:
        results = list(map(evaluate, paths))
    ranked = []
    rejected = Counter()
    for path, (candidate, reason, error) in zip(paths, results):
        if outcomes is not None:
            outcomes[path.relative_to(args.database).as_posix()] = reason or "qualified"
        if candidate is not None:
            ranked.append(candidate)
            continue
        if error and not rejected[reason]:
            print(f"Solver error for {path.name}\n{error}", file=sys.stderr)
        rejected[reason] += 1
    ranked.sort(key=lambda row: (row[0], row[1].as_posix().casefold(), row[1].as_posix()))
    return ranked, rejected


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--point", action="append", nargs=2, type=float, metavar=("RE", "CL"),
                      help="Section Reynolds number and target lift coefficient. Repeat for multiple points.")
    mode.add_argument("--target", type=Path, help="JSON target for staged NeuralFoil and XFOIL ranking")
    parser.add_argument("--output", type=Path, help="New directory for a staged --target run")
    parser.add_argument("--weights", nargs="+", type=float, help="Positive weight for each point (default equal)")
    parser.add_argument("--database", type=Path, help="Directory containing UIUC Selig-format .dat files")
    parser.add_argument("--pattern", action="append", help="Case-insensitive filename glob. Repeat to include multiple patterns.")
    parser.add_argument("--solver", choices=("neuralfoil", "xfoil"), default="neuralfoil")
    parser.add_argument("--xfoil", help="XFOIL executable path or command on PATH (also AERO_XFOIL)")
    parser.add_argument("--mach", type=float, default=0, help="Mach number shared by all operating points (default 0)")
    parser.add_argument("--n-crit", type=float, default=9, help="Transition amplification factor (default 9)")
    parser.add_argument("--alpha", type=float, nargs=2, default=(-6, 12), metavar=("MIN", "MAX"),
                        help="Angle-of-attack sweep limits in degrees (default -6 to 12)")
    parser.add_argument("--alpha-step", type=float, default=0.5, help="Maximum angle step in degrees (default 0.5)")
    parser.add_argument("--thickness", type=float, nargs=2, default=(0, 100), metavar=("MIN", "MAX"),
                        help="Allowed maximum section thickness as percent chord")
    parser.add_argument("--cm", type=float, nargs=2, metavar=("MIN", "MAX"),
                        help="Allowed quarter-chord pitching-moment coefficient at every operating point")
    parser.add_argument("--min-confidence", type=float, default=0.8, help="Minimum NeuralFoil confidence at both bracket samples (default 0.8)")
    parser.add_argument("--top", type=int, default=10, help="Number of ranks to show in the terminal (default 10)")
    parser.add_argument("--csv", type=Path, help="New CSV file with all qualifying airfoils and their operating points")
    args = parser.parse_args(argv)

    if args.target is not None:
        if args.output is None:
            parser.error("--target requires --output")
        for key, value in vars(args).items():
            if key not in {"target", "output", "top"} and value != parser.get_default(key):
                parser.error(f"Set {key.replace('_', '-')} in the JSON when using --target")
        if args.top < 1:
            parser.error("--top must be positive")
        return args, None, None, None
    if args.output is not None:
        parser.error("--output requires --target")

    if any(not (math.isfinite(re) and re > 0 and math.isfinite(lift)) for re, lift in args.point):
        parser.error("Each --point needs a positive finite Reynolds number and a finite lift coefficient")
    weights = args.weights if args.weights is not None else [1.0] * len(args.point)
    if len(weights) != len(args.point) or any(not math.isfinite(w) or w <= 0 for w in weights):
        parser.error("Supply one positive finite weight per --point")
    largest_weight = max(weights)
    scaled = [weight / largest_weight for weight in weights]
    total_weight = math.fsum(scaled)
    weights = [weight / total_weight for weight in scaled]
    if not (0 <= args.mach < 1 and math.isfinite(args.n_crit) and args.n_crit > 0):
        parser.error("--mach must be in [0, 1) and --n-crit must be finite and positive")
    low, high = args.alpha
    if not (-90 <= low < high <= 90 and high - low >= 0.01 and 0.01 <= args.alpha_step < math.inf):
        parser.error("Use increasing --alpha limits in [-90, 90] at least 0.01 degrees apart and a finite --alpha-step of at least 0.01")
    angles = np.linspace(low, high, math.ceil((high - low) / args.alpha_step) + 1)
    if not 0 <= args.thickness[0] <= args.thickness[1] <= 100:
        parser.error("--thickness must be an increasing range between 0 and 100 percent")
    if args.cm is None:
        args.cm = (-math.inf, math.inf)
    elif not (all(map(math.isfinite, args.cm)) and args.cm[0] <= args.cm[1]):
        parser.error("--cm must be an increasing finite range")
    if not 0 <= args.min_confidence <= 1 or args.top < 1:
        parser.error("--min-confidence must be in [0, 1] and --top must be positive")

    xfoil = None
    if args.solver == "xfoil":
        command = args.xfoil or os.environ.get("AERO_XFOIL") or "xfoil"
        xfoil = which(str(Path(command).expanduser()))
        if xfoil is None:
            parser.error(f"XFOIL executable {command!r} was not found. Supply --xfoil or set AERO_XFOIL.")
        xfoil = Path(xfoil).resolve()
    elif args.xfoil is not None:
        parser.error("--xfoil requires --solver xfoil")

    env_database = os.environ.get("AERO_AIRFOIL_FOLDER")
    checkout_database = PROJECT_ROOT / "data" / "airfoils"
    default_database = checkout_database if checkout_database.is_dir() else Path.cwd() / "data" / "airfoils"
    args.database = (args.database or (Path(env_database) if env_database else default_database)).expanduser().resolve()
    if not args.database.is_dir():
        parser.error(f"Airfoil directory {args.database} was not found. Extract the UIUC database there or supply --database.")
    return args, angles, weights, xfoil


def write_csv(path, ranked, args):
    fields = ("rank", "airfoil", "solver", "thickness_pct", "weighted_CD", "point", "reynolds", "CL", "weight",
              "mach", "n_crit", "alpha_deg", "CD", "CM", "confidence")
    if getattr(args, "operating_points", None) is not None:
        fields += ("case", "section")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for rank, (drag, airfoil, thickness, points) in enumerate(ranked, 1):
            for index, point in enumerate(points, 1):
                row = dict(rank=rank, airfoil=airfoil.relative_to(args.database).as_posix(), solver=args.solver,
                           thickness_pct=thickness, weighted_CD=drag, point=index, mach=args.mach, n_crit=args.n_crit)
                writer.writerow(row | point)


def main(argv=None):
    args, angles, weights, xfoil = parse_args(argv)
    if args.target is not None:
        from .airfoil_target import run_target

        try:
            return run_target(args.target, args.output, args.top)
        except (OSError, ValueError) as error:
            print(f"Airfoil target run failed: {error}", file=sys.stderr)
            return 2
    patterns = [pattern.casefold() for pattern in args.pattern or ["*.dat"]]
    paths = sorted(path for path in args.database.rglob("*") if path.suffix.lower() == ".dat" and path.is_file()
                   and any(fnmatchcase(path.name.casefold(), pattern) for pattern in patterns))
    if not paths:
        print(f"No matching .dat files in {args.database}.", file=sys.stderr)
        return 2
    if args.csv is not None and args.csv.exists():
        print(f"CSV path already exists: {args.csv}", file=sys.stderr)
        return 2
    ranked, rejected = rank_airfoils(paths, args, angles, weights, xfoil)
    print(f"{args.solver}: {len(ranked)} of {len(paths)} airfoils qualified in {args.database}")
    for reason, count in sorted(rejected.items()):
        print(f"  {count:5d}  {reason}")
    if args.csv is not None:
        try:
            write_csv(args.csv, ranked, args)
        except OSError as error:
            print(error, file=sys.stderr)
            return 2
    if not ranked:
        print("No airfoil met all supplied criteria.")
        return 1
    print("Rank  Weighted CD  Thickness %  Airfoil")
    for rank, (drag, path, thickness, _) in enumerate(ranked[:args.top], 1):
        print(f"{rank:4d}  {drag:11.6f}  {thickness:11.2f}  {path.relative_to(args.database).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
