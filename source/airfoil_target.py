"""Run a flight-condition target through NeuralFoil and XFOIL."""

import json
import math
from pathlib import Path
from shutil import which
from types import SimpleNamespace

import numpy as np

from .aerodynamics import conditions
from .recommend_airfoils import rank_airfoils, write_csv


def number(value, label, low, high=math.inf):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"Invalid {label}: {value!r}")
    return float(value)


def positive_int(value, label):
    if type(value) is not int or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return value


def bounds(values, label, low, high, minimum_width=0):
    start, stop = values
    start = number(start, label, low, high)
    stop = number(stop, label, low, high)
    if stop - start < minimum_width:
        raise ValueError(f"{label} bounds are reversed or too close together")
    return start, stop


def resolve_flight(target, flight):
    altitude = number(flight["altitude_m"], "altitude", -5000, 80000)
    mass = number(flight["mass_kg"], "aircraft mass", 0.001)
    area = number(flight["reference_area_m2"], "aircraft reference area", 1e-6)
    n_crit = number(flight["n_crit"], "Ncrit", 0.001)
    atmosphere = conditions({"altitude_m": altitude})
    viscosity = float(atmosphere.kinematic_viscosity())
    sound = float(atmosphere.speed_of_sound())
    density = float(atmosphere.density())
    weight = mass * 9.80665

    if "operating_cases" not in target:
        speed = number(flight["speed_m_s"], "flight speed", 0.001)
        q = .5 * density * speed**2
        mach = number(speed / sound, "Mach", 0, .999)
        sections = [
            dict(name=point["name"], reynolds=speed / viscosity *
                 number(point["chord_m"], "section chord", 1e-6),
                 CL=number(point["target_cl"], "target section lift", -math.inf),
                 weight=number(point["weight"], "section weight", 1e-12))
            for point in target["sections"]
        ]
        return dict(sections=sections, mach=mach, n_crit=n_crit, dynamic_pressure_pa=q,
                    aircraft_target_CL=weight / (q * area))

    semi = number(flight["span_m"], "aircraft span", .001) / 2
    sections, cases = [], []
    for case in target["operating_cases"]:
        name = case["name"]
        if not isinstance(name, str) or not name or any(item["name"] == name for item in cases):
            raise ValueError("Operating cases need unique nonempty names")
        speed = number(case["speed_m_s"], "flight speed", .001)
        load = number(case.get("load_factor", 1), "load factor", .001)
        case_weight = number(case["drag_weight"], "case drag weight", 1e-12)
        q = .5 * density * speed**2
        mach = number(speed / sound, "Mach", 0, .999)
        cases.append(dict(name=name, mach=mach, speed_m_s=speed, dynamic_pressure_pa=q,
                          aircraft_target_CL=load * weight / (q * area), lift_N=load * weight))
        for band in target["sections"]:
            lo, hi = bounds(band["half_span_bounds_m"], "section span", 0, semi, 1e-6)
            band_area = number(band["one_side_area_m2"], "section area", 1e-6)
            chord = number(band["chord_m"], "section chord", 1e-6)
            # Integral of the elliptical load over one wing band, normalized by total lift.
            a, b = lo / semi, hi / semi
            fraction = (math.asin(b) + b * math.sqrt(1 - b*b)
                        - math.asin(a) - a * math.sqrt(1 - a*a)) / math.pi
            sections.append(dict(name=band["name"], case=name, mach=mach, n_crit=n_crit,
                                 reynolds=speed * chord / viscosity,
                                 CL=load * weight * fraction / (q * band_area),
                                 weight=case_weight * band_area))
    return dict(sections=sections, operating_cases=cases, n_crit=n_crit)


def read_target(path):
    try:
        target = json.loads(path.read_text(encoding="utf-8-sig"))
        flight = target["flight"]
        requirements = target["requirements"]
        nn = target["neuralfoil"]
        xf = target["xfoil"]
        resolved = resolve_flight(target, flight)
        sections = resolved["sections"]
        if not sections:
            raise ValueError("The target needs at least one section")
        thickness = bounds(requirements.get("thickness_pct", [0, 100]), "thickness", 0, 100)
        cm_min = requirements.get("min_section_cm_c4")
        cm_min = -math.inf if cm_min is None else number(cm_min, "minimum quarter-chord moment", -math.inf)
        alpha = bounds(nn["alpha_deg"], "NeuralFoil angle", -90, 90, .01)
        alpha_step = number(nn["alpha_step_deg"], "NeuralFoil angle step", .01)
        min_confidence = number(nn["min_confidence"], "minimum NeuralFoil confidence", 0, 1)
        margin = number(nn.get("moment_margin", 0), "NeuralFoil moment margin", 0)
        count = positive_int(nn["shortlist_size"], "shortlist size")
        extra = nn.get("alternative_shortlist_size", 0)
        if extra != 0:
            positive_int(extra, "alternative shortlist size")
        moment_bands = [number(value, "shortlist moment band", 0)
                        for value in nn.get("moment_shortlist_bands", [])]
        nn_workers = positive_int(nn["workers"], "NeuralFoil workers")
        xf_workers = positive_int(xf["workers"], "XFOIL workers")
        xf_step = number(xf["alpha_step_deg"], "XFOIL angle step", .01, alpha[1] - alpha[0])
        window = number(xf["half_window_deg"], "XFOIL half-window", xf_step)
        retry = number(xf["retry_half_window_deg"], "XFOIL retry half-window", window)
        database = (path.parent / target["database"]).resolve()
        command = xf["executable"]
        executable = which(str(path.parent / command)) or which(command)
        baseline = target.get("baseline_airfoil")
        if baseline is not None and (not isinstance(baseline, str) or not baseline):
            raise ValueError("baseline_airfoil must be a nonempty database-relative path")
    except (KeyError, TypeError, OverflowError) as error:
        raise ValueError(f"Invalid target settings in {path}: {error}") from error
    if not database.is_dir():
        raise ValueError(f"Airfoil directory {database} was not found")
    if executable is None:
        raise ValueError(f"XFOIL executable {command!r} was not found")

    max_weight = max(section["weight"] for section in sections)
    total = math.fsum(section["weight"] / max_weight for section in sections)
    for section in sections:
        section["weight"] = section["weight"] / max_weight / total
    common = dict(database=database, point=[(s["reynolds"], s["CL"]) for s in sections],
                  mach=resolved.get("mach", 0), n_crit=resolved["n_crit"],
                  operating_points=sections if "operating_cases" in resolved else None,
                  thickness=thickness, min_confidence=min_confidence)
    neuralfoil = SimpleNamespace(**common, solver="neuralfoil", cm=(cm_min - margin, math.inf))
    xfoil = SimpleNamespace(**common, solver="xfoil", cm=(cm_min, math.inf))
    angles = np.linspace(*alpha, math.ceil((alpha[1] - alpha[0]) / alpha_step) + 1)
    resolved.update(database=str(database), xfoil=str(Path(executable).resolve()))
    return SimpleNamespace(target=target, resolved=resolved, neuralfoil=neuralfoil, xfoil=xfoil,
                           angles=angles, shortlist_size=count, baseline=baseline, nf_workers=nn_workers,
                           xf_workers=xf_workers, xf_step=xf_step, window=window, retry_window=retry,
                           alternative_size=extra, moment_bands=moment_bands)


def xfoil_sweeps(center, limits, step, window, retry_window):
    center = round(center / step) * step
    sweeps = []
    for width in (window, retry_window):
        increments = math.ceil(width / step)
        values = center + step * np.arange(-increments, increments + 1)
        sweep = np.unique(np.round(np.clip(values, limits[0], limits[-1]), 3))
        if not sweeps or not np.array_equal(sweeps[-1], sweep):
            sweeps.append(sweep)
    return sweeps


def max_abs_moment(points):
    return max(abs(point["CM"]) for point in points)


def shortlist_airfoils(ranked, settings):
    shortlist = {row[1]: row for row in ranked[:settings.shortlist_size]}
    if settings.alternative_size:
        moment = sorted(ranked, key=lambda row: (max_abs_moment(row[3]), row[0]))
        incidence = sorted(ranked, key=lambda row: (max(p["alpha_deg"] for p in row[3]), row[0]))
        pools = [moment, incidence]
        pools.extend([row for row in ranked if max_abs_moment(row[3]) <= band] for band in settings.moment_bands)
        for pool in pools:
            shortlist.update((row[1], row) for row in pool[:settings.alternative_size])
    return list(shortlist.values())


def summarize_case(points, name):
    local = [p for p in points if p["case"] == name]
    weight = math.fsum(p["weight"] for p in local)
    return dict(weighted_CD=math.fsum(p["CD"] * p["weight"] for p in local) / weight,
                max_alpha_deg=max(p["alpha_deg"] for p in local), max_abs_section_cm_c4=max_abs_moment(local))


def run_target(path, output, top):
    settings = read_target(path.resolve())
    nf, xf = settings.neuralfoil, settings.xfoil
    resolved, angles = settings.resolved, settings.angles
    paths = sorted(p for p in nf.database.rglob("*") if p.suffix.lower() == ".dat" and p.is_file())
    if not paths:
        raise ValueError(f"No .dat files in {nf.database}")
    baseline = nf.database / settings.baseline if settings.baseline is not None else None
    if baseline is not None and baseline not in paths:
        raise ValueError(f"Baseline airfoil {settings.baseline!r} was not found in {nf.database}")
    output.mkdir(parents=True)
    weights = [section["weight"] for section in resolved["sections"]]

    print(f"NeuralFoil: screening {len(paths)} airfoils with {settings.nf_workers} workers", flush=True)
    ranked, nf_rejected = rank_airfoils(paths, nf, angles, weights, None, workers=settings.nf_workers)
    write_csv(output / "neuralfoil.csv", ranked, nf)
    shortlist = shortlist_airfoils(ranked, settings)
    if baseline is not None and baseline not in {entry[1] for entry in shortlist}:
        shortlist.extend(entry for entry in ranked if entry[1] == baseline)

    sweeps = {
        foil: [xfoil_sweeps(point["alpha_deg"], angles, settings.xf_step, settings.window, settings.retry_window)
               for point in points]
        for _, foil, _, points in shortlist
    }
    outcomes = {}
    print(f"XFOIL: checking {len(sweeps)} of {len(ranked)} NeuralFoil qualifiers with {settings.xf_workers} workers",
          flush=True)
    confirmed, xf_rejected = rank_airfoils(
        sweeps, xf, angles, weights, Path(resolved["xfoil"]), workers=settings.xf_workers,
        point_sweeps=sweeps, outcomes=outcomes,
    )
    write_csv(output / "xfoil.csv", confirmed, xf)
    finalists = [
        dict(airfoil=foil.relative_to(nf.database).as_posix(), weighted_CD=drag,
             thickness_pct=thickness, min_section_cm_c4=min(p["CM"] for p in points),
             max_section_cm_c4=max(p["CM"] for p in points), max_abs_section_cm_c4=max_abs_moment(points),
             max_section_alpha_deg=max(p["alpha_deg"] for p in points),
             cases={case["name"]: summarize_case(points, case["name"])
                    for case in resolved.get("operating_cases", [])})
        for drag, foil, thickness, points in confirmed
    ]
    manifest = dict(
        target=settings.target, resolved=resolved,
        neuralfoil=dict(scanned=len(paths), qualified=len(ranked), rejected=nf_rejected),
        xfoil=dict(checked=len(shortlist), qualified=len(confirmed), rejected=xf_rejected, outcomes=outcomes),
        winner=finalists[0] if finalists else None,
        finalists=finalists,
    )
    (output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if not confirmed:
        print("No shortlisted airfoil met all XFOIL requirements.")
        return 1
    print(f"XFOIL: {len(confirmed)} of {len(shortlist)} qualified")
    print("Rank  Weighted CD  Thickness %  Min section Cm  Airfoil")
    for index, row in enumerate(finalists[:top], 1):
        print(f"{index:4d}  {row['weighted_CD']:11.6f}  {row['thickness_pct']:11.2f}"
              f"  {row['min_section_cm_c4']:+14.5f}  {row['airfoil']}")
    return 0
