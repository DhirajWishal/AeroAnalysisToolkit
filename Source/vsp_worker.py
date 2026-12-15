"""Run with the Python version shipped for the selected OpenVSP SDK."""

import json
import math
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace


def raise_api_errors(vsp):
    manager = vsp.ErrorMgrSingleton.getInstance()
    errors = []
    while manager.GetNumTotalErrors():
        errors.append(manager.PopLastError().GetErrorString())
    if errors:
        raise RuntimeError("; ".join(errors))


def build_wing(vsp, stations, foil_files):
    wing = vsp.AddGeom("WING", "")
    vsp.SetGeomName(wing, "CAD-derived main wing")
    for _ in range(len(stations) - 2):
        vsp.InsertXSec(wing, 1, vsp.XS_FOUR_SERIES)
    for axis, location in zip("XYZ", stations[0][:3]):
        vsp.SetParmVal(wing, axis + "_Rel_Location", "XForm", location)
    xsurf = vsp.GetXSecSurf(wing, 0)
    vsp.SetParmVal(wing, "Tess_W", "Shape", 49)
    for i, (station, foil) in enumerate(zip(stations, foil_files)):
        vsp.ChangeXSecShape(xsurf, i, vsp.XS_FILE_AIRFOIL)
        section = vsp.GetXSec(xsurf, i)
        vsp.ReadFileAirfoil(section, foil)
        vsp.SetParmVal(vsp.GetXSecParm(section, "Twist"), station[4])
        vsp.SetParmVal(vsp.GetXSecParm(section, "Twist_Location"), 0.0)
        if i:
            previous = stations[i - 1]
            dx, dy, dz = (station[j] - previous[j] for j in range(3))
            vsp.SetDriverGroup(wing, i, vsp.SPAN_WSECT_DRIVER, vsp.ROOTC_WSECT_DRIVER, vsp.TIPC_WSECT_DRIVER)
            for name, value in {
                "Span": math.hypot(dy, dz),
                "Root_Chord": previous[3], "Tip_Chord": station[3],
                "Sweep_Location": 0.0,
                "Sweep": math.degrees(math.atan2(dx, dy)),
                "Dihedral": math.degrees(math.atan2(dz, dy)),
                "SectTess_U": 10,
            }.items():
                vsp.SetParmVal(vsp.GetXSecParm(section, name), value)
        vsp.Update()
    raise_api_errors(vsp)
    return wing


def run(job, root):
    sys.path.insert(0, str(root / "python" / "openvsp"))
    sys.modules["openvsp_config"] = SimpleNamespace(
        LOAD_GRAPHICS=False, LOAD_FACADE=False, LOAD_MULTI_FACADE=False, _IGNORE_IMPORTS=True, FACADE_PORT=-1,
    )
    dll_path = os.add_dll_directory(str(root)) if os.name == "nt" else None
    try:
        import openvsp as vsp

        vsp.SetVSPAEROPath(str(root))
        print(vsp.GetVSPVersion(), flush=True)
        vsp.ClearVSPModel()
        if job.get("project"):
            shutil.copyfile(job["project"], "wing.vsp3")
            thick, thin = job["thick_set"], job["thin_set"]
        else:
            build_wing(vsp, job["stations"], job["foil_files"])
            vsp.WriteVSPFile("wing.vsp3", vsp.SET_ALL)
            thick, thin = vsp.SET_NONE, vsp.SET_ALL
        vsp.ClearVSPModel()
        vsp.ReadVSPFile("wing.vsp3")
        vsp.Update()
        if job.get("prepare_only"):
            vsp.ExportFile("fitted-airframe.stl", vsp.SET_ALL, vsp.EXPORT_STL)
            raise_api_errors(vsp)
            vsp.ClearVSPModel()
            vsp.ReadVSPFile("wing.vsp3")
            vsp.Update()
        geometry = "VSPAEROComputeGeometry"
        vsp.SetAnalysisInputDefaults(geometry)
        vsp.SetIntAnalysisInput(geometry, "GeomSet", [thick])
        vsp.SetIntAnalysisInput(geometry, "ThinGeomSet", [thin])
        vsp.ExecAnalysis(geometry)
        raise_api_errors(vsp)
        if job.get("prepare_only"):
            if not Path("wing.vspgeom").is_file():
                raise RuntimeError("VSPAERO did not export the full-airframe panel mesh")
            return
        angles = job["angles"]
        refs = job["refs"]
        analysis = "VSPAEROSweep"
        vsp.SetAnalysisInputDefaults(analysis)
        for key, value in {
            "GeomSet": thick, "ThinGeomSet": thin, "RefFlag": 0,
            "AlphaNpts": len(angles), "NCPU": 2, "WakeNumIter": 5, "NumWakeNodes": 32,
        }.items():
            vsp.SetIntAnalysisInput(analysis, key, [value])
        for key, value in {
            "AlphaStart": angles[0], "AlphaEnd": angles[-1],
            "MachStart": job["mach"], "ReCref": job["reynolds"],
            "Rho": job["density"], "Vinf": job["speed"],
            "Sref": refs["area_m2"], "bref": refs["span_m"], "cref": refs["mac_m"],
            **dict(zip(("Xcg", "Ycg", "Zcg"), refs["moment_xyz_m"])),
        }.items():
            vsp.SetDoubleAnalysisInput(analysis, key, [value])
        raise_api_errors(vsp)
        result = vsp.ExecAnalysis(analysis)
        raise_api_errors(vsp)
        if not result or not Path("wing.polar").is_file():
            raise RuntimeError("VSPAERO did not produce a polar")
    finally:
        if dll_path is not None:
            dll_path.close()


if __name__ == "__main__":
    run(json.loads(Path("job.json").read_text(encoding="utf-8")), Path(sys.argv[1]).resolve())
