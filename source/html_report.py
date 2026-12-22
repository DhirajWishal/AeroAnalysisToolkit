"""Package an analysis and its data for browsing directly from a local folder."""

from base64 import b64encode
import csv
from hashlib import file_digest
import json
from pathlib import Path
import re
import shutil
from tempfile import NamedTemporaryFile
from urllib.parse import quote, unquote, urlsplit
from zipfile import ZIP_DEFLATED, ZipFile

from markdown_it import MarkdownIt
from markdown_it.token import Token
import numpy as np
import trimesh

from .geometry import STL_UNITS, body_transform
from .run_report import read_table, report_link
from .screening import model_tag

ASSETS = Path(__file__).with_name("viewer_assets")
STAGES = {
    "screening": "CAD screening", "refinement": "STEP refinement", "step-mesh": "STEP mesh acceptance",
    "full-airframe": "Full-airframe solver", "spanwise": "Lifting-surface solvers",
    "vspaero": "Direct VSPAERO panels", "avl": "AVL airframe",
}
IMAGES = {".jpg", ".jpeg", ".png", ".gif", ".webp"}
TEXT = {".json", ".log", ".md", ".txt", ".dat", ".in", ".avl", ".vspaero", ".polar", ".lod",
        ".history", ".vkey", ".csf", ".cases", ".vspgeom", ".obj", ".tri", ".vsp3"}
PAGE_CHARACTERS = 250_000


def payload(path, identifier, data):
    with path.open("w", encoding="utf-8") as stream:
        stream.write(f"window.aeroData[{json.dumps(identifier)}]=")
        json.dump(data, stream, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
        stream.write(";\n")


def binary(array, dtype):
    return b64encode(np.asarray(array, dtype=dtype).tobytes()).decode("ascii")


def layer_data(vertices, faces):
    """Triangulate for drawing, and keep the original polygon edges for wireframe."""
    vertices = np.asarray(vertices, dtype=float)
    if not len(vertices) or vertices.shape[1:] != (3,) or not np.isfinite(vertices).all():
        raise ValueError("Mesh has no finite vertices")
    triangles, edges = [], []
    face_count = 0
    for faces_by_size in faces:
        indices = np.asarray(faces_by_size, dtype=int)
        if not len(indices):
            continue
        if indices.min() < 0 or indices.max() >= len(vertices):
            raise ValueError("Mesh has out-of-range indices")
        face_count += len(indices)
        for i in range(1, indices.shape[1] - 1):
            triangles.append(indices[:, [0, i, i + 1]])
        for i in range(indices.shape[1]):
            edges.append(indices[:, [i, (i + 1) % indices.shape[1]]])
    if not triangles:
        raise ValueError("Mesh has no polygons")
    return dict(
        vertices=binary(vertices, "<f4"), triangles=binary(np.concatenate(triangles), "<u4"),
        edges=binary(np.unique(np.sort(np.concatenate(edges), axis=1), axis=0), "<u4"),
    ), dict(vertices=len(vertices), faces=face_count, bounds=[vertices.min(axis=0).tolist(),
                                                           vertices.max(axis=0).tolist()])


def read_polygons(path):
    """Read toolkit OBJ, Cart3D, and VSPAERO polygon files."""
    with path.open(encoding="ascii") as stream:
        if path.suffix == ".obj":
            vertices, polygons = [], []
            for line in stream:
                kind, *values = line.split()
                if kind == "v":
                    vertices.append(list(map(float, values)))
                elif kind == "f":
                    polygons.append([int(value.split("/")[0]) - 1 for value in values])
        else:
            header = next(stream).split()
            if path.suffix == ".tri":
                nodes, count = map(int, header)
            elif header == ["#", "vspgeom", "v3"]:
                next(stream)  # Number of geometries
                nodes, _, _ = map(int, next(stream).split())
            else:
                nodes = int(header[0])  # Legacy VSPGEOM
            vertices = [list(map(float, next(stream).split()[:3])) for _ in range(nodes)]
            if path.suffix == ".tri":
                polygons = [[int(value) - 1 for value in next(stream).split()] for _ in range(count)]
            else:
                count = int(next(stream))
                polygons = [[int(value) - 1 for value in next(stream).split()[1:]] for _ in range(count)]
    sizes = {}
    for polygon in polygons:
        if len(polygon) >= 3:
            sizes.setdefault(len(polygon), []).append(polygon)
    return vertices, sizes.values()


def avl_panels(path):
    """Display the lifting-surface panel layout defined by a toolkit AVL input."""
    lines = [line.split("!", 1)[0].strip() for line in path.read_text(encoding="ascii").splitlines()]
    lines = [line for line in lines if line]
    panels = []
    for start, stop in zip(
        starts := [i for i, line in enumerate(lines) if line == "SURFACE"],
        [*starts[1:], len(lines)],
    ):
        count, spacing, *_ = map(float, lines[start + 2].split())
        chord = np.linspace(0, 1, int(count) + 1)
        if spacing == 1:
            chord = (1 - np.cos(chord * np.pi)) / 2
        sections = [list(map(float, lines[i + 1].split()))
                    for i in range(start + 3, stop) if lines[i] == "SECTION"]
        for left, right in zip(sections, sections[1:]):
            if len(left) < 7:
                raise ValueError("Expected per-section AVL strip counts")
            span = np.linspace(0, 1, int(left[5]) + 1)[:, None]
            stations = (1 - span) * np.array(left[:4]) + span * np.array(right[:4])
            grid = np.repeat(stations[:, None, :3], len(chord), axis=1)
            grid[:, :, 0] += stations[:, 3, None] * chord
            quads = np.stack((grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]), axis=2)
            panels.append(quads.reshape(-1, 4, 3))
            if "YDUPLICATE" in lines[start:stop]:
                y = float(lines[lines.index("YDUPLICATE", start, stop) + 1])
                mirror = quads * [1, -1, 1] + [0, 2 * y, 0]
                panels.append(mirror.reshape(-1, 4, 3)[:, ::-1])
    if not panels:
        raise ValueError("AVL input has no supported lifting surfaces")
    points, indices = np.unique(np.concatenate(panels).reshape(-1, 3), axis=0, return_inverse=True)
    return points, [indices.reshape(-1, 4)]


def fuselage_surface(path):
    """Revolve the equivalent-area body profile saved by AVL."""
    points = np.loadtxt(path, skiprows=1)
    nose = int(np.argmin(points[:, 0]))
    top, bottom = points[nose::-1], points[nose:]
    if len(top) < 2 or top.shape != bottom.shape or not np.allclose(top[:, 0], bottom[:, 0]):
        raise ValueError("AVL body profile has mismatched stations")
    angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    radius = (top[:, 1] - bottom[:, 1])[:, None] / 2
    center = (top[:, 1] + bottom[:, 1])[:, None] / 2
    grid = np.stack((np.broadcast_to(top[:, :1], (len(top), len(angles))),
                     radius * np.sin(angles), center + radius * np.cos(angles)), axis=-1)
    ids = np.arange(grid.size // 3).reshape(grid.shape[:2])
    nxt = np.roll(ids, -1, axis=1)
    return grid.reshape(-1, 3), [np.stack((ids[:-1], nxt[:-1], nxt[1:], ids[1:]), axis=-1).reshape(-1, 4)]


def mesh_layer(path, settings, mode, origin=None):
    suffix = path.suffix.lower()
    if suffix == ".stl":
        mesh = trimesh.load_mesh(path, file_type="stl")
        vertices = mesh.vertices
        if mode != "body":
            vertices = vertices @ body_transform(settings.get("forward_axis", "-x"), settings.get("up_axis", "z")).T
            vertices *= STL_UNITS[settings.get("stl_units", "mm")] if mode == "input" else 0.001
            if origin is not None:
                vertices -= origin
        return layer_data(vertices, [mesh.faces])
    if suffix == ".avl":
        return layer_data(*avl_panels(path))
    if path.name == "fuselage.dat" or path.match("fuselage-*.dat"):
        return layer_data(*fuselage_surface(path))
    return layer_data(*read_polygons(path))


def collect_geometry(out, cases, settings, put):
    groups, warnings = [], []
    origins = {}
    for row in read_table(out / "vspaero" / "mesh_quality.csv"):
        if row.get("origin_m"):
            try:
                coords = json.loads(row["origin_m"])
                if len(coords) == 3 and all(isinstance(value, (float, int)) for value in coords):
                    origins[row["model"], row["grid"]] = tuple(coords)
            except (ValueError, TypeError, KeyError):
                warnings.append("A saved VSPAERO mesh origin could not be read.")
    for name, stage, folder, input_mesh in cases:
        layers, sections = [], []
        seen = set()
        for path in sorted(folder.rglob("*")) if folder.is_dir() else []:
            if not path.is_file():
                continue
            rel = path.relative_to(folder).as_posix()
            if path.name == "profiles.json":
                sections.extend(json.loads(path.read_text(encoding="utf-8")))
                continue
            if path.name == "wakes.csv":
                curves = {}
                with path.open(encoding="utf-8", newline="") as stream:
                    for row in csv.DictReader(stream):
                        curves.setdefault(row["wake"], []).append([float(row[f"{axis}_m"]) for axis in "xyz"])
                layers.append(dict(label=f"{path.parent.name} / Wake attachments", href=report_link(path, out),
                                   lines=list(curves.values()), kind="lines"))
                continue
            is_fuselage = path.name == "fuselage.dat" or path.match("fuselage-*.dat")
            if path.suffix.lower() not in {".stl", ".obj", ".tri", ".vspgeom", ".avl"} and not is_fuselage:
                continue
            if path.suffix == ".tri" and path.with_suffix(".stl").is_file():
                continue  # Cart3D and STL serialize the same triangle mesh.
            mode = "body"
            origin = None
            if path == input_mesh:
                mode = "input"
            elif (stage == "step-mesh" or (stage == "vspaero" and path.name != "surface.stl")
                  or (stage == "avl" and path.name != "cad-body.stl")) and path.suffix.lower() == ".stl":
                mode = "cad-mm"
                if stage == "vspaero":
                    origin = origins.get((name, path.parent.name), origins.get((name, "sweep")))
            try:
                with path.open("rb") as stream:
                    digest = file_digest(stream, "sha256").digest()
                if (digest, mode, origin) in seen:
                    continue
                seen.add((digest, mode, origin))
                data, stats = mesh_layer(path, settings, mode, origin)
            except (OSError, ValueError, TypeError, IndexError, StopIteration) as error:
                warnings.append(f"{name} / {stage} / {rel}: {error}")
                continue
            label = {
                "cad-body.stl": "CAD surface", "fitted-airframe.stl": "OpenVSP surface",
                "wing.vspgeom": "VSPAERO panels",
            }.get(path.name, path.stem.replace("-", " ").replace("_", " "))
            if is_fuselage:
                label = "Equivalent-area fuselage"
            if path.parent != folder:
                label = f"{path.parent.relative_to(folder).as_posix()} / {label}"
            if path == input_mesh:
                label = "Source STL"
            if path.suffix == ".avl":
                label += " · input grid"
            layers.append(dict(label=label, href=report_link(path, out), data=put(data), kind="mesh", **stats))
        if layers or sections:
            preferred = {
                "step-mesh": settings.get("mesh_level", "fine"),
                "vspaero": "sweep / VSPAERO panels",
            }.get(stage, "CAD surface")
            default = next((i for i, layer in enumerate(layers) if layer["label"] == preferred), 0)
            groups.append(dict(model=name, stage=STAGES.get(stage, stage), layers=layers,
                               sections=sections, default=default))
    return groups, warnings


def report_html(report, out, documents):
    markdown = MarkdownIt("commonmark", {"html": False}).enable("table")
    tokens = markdown.parse(report.read_text(encoding="utf-8"))
    for i, token in enumerate(tokens):
        for child in token.children or ():
            attribute = {"image": "src", "link_open": "href"}.get(child.type)
            if attribute is None:
                continue
            url = child.attrGet(attribute)
            target = urlsplit(url)
            if not target.scheme and not target.netloc and target.path:
                path = (report.parent / unquote(target.path)).resolve()
                destination = documents.get(path, path)
                child.attrSet(attribute, report_link(destination, out) if destination.is_relative_to(out) else "#")
            elif child.type == "image":
                child.attrSet(attribute, "")
        children = token.children or []
        if i and tokens[i - 1].type == "paragraph_open" and len(children) == 3:
            opening, label, closing = children
            if (opening.type == "link_open" and label.type == "text" and closing.type == "link_close"
                    and Path(urlsplit(opening.attrGet("href")).path).suffix.lower() in IMAGES):
                image = Token("image", "img", 0, attrs={"src": opening.attrGet("href"), "alt": label.content},
                              children=[label])
                token.children = [image]
    return markdown.renderer.render(tokens, markdown.options, {})


def file_entries(out, raw, put):
    entries = []
    for path in raw:
        suffix = path.suffix.lower()
        name = path.relative_to(out).as_posix()
        entry = dict(name=name, href=quote(name), bytes=path.stat().st_size, kind="file")
        if suffix == ".csv":
            with path.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.reader(stream)
                headers, rows = next(reader, []), list(reader)
            entry.update(kind="table", rows=len(rows), data=put(dict(headers=headers, rows=rows)))
        elif suffix in IMAGES:
            entry["kind"] = "image"
        elif suffix in TEXT:
            with path.open(encoding="utf-8-sig", errors="replace") as stream:
                preview = stream.read(PAGE_CHARACTERS + 1)
            entry.update(kind="text", data=put(dict(text=preview[:PAGE_CHARACTERS],
                                                    truncated=len(preview) > PAGE_CHARACTERS)))
        entries.append(entry)
    return entries


def write_html_report(out, report, pdf, settings, models, stages, *, avl_cases=None, attachments=None):
    """Write index.html and a ZIP whose root has everything the page needs."""
    viewer = out / "viewer"
    assets = viewer / "data"
    assets.mkdir(parents=True, exist_ok=True)
    payloads = []

    def put(data):
        identifier = f"data-{len(payloads)}"
        path = assets / f"{identifier}.js"
        payload(path, identifier, data)
        payloads.append(path)
        return identifier

    cases, inputs = [], []
    project = settings.get("vsp_project")
    inputs_to_copy = list(models)
    if project:
        inputs_to_copy.append(Path(project))
    for i, path in enumerate(inputs_to_copy, 1):
        target = viewer / "inputs" / f"{i:02d}" / path.name
        if path.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            if path != target:
                shutil.copy2(path, target)
        if target.is_file():
            inputs.append(target)
            if path in models and path.suffix.lower() == ".stl":
                cases.append((models[path], "Source STL", target.parent, target))

    for i, (path, name) in enumerate(models.items(), 1):
        tag = model_tag(i, path)
        cases.extend((name, stage, out / stage / tag, None) for stage in STAGES
                     if stage != "avl" or avl_cases is None)
        openvsp = out / "screening" / "openvsp"
        cases.append((name, "OpenVSP screening", openvsp / f"{tag}-{path.suffix[1:].lower()}", None))
    if len(models) == 1:
        cases.append((next(iter(models.values())), "OpenVSP project", out / "screening" / "openvsp" / "native-project", None))
    if avl_cases is not None:
        cases.extend((name, "avl", path, None) for name, path in avl_cases.items())
    groups, warnings = collect_geometry(out, cases, settings, put)
    groups.sort(key=lambda group: (group["model"], group["stage"] == "Source STL"))

    documents = {}
    for path in (report, pdf):
        target = path
        if not path.is_relative_to(out):
            target = viewer / "documents" / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            if path == pdf:
                from .pdf_report import render_pdf

                with NamedTemporaryFile(dir=target.parent, suffix=".tmp", delete=False) as reservation:
                    draft = Path(reservation.name)
                draft_pdf = draft.with_suffix(".pdf")
                try:
                    render_pdf(report, draft_pdf, attachments=attachments)
                    draft_pdf.replace(target)
                finally:
                    draft.unlink(missing_ok=True)
                    draft_pdf.unlink(missing_ok=True)
        documents[path] = target
    if documents[report] != report:
        # Keep the downloadable Markdown navigable after the external report is relocated.
        def relocate(match):
            target = urlsplit(match[1])
            if target.scheme or target.netloc or not target.path:
                return match[0]
            path = (report.parent / unquote(target.path)).resolve()
            if path.is_relative_to(out):
                return f"]({report_link(path, documents[report].parent)})"
            return match[0]
        source = report.read_text(encoding="utf-8")
        documents[report].write_text(re.sub(r"\]\(([^)\s]+)\)", relocate, source), encoding="utf-8")
    raw = set(inputs) | set(documents.values())
    raw.update(path for path in out.rglob("*") if path.is_file() and not path.is_relative_to(viewer)
               and path not in {out / "index.html", out / "results.zip"} and "__pycache__" not in path.parts)
    entries = file_entries(out, sorted(raw), put)
    heading = report.read_text(encoding="utf-8").splitlines()[0].removeprefix("# ")
    manifest = viewer / "run.js"
    payload(manifest, "run", dict(
        title=heading, groups=groups, files=entries, warnings=warnings, stages=stages,
        models=list(models.values()) or list(avl_cases or ()), started=settings.get("analysis_started_at"),
        conditions={key: settings.get(key) for key in ("speed_m_s", "mass_kg", "altitude_m", "alpha_deg")},
        report=put(dict(html=report_html(report, out, documents))),
        pdf=report_link(documents[pdf], out), markdown=report_link(documents[report], out),
    ))
    static = []
    for name in ("index.html", "styles.css", "scene.js", "app.js"):
        target = (out if name == "index.html" else viewer) / name
        shutil.copyfile(ASSETS / name, target)
        static.append(target)
    with NamedTemporaryFile(dir=out, suffix=".zip", delete=False) as file:
        draft = Path(file.name)
    try:
        with ZipFile(draft, "w", ZIP_DEFLATED, compresslevel=4) as archive:
            for path in [*static, manifest, *payloads, *sorted(raw)]:
                archive.write(path, path.relative_to(out).as_posix())
        draft.replace(out / "results.zip")
    finally:
        draft.unlink(missing_ok=True)
    for stale in assets.glob("data-*.js"):
        if re.fullmatch(r"data-[0-9]+\.js", stale.name) and int(stale.stem.split("-")[1]) >= len(payloads):
            stale.unlink()
