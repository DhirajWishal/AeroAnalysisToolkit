"""Group the aerodynamic report into topics with related figures and data."""

from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote, urlsplit


def node_text(node):
    if node.type in {"text", "code_inline"}:
        return node.content
    return "".join(node_text(child) for child in node.children)


def local_targets(node):
    if node.type in {"link", "image"}:
        url = urlsplit(node.attrs["href" if node.type == "link" else "src"])
        if url.path and not url.scheme and not url.netloc:
            yield Path(unquote(url.path))
    for child in node.children:
        yield from local_targets(child)


@dataclass
class ReportSection:
    title: str
    level: str = "h2"
    nodes: list = field(default_factory=list)
    data: list = field(default_factory=list)
    explanation: list = field(default_factory=list)

    def find(self, name):
        return next((target for node in self.nodes for target in local_targets(node) if target.name == name), None)


def split_sections(nodes):
    sections = []
    current = ReportSection("")
    for node in nodes:
        if node.type == "heading":
            if current.nodes or current.title:
                sections.append(current)
            current = ReportSection(node_text(node), node.tag)
        else:
            current.nodes.append(node)
    if current.nodes or current.title:
        sections.append(current)
    return sections


def attach_output_links(outputs, default, assignments):
    """Move the generated output list to the analysis topics it documents."""
    for node in outputs.nodes:
        if node.type == "bullet_list":
            for item in node.children:
                target = next(local_targets(item), None)
                owner = assignments.get(target.name, default) if target else default
                owner.nodes.extend(item.children)
        else:
            default.nodes.append(node)


def split_performance_table(table, performance, planform):
    rows = [[node_text(cell) for cell in row.children] for group in table.children for row in group.children]
    geometry_columns = ("CAD ref. area (m²)", "Fit/source planform difference")
    if not all(label in rows[0] for label in geometry_columns):
        performance.nodes.append(table)
        return
    performance.data = [
        [cell for column, cell in enumerate(row) if rows[0][column] not in geometry_columns] for row in rows
    ]
    planform.data = [
        [cell for column, cell in enumerate(row) if rows[0][column] in ("CAD export", *geometry_columns)]
        for row in rows
    ]


def full_airframe_topics(parent, subsections):
    results = next((section for section in subsections if section.title == "Full-airframe results"), None)
    span = next((section for section in subsections if section.title == "Spanwise loads"), None)
    strips = next((section for section in subsections if section.title == "Thin-airfoil strip comparison"), None)
    if span and strips:
        span.nodes.extend(strips.nodes)
        subsections.remove(strips)
    topics = [parent]
    if results:
        parent.title = "Full-airframe aerodynamic performance"
        planform = ReportSection("Planform fit")
        for node in results.nodes:
            text = node_text(node)
            if node.type == "table":
                split_performance_table(node, parent, planform)
            elif text.startswith("The planform difference is"):
                shape_note, _, moment_note = text.partition("Pitching moment")
                planform.explanation.append(shape_note.strip())
                if moment_note:
                    parent.explanation.append("Pitching moment" + moment_note)
            elif any(target.name == "planform_fit.png" for target in local_targets(node)):
                planform.nodes.append(node)
            else:
                parent.nodes.append(node)
        if planform.nodes:
            topics.append(planform)
        subsections.remove(results)
    for section in subsections:
        sweep_links = [node for node in section.nodes if any(
            path.name == "totals.csv" for path in local_targets(node)
        )]
        for node in sweep_links:
            section.nodes.remove(node)
            parent.nodes.append(node)
    return topics + subsections


def wing_screening_topics(parent, subsections):
    wing = next((section for section in subsections if section.title == "Main-wing lift screening"), None)
    outputs = next((section for section in subsections if section.title == "Outputs"), None)
    if wing and not any(node.type == "table" and any(child.type == "tbody" for child in node.children)
                        for node in wing.nodes):
        subsections.remove(wing)
        wing = None
    if outputs:
        subsection_targets = {
            name: wing for name in (
                "wing_stations.csv", "wing_predictions.png", "wing_polars.csv",
                "airfoil_polars.csv", "section_polars.png", "lift_targets.csv",
            )
        } if wing else {}
        attach_output_links(outputs, parent, subsection_targets)
        subsections.remove(outputs)
    parent.title = ("Refined STEP geometry and frontal area" if any(
        "refinement" in path.parts for node in parent.nodes for path in local_targets(node)
    ) else "CAD geometry and frontal area")
    if parent.find("cad_comparison.png"):
        parent.explanation.append(
            "The plan and side views show the CAD envelope. The frontal-area sweep shows how the projected "
            "area normal to the airflow changes with angle of attack."
        )
    return [parent, *subsections]


def lifting_surface_topics(parent, subsections):
    outputs = next((section for section in subsections if section.title == "Outputs"), None)
    if outputs:
        owners = {}
        for section in subsections:
            if section.title.startswith("Integrated loads"):
                names = ("lift_sweep.png", "totals.csv", "level_lift.csv")
            elif section.title.startswith("Main-wing lift by"):
                names = ("span_loading.png", "spanwise_loads.csv")
            elif section.title == "Section geometry and refinement":
                names = ("cad_sections.png", "section_geometry.csv", "airfoil_coordinates.csv", "mesh_check.csv")
            else:
                continue
            owners.update({name: section for name in names})
        attach_output_links(outputs, parent, owners)
        subsections.remove(outputs)
    return [parent, *subsections]


def organize_sections(nodes):
    sections = split_sections(nodes)
    topics, tessellation = [], []
    index = 0
    while index < len(sections):
        section = sections[index]
        index += 1
        formatter = {
            "Full-airframe aerodynamic estimate": full_airframe_topics,
            "CAD and aerodynamic screening": wing_screening_topics,
            "TALON preliminary aerodynamic screening": wing_screening_topics,
            "Spanwise aerodynamic loads": lifting_surface_topics,
            "TALON spanwise aerodynamic loads": lifting_surface_topics,
        }.get(section.title)
        if formatter:
            start = index
            while index < len(sections) and sections[index].level > section.level:
                index += 1
            topics.extend(formatter(section, sections[start:index]))
        elif section.title == "STEP tessellation sensitivity":
            section.explanation.append(
                "The coarse and refined STEP tessellations are compared at the same angles. The table "
                "reports the largest frontal-area change in the sweep and the boundary-edge counts."
            )
            tessellation.append(section)
        else:
            topics.append(section)
    return [section for section in topics + tessellation if section.nodes or section.data or section.level == "h1"]
