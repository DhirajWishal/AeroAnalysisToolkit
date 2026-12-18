"""Charts derived from the saved aerodynamic result tables."""

from collections import defaultdict
import csv
from io import BytesIO

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np


PALETTE = ("#236384", "#B65A26", "#218064", "#795693", "#6D6760")


def chart_axes(count, height=2.65):
    figure = Figure(figsize=(8.8, height), layout="constrained")
    axes = figure.subplots(1, count, squeeze=False)[0]
    for axis in axes:
        axis.tick_params(labelsize=8)
        axis.grid(alpha=0.18, axis="y")
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    return figure, axes


def performance_chart(rows):
    figure, axes = chart_axes(3, height=2.9)
    series = defaultdict(list)
    for row in rows:
        series[row["model"]].append(row)
    for index, (model, group) in enumerate(series.items()):
        group.sort(key=lambda row: float(row["alpha_deg"]))
        angles = [float(row["alpha_deg"]) for row in group]
        for axis, field, label in zip(
            axes, ("lift_N", "drag_est_N", "Cm"), ("Lift (N)", "Estimated drag (N)", "Pitching moment coefficient")
        ):
            axis.plot(angles, [float(row[field]) for row in group], color=PALETTE[index % len(PALETTE)],
                      marker="o", markersize=2.7, linewidth=1.2, label=model)
            axis.set_title(label, fontsize=9)
            axis.set_xlabel("Angle of attack (deg)", fontsize=8)
    if len(series) > 1:
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="outside lower center", ncols=min(3, len(series)),
                      fontsize=7, frameon=False)
    return figure


def horizontal_bars(rows, specs, *, comparison=None):
    height = max(2.25, 1.0 + 0.29 * len(rows))
    figure, axes = chart_axes(len(specs), height=height)
    labels = [row["model"] for row in rows]
    position = np.arange(len(labels))
    for index, (axis, (field, title)) in enumerate(zip(axes, specs)):
        axis.set_title(title, fontsize=9)
        axis.grid(False, axis="y")
        axis.grid(alpha=0.18, axis="x")
        values = [float(row[field]) for row in rows]
        if comparison and index == len(axes) - 1:
            second_field, first_name, second_name = comparison
            axis.barh(position - 0.16, values, 0.32, color=PALETTE[0], label=first_name)
            axis.barh(position + 0.16, [int(row[second_field]) for row in rows], 0.32,
                      color=PALETTE[1], label=second_name)
            handles, entries = axis.get_legend_handles_labels()
            figure.legend(handles, entries, loc="outside lower center", ncols=2, fontsize=7, frameon=False)
        else:
            axis.barh(position, values, 0.47, color=PALETTE[0])
            axis.axvline(0, color="#536872", linewidth=0.65)
        axis.set_yticks(position, labels if index == 0 else [])
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=bool(comparison and index == len(axes) - 1)))
        axis.invert_yaxis()
    return figure


def chart_for_section(section, directory):
    if section.title == "Full-airframe aerodynamic performance":
        filename = "totals.csv"
        caption = "Integrated aerodynamic loads over the commanded angles of attack."
        build = performance_chart
    elif section.title == "Lattice resolution check":
        filename = "mesh_check.csv"
        caption = "Refined result minus baseline at the tested angle nearest the required lift."

        def build(rows):
            return horizontal_bars(rows, (("lift_change_N", "Lift change (N)"),
                                           ("induced_drag_change_N", "Induced drag change (N)")))
    elif section.title == "STEP tessellation sensitivity":
        filename = "tessellation_check.csv"
        caption = "Change in screened frontal area and the boundary-edge count at each tessellation."

        def build(rows):
            return horizontal_bars(rows, (("max_frontal_change_pct", "Max. frontal-area change (%)"),
                                           ("coarse_boundary_edges", "Boundary edges")),
                                   comparison=("fine_boundary_edges", "Coarse", "Refined"))
    else:
        return None
    path = section.find(filename)
    if not path or not (directory / path).is_file():
        return None
    with (directory / path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        return None
    figure = build(rows)
    image = BytesIO()
    figure.savefig(image, format="png", dpi=170, facecolor="white")
    image.seek(0)
    return image, caption
