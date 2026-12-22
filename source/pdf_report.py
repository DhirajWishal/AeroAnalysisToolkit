"""Render the generated Markdown report and its linked figures as a portable PDF."""

import argparse
from functools import partial
from html import escape
from io import BytesIO
from itertools import groupby
import os
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

from markdown_it import MarkdownIt
from markdown_it.tree import SyntaxTreeNode
import matplotlib
from PIL import Image as RasterImage, ImageChops
from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfdoc, pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Image, KeepTogether, ListFlowable, ListItem, Paragraph
from reportlab.platypus import SimpleDocTemplate, Spacer, Table, TableStyle

from .report_charts import chart_for_section
from .report_sections import local_targets, organize_sections


MARGIN = 45
WIDTH = A4[0] - 2 * MARGIN - 12
IMAGE_FORMATS = {".png", ".jpg", ".jpeg", ".gif", ".webp"}
BODY_FONT = "ReportSans"
DASHES = str.maketrans("–—−‑", "----")


def make_styles():
    fonts = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    for name, filename in (
        (BODY_FONT, "DejaVuSans.ttf"),
        ("ReportSans-Bold", "DejaVuSans-Bold.ttf"),
        ("ReportSans-Italic", "DejaVuSans-Oblique.ttf"),
        ("ReportSans-BoldItalic", "DejaVuSans-BoldOblique.ttf"),
    ):
        pdfmetrics.registerFont(TTFont(name, fonts / filename))
    pdfmetrics.registerFontFamily(
        BODY_FONT, normal=BODY_FONT, bold="ReportSans-Bold",
        italic="ReportSans-Italic", boldItalic="ReportSans-BoldItalic",
    )
    body = ParagraphStyle("Body", fontName=BODY_FONT, fontSize=9.25, leading=13.8, textColor=colors.black, spaceAfter=7)
    section = ParagraphStyle("Section", parent=body, fontName="ReportSans-Bold", fontSize=15,
                             leading=19, spaceBefore=14, spaceAfter=7, keepWithNext=True)
    cell = ParagraphStyle("Cell", parent=body, fontSize=7.5, leading=10.8, spaceAfter=0)
    return {
        "body": body,
        "title": ParagraphStyle("Title", parent=section, fontSize=25, leading=30, spaceBefore=0, spaceAfter=15),
        "section": section,
        "subsection": ParagraphStyle("Subsection", parent=section, fontSize=11, leading=15),
        "caption": ParagraphStyle("Caption", parent=body, fontSize=8.5, leading=12, spaceBefore=4, spaceAfter=2),
        "cell": cell,
        "numeric": ParagraphStyle("Numeric", parent=cell, alignment=TA_RIGHT),
        "header": ParagraphStyle("Header", parent=cell, fontName="ReportSans-Bold", textColor=colors.white),
    }


def text_content(node):
    if node.type in {"text", "code_inline"}:
        return node.content.translate(DASHES)
    return "".join(text_content(child) for child in node.children)


def page_marks(canvas, document):
    canvas.saveState()
    page_width, page_height = A4
    canvas.setStrokeColor(colors.black)
    canvas.setLineWidth(0.35)
    canvas.line(MARGIN + 6, page_height - 34, page_width - MARGIN - 6, page_height - 34)
    canvas.line(MARGIN + 6, 34, page_width - MARGIN - 6, 34)
    canvas.setFont(BODY_FONT, 8)
    canvas.setFillColor(colors.black)
    canvas.drawString(MARGIN + 6, page_height - 25, "AeroAnalysisToolkit  /  Aerodynamic analysis")
    canvas.drawRightString(page_width - MARGIN - 6, 22, str(document.page))
    canvas.restoreState()


class ReportLayout:
    def __init__(self, source, output):
        self.source = source
        self.output = output
        self.styles = make_styles()
        self.figures = {}

    def figure(self, target, label, context):
        path = (self.source.parent / unquote(target.path)).resolve()
        if path not in self.figures:
            number = len(self.figures) + 1
            caption = label[:1].upper() + label[1:]
            if path.name == "planform_fit.png" and context:
                caption = f"{context} · {caption.lower()}"
            elif path.parent.name in {"screening", "refinement"}:
                qualifier = "baseline tessellation" if path.parent.name == "screening" else "refined STEP tessellation"
                caption = f"{caption} ({qualifier})"
            self.figures[path] = number, caption
        return self.figures[path][0]

    def linked_text(self, node, context):
        attribute = "src" if node.type == "image" else "href"
        target = urlsplit(node.attrs[attribute])
        label = text_content(node)
        if not target.scheme and not target.netloc and Path(target.path).suffix.lower() in IMAGE_FORMATS:
            number = self.figure(target, label, context)
            return f'<a href="#figure-{number}" underline="1">{escape(label)} (Figure {number})</a>'
        href = node.attrs[attribute]
        if not target.scheme and not target.netloc and target.path:
            path = self.source.parent / unquote(target.path)
            href = quote(Path(os.path.relpath(path, self.output.parent)).as_posix(), safe="/")
        return f'<a href="{escape(href, quote=True)}" underline="1">{escape(label)}</a>'

    def inline(self, node, context=""):
        kind = node.type
        if kind in {"text", "code_inline"}:
            return escape(node.content.translate(DASHES))
        if kind in {"softbreak", "hardbreak"}:
            return "<br/>" if kind == "hardbreak" else " "
        if kind in {"link", "image"}:
            return self.linked_text(node, context)
        if kind == "inline" and node.children and node.children[0].type == "text":
            context = node.children[0].content.rstrip(" ·–—-")
        markup = "".join(self.inline(child, context) for child in node.children)
        if kind in {"strong", "em"}:
            tag = "b" if kind == "strong" else "i"
            return f"<{tag}>{markup}</{tag}>"
        return markup

    def table(self, node, *, compact=False):
        rows = [row for group in node.children for row in group.children]
        if len(rows) < 2:
            return []
        cells = [[text_content(cell) for cell in row.children] for row in rows]
        minimums, preferred = [], []
        for header, *data in zip(*cells):
            header_words = [pdfmetrics.stringWidth(word, "ReportSans-Bold", 7.5) for word in header.split()]
            data_words = [pdfmetrics.stringWidth(word, BODY_FONT, 7.5) for value in data for word in value.split()]
            minimum = max(27, min(156, max([0, *header_words, *data_words]) + 11))
            natural = max(pdfmetrics.stringWidth(value, BODY_FONT, 7.5) for value in data)
            minimums.append(minimum)
            preferred.append(max(minimum, min(160, natural + 11),
                                 0.72 * pdfmetrics.stringWidth(header, "ReportSans-Bold", 7.5) + 11))
        extra = WIDTH - sum(minimums)
        if extra < 0:
            columns = [WIDTH * value / sum(minimums) for value in minimums]
        else:
            stretch = [max(5, value - minimum) for value, minimum in zip(preferred, minimums)]
            columns = [minimum + extra * weight / sum(stretch) for minimum, weight in zip(minimums, stretch)]
        summary = cells[0] == ["Field", "Value"]
        if summary:
            columns = [WIDTH * 0.30, WIDTH * 0.70]
        vertical_padding = 4 if summary or compact else 6
        rows = [[Paragraph(self.inline(cell), self.styles[
            "header" if index == 0 else "numeric" if cell.attrs.get("style") == "text-align:right" else "cell"
        ]) for cell in row.children] for index, row in enumerate(rows)]
        table = Table(rows, colWidths=columns, repeatRows=1, hAlign="LEFT")
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.black),
            ("LINEBELOW", (0, 1), (-1, -1), 0.25, colors.black),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), vertical_padding),
            ("BOTTOMPADDING", (0, 0), (-1, -1), vertical_padding),
        ]))
        return [table, Spacer(1, 9)]

    def blocks(self, nodes, *, compact=False):
        flowables = []
        for index, node in enumerate(nodes):
            if node.type == "paragraph":
                paragraph = Paragraph(self.inline(node), self.styles["body"])
                if index + 1 < len(nodes) and nodes[index + 1].type == "table":
                    paragraph.keepWithNext = True
                flowables.append(paragraph)
            elif node.type == "table":
                flowables.extend(self.table(node, compact=compact))
            elif node.type in {"bullet_list", "ordered_list"}:
                items = [ListItem(self.blocks(item.children)) for item in node.children]
                flowables.append(ListFlowable(
                    items, bulletType="bullet" if node.type == "bullet_list" else "1",
                    bulletFontName=BODY_FONT, bulletFontSize=7, leftIndent=13, spaceAfter=5,
                ))
        return flowables

    def source_blocks(self, nodes):
        flowables, inline_links = [], []

        def flush_links():
            if inline_links:
                flowables.append(Paragraph(" &nbsp;·&nbsp; ".join(inline_links), self.styles["body"]))
                inline_links.clear()

        for node in nodes:
            if (node.type == "paragraph" and len(node.children) == 1 and node.children[0].type == "inline"
                    and len(node.children[0].children) == 1 and node.children[0].children[0].type == "link"):
                inline_links.append(self.inline(node))
            else:
                flush_links()
                flowables.extend(self.blocks([node]))
        flush_links()
        return flowables

    def figure_parts(self, asset, number, caption, available, *, crop=False):
        source = asset if isinstance(asset, BytesIO) else str(asset)
        if crop:
            # Fit the visible axes and outlines into the layout without the plot's padded margins.
            with RasterImage.open(asset) as raster:
                rgba = raster.convert("RGBA")
                white = RasterImage.new("RGB", raster.size, "white")
                white.paste(rgba, mask=rgba.getchannel("A"))
                difference = ImageChops.difference(white, RasterImage.new("RGB", raster.size, "white"))
                box = difference.getbbox()
                if box:
                    left, top, right, bottom = box
                    box = (max(0, left - 10), max(0, top - 10), min(right + 10, raster.width),
                           min(bottom + 10, raster.height))
                    source = BytesIO()
                    white.crop(box).save(source, format="PNG")
                    source.seek(0)
        width, height = ImageReader(source).getSize()
        scale = min(available / width, (285 if crop else 405) / height)
        picture = Image(source, width=width * scale, height=height * scale, hAlign="CENTER")
        label = Paragraph(
            f'<a name="figure-{number}"/><b>Figure {number}</b>. {escape(caption)}', self.styles["caption"],
        )
        return [picture, label]

    def figure_blocks(self, figures):
        result = []
        for overlays, group in groupby(figures, key=lambda item: (
            isinstance(item[0], Path) and item[0].name == "planform_fit.png"
        )):
            records = list(group)
            if overlays and len(records) > 1:
                for start in range(0, len(records), 3):
                    row = records[start:start + 3]
                    column = WIDTH / len(row)
                    cells = [self.figure_parts(path, *details, column - 16, crop=True) for path, details in row]
                    grid = Table([cells], colWidths=[column] * len(cells),
                                 style=[("VALIGN", (0, 0), (-1, -1), "TOP")])
                    result.extend([grid, Spacer(1, 14)])
            else:
                for path, details in records:
                    picture, label = self.figure_parts(path, *details, WIDTH)
                    picture.keepWithNext = True
                    result.extend([picture, label, Spacer(1, 14)])
        return result

    def story(self, sections, markdown):
        story = []
        appendix = False
        for section in sections:
            if section.level == "h2":
                appendix = section.title == "Appendix"
            first_figure = len(self.figures)
            chart = chart_for_section(section, self.source.parent)
            if chart:
                image, caption = chart
                self.figures[image] = first_figure + 1, caption
            explanations, tables, sources = [], [], []
            for node in section.nodes:
                if node.type == "table":
                    tables.append(node)
                elif section.level != "h1" and any(local_targets(node)):
                    sources.append(node)
                else:
                    explanations.append(node)
            if len(section.data) > 1:
                lines = ["| " + " | ".join(str(cell).replace("|", "\\|") for cell in row) + " |"
                         for row in section.data]
                lines.insert(1, "| --- |" + " ---: |" * (len(section.data[0]) - 1))
                tables.extend(SyntaxTreeNode(markdown.parse("\n".join(lines))).children)

            notes = self.blocks(explanations)
            notes.extend(Paragraph(escape(text.translate(DASHES)), self.styles["body"])
                         for text in section.explanation)
            if appendix and tables and notes:
                notes[-1].keepWithNext = True
            data = self.blocks(tables, compact=appendix) + self.source_blocks(sources)
            figures = self.figure_blocks(list(self.figures.items())[first_figure:])
            parts = []
            if section.title:
                title = section.title.translate(DASHES)
                if appendix and section.level in ("h3", "h4"):
                    style = self.styles["subsection"]
                else:
                    style = self.styles["title" if section.level == "h1" else "section"]
                if section.level == "h1":
                    width = pdfmetrics.stringWidth(title, style.fontName, style.fontSize)
                    if width > WIDTH:
                        size = max(17, style.fontSize * WIDTH / width)
                        style = ParagraphStyle("FitTitle", parent=style, fontSize=size, leading=1.2 * size)
                parts.append(Paragraph(escape(title), style))
            table_first = section.level == "h1" and section.nodes and section.nodes[0].type == "table"
            if table_first:
                parts.extend(data)
            parts.extend(notes)
            parts.extend(figures)
            if figures and (tables or any(target.suffix.lower() == ".csv"
                                          for node in sources for target in local_targets(node))):
                parts.append(Paragraph("Data", self.styles["subsection"]))
            if not table_first:
                parts.extend(data)
            if appendix:
                story.extend(parts)
            elif parts:
                # Keep compact chart-and-data sections together, while allowing larger sections to split.
                story.append(KeepTogether(parts))
        return story


def canvas_with_attachments(attachments, *args, **kwargs):
    canvas = Canvas(*args, **kwargs)
    document = canvas._doc
    entries = []
    for filename, path in sorted(attachments.items()):
        content = path.read_bytes()
        name = pdfdoc.PDFString(filename)
        stream = document.Reference(pdfdoc.PDFStream(
            pdfdoc.PDFDictionary({"Type": pdfdoc.PDFName("EmbeddedFile"),
                                  "Params": pdfdoc.PDFDictionary({"Size": len(content)})}),
            content=content, filters=[pdfdoc.PDFZCompress],
        ))
        spec = document.Reference(pdfdoc.PDFDictionary({
            "Type": pdfdoc.PDFName("Filespec"), "F": name, "UF": name,
            "EF": pdfdoc.PDFDictionary({"F": stream, "UF": stream}),
        }))
        entries.extend((name, spec))
    document.Catalog.Names = pdfdoc.PDFDictionary({
        "EmbeddedFiles": pdfdoc.PDFDictionary({"Names": pdfdoc.PDFArray(entries)}),
    })
    return canvas


def render_pdf(source: Path, output: Path, *, attachments=None):
    layout = ReportLayout(source.resolve(), output.resolve())
    markdown = MarkdownIt("commonmark").enable("table")
    tree = SyntaxTreeNode(markdown.parse(source.read_text(encoding="utf-8")))
    sections = organize_sections(tree.children)
    story = layout.story(sections, markdown)
    title = next((section.title for section in sections if section.level == "h1"), "Aerodynamic analysis report")
    with BytesIO() as buffer:
        doc = SimpleDocTemplate(
            buffer, pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN, topMargin=50, bottomMargin=46,
            title=title,
        )
        canvasmaker = partial(canvas_with_attachments, attachments) if attachments else Canvas
        doc.build(story, onFirstPage=page_marks, onLaterPages=page_marks, canvasmaker=canvasmaker)
        with output.open("xb") as destination:
            destination.write(buffer.getbuffer())


def main():
    parser = argparse.ArgumentParser(description="Embed figures and convert existing report Markdown to PDF.")
    parser.add_argument("reports", type=Path, nargs="+")
    for report in parser.parse_args().reports:
        pdf = report.with_suffix(".pdf")
        render_pdf(report, pdf)
        print(pdf.resolve())


if __name__ == "__main__":
    main()
