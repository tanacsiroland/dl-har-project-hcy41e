"""Build docs/dokumentacio.docx from tools/report_source/dokumentacio.md with pandoc.

Run from the project root:  python tools/build_docs.py
Needs the packages in tools/requirements.txt (pypandoc_binary ships its own pandoc).
"""

import subprocess
import tempfile
from pathlib import Path

import pypandoc
from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Emu, Pt, RGBColor
from docx.text.paragraph import Paragraph

ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = ROOT / "tools" / "report_source"
DOCS_DIR = ROOT / "docs"
SOURCE = REPORT_DIR / "dokumentacio.md"
TARGET = DOCS_DIR / "dokumentacio.docx"
FONT = "Times New Roman"
BLACK = RGBColor(0, 0, 0)
LATER_TBLPR_TAGS = {
    qn(f"w:{name}")
    for name in ("shd", "tblLayout", "tblCellMar", "tblLook", "tblCaption", "tblDescription")
}
FONT_ATTRS = tuple(qn(attr) for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"))
THEME_ATTRS = tuple(
    qn(attr) for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme")
)


def _force_rfonts(rfonts) -> None:
    for attr in FONT_ATTRS:
        rfonts.set(attr, FONT)
    for attr in THEME_ATTRS:
        rfonts.attrib.pop(attr, None)


def enforce_single_font(doc) -> None:
    """Replace every style- and run-level font reference with Times New Roman."""
    for rfonts in doc.styles._element.xpath(".//w:rFonts"):
        _force_rfonts(rfonts)
    for style_el in doc.styles._element.xpath(".//w:style"):
        sid = style_el.get(qn("w:styleId")) or ""
        if sid == "VerbatimChar" or sid.endswith("Tok") or sid == "SourceCode":
            rpr = style_el.find(qn("w:rPr"))
            if rpr is not None:
                for tag in ("w:sz", "w:szCs", "w:color", "w:b", "w:i"):
                    for child in list(rpr.findall(qn(tag))):
                        rpr.remove(child)
    for rpr in doc.element.body.xpath(".//w:r/w:rPr"):
        for rfonts in list(rpr.findall(qn("w:rFonts"))):
            rpr.remove(rfonts)
        p = rpr.getparent().getparent()
        if p is not None and p.tag == qn("w:p"):
            for child in list(rpr.findall(qn("w:sz"))) + list(rpr.findall(qn("w:szCs"))):
                rpr.remove(child)


def set_style(doc, name, size, bold=False, italic=False, before=0, after=6, align=None):
    style = doc.styles[name]
    style.font.name = FONT
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.italic = italic
    style.font.color.rgb = BLACK
    # East Asian and complex-script font slots would otherwise keep the theme font.
    _force_rfonts(style.element.get_or_add_rPr().get_or_add_rFonts())
    fmt = style.paragraph_format
    fmt.space_before = Pt(before)
    fmt.space_after = Pt(after)
    if align is not None:
        fmt.alignment = align


def add_page_number(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    run = OxmlElement("w:r")
    text = OxmlElement("w:t")
    text.text = "1"
    run.append(text)
    field.append(run)
    paragraph._p.append(field)


def make_reference_docx(path: Path) -> None:
    """Start from pandoc's default reference document and set fonts, sizes and margins."""
    default = subprocess.run(
        [pypandoc.get_pandoc_path(), "--print-default-data-file", "reference.docx"],
        check=True,
        capture_output=True,
    ).stdout
    path.write_bytes(default)
    doc = Document(str(path))
    enforce_single_font(doc)

    set_style(doc, "Normal", 12)
    for name in ("Body Text", "First Paragraph", "Compact"):
        set_style(doc, name, 12, after=5, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
        doc.styles[name].paragraph_format.line_spacing = 1.15
    set_style(doc, "Title", 20, bold=True, before=120, after=12, align=WD_ALIGN_PARAGRAPH.CENTER)
    set_style(doc, "Subtitle", 14, after=36, align=WD_ALIGN_PARAGRAPH.CENTER)
    set_style(doc, "Author", 12, after=6, align=WD_ALIGN_PARAGRAPH.CENTER)
    set_style(doc, "Heading 1", 14, bold=True, before=18, after=6)
    set_style(doc, "Heading 2", 12, bold=True, before=12, after=4)
    set_style(doc, "Image Caption", 11, italic=True, after=10, align=WD_ALIGN_PARAGRAPH.CENTER)
    set_style(doc, "Table Caption", 11, italic=True, before=6, after=4)
    table_text = doc.styles.add_style("Table Text", WD_STYLE_TYPE.PARAGRAPH)
    table_text.base_style = doc.styles["Compact"]
    set_style(doc, "Table Text", 9.5, after=0, align=WD_ALIGN_PARAGRAPH.LEFT)
    table_text.paragraph_format.line_spacing = 1.05

    section = doc.sections[0]
    section.page_width, section.page_height = Cm(21.0), Cm(29.7)
    for side in ("left_margin", "right_margin"):
        setattr(section, side, Cm(2.5))
    for side in ("top_margin", "bottom_margin"):
        setattr(section, side, Cm(2.1))
    section.header_distance, section.footer_distance, section.gutter = Cm(1.25), Cm(1.25), Cm(0)
    section.different_first_page_header_footer = True  # no page number on the title page
    footer = section.footer
    footer.is_linked_to_previous = False
    add_page_number(footer.paragraphs[0])
    doc.save(str(path))


def _set_cell_margins(cell, top: int = 40, bottom: int = 40, left: int = 85, right: int = 85) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    for old in list(tc_pr.findall(qn("w:tcMar"))):
        tc_pr.remove(old)
    tc_mar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tc_mar.append(node)
    tc_pr.append(tc_mar)


def _compute_col_widths(rows: list[list[str]], avail_dxa: int) -> list[int]:
    """Allocate proportional dxa widths based on word lengths and cell text lengths."""
    ncols = len(rows[0])
    mins = []
    weights = []
    for c in range(ncols):
        hdr = rows[0][c]
        body = [r[c] for r in rows[1:]] or [hdr]
        max_word = max((len(w) for cell in [hdr, *body] for w in cell.split()), default=3)
        max_body = max((len(t) for t in body), default=4)
        min_dxa = max(850, min(max_word * 105 + 220, int(avail_dxa * 0.40)))
        desired = max(float(max_word), 0.78 * min(max_body, 40) + 0.22 * min(len(hdr), 24))
        mins.append(min_dxa)
        weights.append(desired)

    min_sum = sum(mins)
    if min_sum >= avail_dxa:
        scale = avail_dxa / min_sum
        widths = [int(m * scale) for m in mins]
        widths[0] += avail_dxa - sum(widths)
        return widths

    extra = avail_dxa - min_sum
    w_sum = sum(weights) or 1.0
    widths = [m + int(extra * (w / w_sum)) for m, w in zip(mins, weights, strict=True)]
    widths[0] += avail_dxa - sum(widths)
    return widths


def format_tables(doc) -> None:
    """Standard Word Table Grid layout: full 0.5pt black grid, measured column widths."""
    section = doc.sections[0]
    avail_dxa = int(
        round(Emu(section.page_width - section.left_margin - section.right_margin).twips)
    )

    for table in doc.tables:
        following = table._tbl.getnext()
        if following is not None and following.tag == qn("w:p"):
            Paragraph(following, table._parent).paragraph_format.space_before = Pt(8)

        tr_list = list(table._tbl.findall(qn("w:tr")))
        if not tr_list:
            continue
        col_counts = [len(tr.findall(qn("w:tc"))) for tr in tr_list]
        ncols = col_counts[0]
        if all(cnt == ncols for cnt in col_counts):
            for tc in table._tbl.xpath(".//w:tc"):
                tc_pr = tc.find(qn("w:tcPr"))
                if tc_pr is not None:
                    for gs in list(tc_pr.findall(qn("w:gridSpan"))):
                        tc_pr.remove(gs)

        raw_rows = [
            [
                "".join(t.text or "" for t in tc.xpath(".//w:t")).strip()
                for tc in tr.findall(qn("w:tc"))[:ncols]
            ]
            for tr in tr_list
        ]
        col_widths = _compute_col_widths(raw_rows, avail_dxa)

        tbl_pr = table._tbl.tblPr
        for tag in ("w:tblW", "w:tblLayout", "w:tblBorders"):
            for old in list(tbl_pr.findall(qn(tag))):
                tbl_pr.remove(old)

        tbl_w = OxmlElement("w:tblW")
        tbl_w.set(qn("w:w"), str(avail_dxa))
        tbl_w.set(qn("w:type"), "dxa")
        tbl_pr.append(tbl_w)

        tbl_grid = table._tbl.find(qn("w:tblGrid"))
        if tbl_grid is not None:
            for gc in list(tbl_grid.findall(qn("w:gridCol"))):
                tbl_grid.remove(gc)
            for width_dxa in col_widths:
                gc = OxmlElement("w:gridCol")
                gc.set(qn("w:w"), str(width_dxa))
                tbl_grid.append(gc)

        last_row = len(table.rows) - 1
        for row_index, row in enumerate(table.rows):
            tr_pr = row._tr.get_or_add_trPr()
            for tag in ("w:cantSplit", "w:tblHeader"):
                for old in list(tr_pr.findall(qn(tag))):
                    tr_pr.remove(old)
            tr_pr.append(OxmlElement("w:cantSplit"))
            if row_index == 0:
                tr_pr.append(OxmlElement("w:tblHeader"))

            for col_index, cell in enumerate(row.cells):
                tc_pr = cell._tc.get_or_add_tcPr()
                for tag in ("w:shd", "w:tcW", "w:vAlign"):
                    for old in list(tc_pr.findall(qn(tag))):
                        tc_pr.remove(old)
                tc_w = OxmlElement("w:tcW")
                tc_w.set(qn("w:w"), str(col_widths[min(col_index, ncols - 1)]))
                tc_w.set(qn("w:type"), "dxa")
                tc_pr.append(tc_w)

                v_align = OxmlElement("w:vAlign")
                v_align.set(qn("w:val"), "center")
                tc_pr.append(v_align)

                _set_cell_margins(cell)

                for paragraph in cell.paragraphs:
                    saved_align = paragraph.alignment
                    paragraph.style = doc.styles["Table Text"]
                    paragraph.alignment = (
                        WD_ALIGN_PARAGRAPH.LEFT
                        if row_index == 0
                        else (saved_align if saved_align is not None else WD_ALIGN_PARAGRAPH.LEFT)
                    )
                    paragraph.paragraph_format.keep_with_next = row_index < last_row
                    if row_index == 0:
                        for run in paragraph.runs:
                            run.bold = True

        borders = OxmlElement("w:tblBorders")
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            element = OxmlElement(f"w:{edge}")
            element.set(qn("w:val"), "single")
            element.set(qn("w:sz"), "4")
            element.set(qn("w:color"), "000000")
            borders.append(element)

        later = [child for child in tbl_pr if child.tag in LATER_TBLPR_TAGS]
        if later:
            later[0].addprevious(borders)
        else:
            tbl_pr.append(borders)

        tbl_layout = OxmlElement("w:tblLayout")
        tbl_layout.set(qn("w:type"), "fixed")
        later = [child for child in tbl_pr if child.tag in LATER_TBLPR_TAGS]
        if later:
            later[0].addprevious(tbl_layout)
        else:
            tbl_pr.append(tbl_layout)


def format_references(doc) -> None:
    """Hanging indent for the IEEE-style "[n] ..." entries after the last heading."""
    in_references = False
    for paragraph in doc.paragraphs:
        if paragraph.style.name.startswith("Heading"):
            in_references = paragraph.text.endswith("Irodalomjegyzék")
        elif in_references and paragraph.text.startswith("["):
            paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
            paragraph.paragraph_format.left_indent = Cm(0.9)
            paragraph.paragraph_format.first_line_indent = Cm(-0.9)


def main() -> int:
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        reference = Path(tmp) / "reference.docx"
        make_reference_docx(reference)
        pypandoc.convert_file(
            str(SOURCE),
            "docx",
            outputfile=str(TARGET),
            extra_args=[
                "--columns=200",
                f"--reference-doc={reference}",
                f"--resource-path={REPORT_DIR}",
            ],
        )
    doc = Document(str(TARGET))
    format_tables(doc)
    format_references(doc)
    enforce_single_font(doc)
    doc.save(str(TARGET))
    print(f"Saved {TARGET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
