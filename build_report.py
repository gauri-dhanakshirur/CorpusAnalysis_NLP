#!/usr/bin/env python3
"""Build the Word version of the Kannada corpus analysis report."""
from pathlib import Path
import csv
import copy
import hashlib
import re
import tempfile
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "Kannada_Corpus_Analysis_Report.docx"

def shade(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)

def set_cell_margins(cell, top=90, start=100, bottom=90, end=100):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for m, v in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{m}"))
        if node is None:
            node = OxmlElement(f"w:{m}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(v)); node.set(qn("w:type"), "dxa")

def set_repeat_table_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)

def prevent_row_split(row):
    tr_pr = row._tr.get_or_add_trPr()
    cant_split = OxmlElement("w:cantSplit")
    tr_pr.append(cant_split)

def font_run(run, size=None, bold=None, color=None, italic=None):
    has_kannada = any("\u0c80" <= c <= "\u0cff" for c in run.text)
    font_name = "Kannada MN" if has_kannada else "Times New Roman"
    run.font.name = font_name
    if size: run.font.size = Pt(size)
    if bold is not None: run.bold = bold
    if color: run.font.color.rgb = RGBColor.from_string(color)
    if italic is not None: run.italic = italic
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.rFonts
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts"); rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), font_name)
    rfonts.set(qn("w:hAnsi"), font_name)
    rfonts.set(qn("w:eastAsia"), font_name)
    rfonts.set(qn("w:cs"), font_name)
    lang = rpr.find(qn("w:lang"))
    if lang is None:
        lang = OxmlElement("w:lang"); rpr.append(lang)
    lang.set(qn("w:val"), "kn-IN")
    return run

def add_hyperlink(paragraph, text, url):
    rel_id = paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), rel_id)
    run = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    rfonts = OxmlElement("w:rFonts")
    rfonts.set(qn("w:ascii"), "Times New Roman")
    rfonts.set(qn("w:hAnsi"), "Times New Roman")
    rfonts.set(qn("w:eastAsia"), "Noto Sans Kannada")
    rpr.append(rfonts)
    color = OxmlElement("w:color"); color.set(qn("w:val"), "0563C1"); rpr.append(color)
    underline = OxmlElement("w:u"); underline.set(qn("w:val"), "single"); rpr.append(underline)
    run.append(rpr)
    t = OxmlElement("w:t"); t.text = text; run.append(t)
    hyperlink.append(run); paragraph._p.append(hyperlink)

def add_page_number(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = paragraph.add_run("Page "); font_run(r, 9, color="666666")
    fld = OxmlElement("w:fldSimple"); fld.set(qn("w:instr"), "PAGE")
    paragraph._p.append(fld)

def rasterize_kannada_runs(doc, assets_dir):
    """Embed visible Kannada glyphs as small PNGs for consistent PDF rendering.

    Unicode remains in the alt text of each inline image. This works around
    LibreOffice's failure to pick up the system Kannada font in this runtime.
    """
    font_path = "/System/Library/Fonts/NotoSansKannada.ttc"
    paragraphs = list(doc.paragraphs)
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                paragraphs.extend(cell.paragraphs)
    for p in paragraphs:
        for original in list(p.runs):
            text = original.text
            if not any("\u0c80" <= c <= "\u0cff" for c in text):
                continue
            size_pt = original.font.size.pt if original.font.size else 11
            rgb = original.font.color.rgb
            color = tuple(bytes.fromhex(str(rgb))) if rgb else (0, 0, 0)
            rpr = copy.deepcopy(original._r.rPr) if original._r.rPr is not None else None
            pieces = re.split(r"([\u0c80-\u0cff]+)", text)
            parent = original._r.getparent()
            index = parent.index(original._r)
            parent.remove(original._r)
            for piece in pieces:
                if not piece:
                    continue
                new_run = p.add_run()
                if rpr is not None:
                    new_run._r.insert(0, copy.deepcopy(rpr))
                if any("\u0c80" <= c <= "\u0cff" for c in piece):
                    px = max(24, round(size_pt * 2.5))
                    font = ImageFont.truetype(font_path, px)
                    bbox = font.getbbox(piece)
                    pad = 4
                    image = Image.new("RGBA", (bbox[2]-bbox[0]+pad*2, bbox[3]-bbox[1]+pad*2), (255,255,255,0))
                    draw = ImageDraw.Draw(image)
                    draw.text((pad-bbox[0], pad-bbox[1]), piece, font=font, fill=(*color,255))
                    key = hashlib.sha1(f"{piece}:{px}:{color}".encode("utf-8")).hexdigest()
                    path = Path(assets_dir) / f"{key}.png"
                    if not path.exists(): image.save(path)
                    shape = new_run.add_picture(str(path), height=Pt(size_pt*1.15))
                    shape._inline.docPr.set("descr", piece)
                else:
                    new_run.text = piece
                parent.remove(new_run._r)
                parent.insert(index, new_run._r)
                index += 1

def add_table(doc, headers, rows, widths=None, numeric_cols=()):
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table.style = "Table Grid"
    header = table.rows[0]
    set_repeat_table_header(header); prevent_row_split(header)
    for i, label in enumerate(headers):
        cell = header.cells[i]; shade(cell, "234F73"); set_cell_margins(cell)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if i in numeric_cols else WD_ALIGN_PARAGRAPH.LEFT
        font_run(p.add_run(str(label)), 9.5, bold=True, color="FFFFFF")
    for ri, row in enumerate(rows):
        cells = table.add_row().cells
        prevent_row_split(table.rows[-1])
        for i, value in enumerate(row):
            cell = cells[i]; set_cell_margins(cell)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if ri % 2: shade(cell, "F1F5F8")
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if i in numeric_cols else WD_ALIGN_PARAGRAPH.LEFT
            font_run(p.add_run(str(value)), 9.5)
    if widths:
        for row in table.rows:
            for i, width in enumerate(widths):
                row.cells[i].width = Inches(width)
    doc.add_paragraph().paragraph_format.space_after = Pt(1)
    return table

def add_body(doc, text, bold_lead=None):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.08
    if bold_lead and text.startswith(bold_lead):
        font_run(p.add_run(bold_lead), 11, bold=True)
        font_run(p.add_run(text[len(bold_lead):]), 11)
    else:
        font_run(p.add_run(text), 11)
    return p

def add_heading(doc, text, level=1):
    p = doc.add_paragraph(style=f"Heading {level}")
    font_run(p.add_run(text), 15 if level == 1 else 12, bold=True, color="234F73")
    p.paragraph_format.keep_with_next = True
    return p

def main():
    summary = {}
    for line in (RESULTS / "summary.txt").read_text(encoding="utf-8").splitlines():
        if ": " in line:
            k, v = line.split(": ", 1); summary[k] = v
    with (RESULTS / "type_frequencies.tsv").open(encoding="utf-8", newline="") as f:
        freq_rows = list(csv.DictReader(f, delimiter="\t"))
    top = freq_rows[:10]
    with (RESULTS / "coverage.tsv").open(encoding="utf-8", newline="") as f:
        cov_rows = list(csv.DictReader(f, delimiter="\t"))

    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Inches(0.8); sec.bottom_margin = Inches(0.8)
    sec.left_margin = Inches(0.9); sec.right_margin = Inches(0.9)
    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Times New Roman"; normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(6); normal.paragraph_format.line_spacing = 1.08
    for sname, size in (("Title", 19), ("Heading 1", 15), ("Heading 2", 12)):
        st = styles[sname]; st.font.name = "Times New Roman"; st.font.size = Pt(size)
        st.font.color.rgb = RGBColor.from_string("234F73")
        st.paragraph_format.keep_with_next = True
    for border in styles["Title"].element.xpath("./w:pPr/w:pBdr/w:bottom"):
        border.set(qn("w:val"), "nil")
    add_page_number(sec.footer.paragraphs[0])

    p = doc.add_paragraph(style="Title")
    font_run(p.add_run("Kannada corpus analysis"), 19, bold=True, color="173B59")
    p.paragraph_format.space_after = Pt(3)
    p = doc.add_paragraph()
    font_run(p.add_run("Type-token, coverage, sentence-length, and word-length results"), 12, color="444444")
    p.paragraph_format.space_after = Pt(3)
    p = doc.add_paragraph()
    font_run(p.add_run("Analysis date: 4 December 2026    Language: Kannada (ಕನ್ನಡ)"), 10, color="666666")
    p.paragraph_format.space_after = Pt(12)

    add_heading(doc, "Summary")
    add_body(doc, "The current refined frequency table contains 15,868,929 Kannada-script word tokens and 1,325,096 distinct surface forms, giving a type-token ratio of 0.083503. The most frequent form, ಮತ್ತು (“and”), occurs 376,199 times (2.37%). The ranked vocabulary has a long tail: 531,650 types are needed for 95% token coverage and 1,166,407 types for 99%.")
    add_body(doc, "Data-quality status: these are provisional pipeline results, not a fully validated clean-corpus analysis. Inspection found residual MediaWiki infobox and table markup in the cleaned text. The existing plots are included as requested, but they predate category-link cleanup and are earlier-pass illustrations.", bold_lead="Data-quality status:")

    add_heading(doc, "Corpus and source")
    add_body(doc, "The corpus comes from Kannada Wikipedia mainspace articles. The archive downloaded on 4 December 2026 was 118,399,363 bytes; the HTTP response reported a last-modified date of 1 December 2026. The XML export is compressed as bzip2 and is not itself plain text. The extracted and cleaned products are UTF-8 Unicode text, as reported by the Unix file command.")
    p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(6)
    font_run(p.add_run("Source: "), 11)
    add_hyperlink(p, "Kannada Wikipedia dump index", "https://dumps.wikimedia.org/knwiki/")
    font_run(p.add_run(". Wikipedia text is licensed under "), 11)
    add_hyperlink(p, "CC BY-SA 4.0", "https://creativecommons.org/licenses/by-sa/4.0/")
    font_run(p.add_run("; attribution and share-alike terms apply to redistributed adapted text."), 11)

    add_heading(doc, "Cleaning and tokenization")
    add_body(doc, "The pipeline extracts non-redirect article revisions and attempts to remove references, links, category and file links, tables, templates, tags, formatting, and headings. A refined token must contain Kannada-script characters; punctuation-only and number-only forms are dropped. Mixed-script tokens containing Kannada may remain. Tokens are case-sensitive, and inflected forms count as separate types. No automatic spelling correction was applied, since proper names and valid inflections could be damaged.")
    add_body(doc, "The current plain-text file still contains constructs such as {{Infobox ...}} and pipe-delimited fields. This confirms that markup removal is incomplete. Counts can therefore include Kannada values pulled from metadata, plus names, fragments, and mixed-language items. This limitation affects the frequency and coverage results as well as sentence analysis.")

    add_heading(doc, "Type-token results")
    metrics = [
        ("Preliminary whitespace fields", "16,427,497"),
        ("Refined Kannada tokens", "15,868,929"),
        ("Unique surface types", "1,325,096"),
        ("Type-token ratio", "0.083503 (8.35%)"),
        ("Mean word length", "6.389 approximate code points"),
    ]
    add_table(doc, ["Measure", "Result"], metrics, widths=[3.9, 2.8])
    add_body(doc, "The top ten forms account for approximately 6.76% of all tokens. Frequent connective and grammatical forms lead the list, as expected in running text. The one-character form ನ ranks eighth; it may be a valid form or a segmentation fragment and should be checked in context.")
    top_data = [(r["rank"], r["type"], f'{int(r["frequency"]):,}', f'{float(r["percent_of_tokens"]):.3f}%') for r in top]
    add_table(doc, ["Rank", "Kannada form", "Frequency", "Token share"], top_data, widths=[0.65, 2.25, 1.65, 1.45], numeric_cols=(0,2,3))
    add_body(doc, "Inflected forms and compounds contribute distinct surface types. The large type inventory may also include rare names, domain vocabulary, and residual extraction noise. The full ranked frequency list is in results/type_frequencies.tsv.")

    p = add_heading(doc, "Coverage analysis")
    p.paragraph_format.page_break_before = True
    add_body(doc, "Coverage is the cumulative share of running tokens accounted for by types ordered from most to least frequent. The required type count is the first rank at which the requested threshold is reached.")
    cov_data = [(r["target_percent"]+"%", f'{int(r["types_required"]):,}', f'{int(r["tokens_covered"]):,}', f'{float(r["actual_percent"]):.3f}%') for r in cov_rows]
    add_table(doc, ["Target", "Types needed", "Tokens covered", "Actual coverage"], cov_data, widths=[1.1, 1.55, 2.0, 1.35], numeric_cols=(1,2,3))
    add_body(doc, "Twenty-six types cover about one tenth of the tokens, and 3,576 types cover half. The vocabulary tail is substantial: about 40.1% of observed types are needed for 95% coverage, and about 88.0% for 99%. This indicates a concentrated head and a long tail; residual markup may inflate the rare-type tail.")

    add_heading(doc, "Sentence segmentation and length")
    add_body(doc, "The intended splitter uses period, question mark, exclamation mark, Kannada danda (।), double danda (॥), and line breaks. It may split abbreviations or miss boundaries where punctuation is not followed by whitespace. The current sentence file contains 839,539 lines and 8,452,401 Kannada-script tokens, compared with 15,868,929 tokens in the ranked frequency table. These files do not represent the same complete token set, so no final mean or median sentence length is reported.")
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    shape = p.add_run().add_picture(str(RESULTS / "sentence_length.png"), width=Inches(6.3))
    shape._inline.docPr.set("descr", "Existing earlier-pass histogram of Kannada sentence length; clipped at the 99th percentile.")
    cap = doc.add_paragraph("Figure 1. Existing sentence-length plot. It predates category cleanup and is not aligned to the current sentence file.")
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER; cap.paragraph_format.keep_with_next = True
    font_run(cap.runs[0], 9, italic=True, color="555555")

    add_heading(doc, "Word length")
    add_body(doc, "The current frequency table gives a mean of 6.389 code points per token under the script’s approximate measure. The count excludes virama and combining marks in U+0300–U+036F, but Kannada vowel signs and other marks in the Kannada block are counted. It is not a grapheme-cluster, syllable, or morpheme count.")
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    shape = p.add_run().add_picture(str(RESULTS / "word_length.png"), width=Inches(6.3))
    shape._inline.docPr.set("descr", "Existing earlier-pass histogram of approximate Kannada word length; clipped at the 99th percentile.")
    cap = doc.add_paragraph("Figure 2. Existing word-length plot. It predates category cleanup and should be treated as an earlier-pass illustration.")
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER; cap.paragraph_format.keep_with_next = True
    font_run(cap.runs[0], 9, italic=True, color="555555")

    add_heading(doc, "Observations and limitations")
    observations = [
        ("Frequent forms cover many tokens. ", "The top 26 types reach 10% coverage; the most frequent type contributes 2.37%."),
        ("The vocabulary tail is large. ", "Nearly nine tenths of observed types are needed for 99% coverage. Inflection and compounding are plausible contributors, alongside names and extraction noise."),
        ("Markup removal is incomplete. ", "Residual infobox and table structures mean current type and coverage figures are provisional."),
        ("Sentence results are not reconciled. ", "The current sentence file accounts for about 53.3% of the frequency-table token total. Do not use its length metrics as final."),
        ("The plots are from an earlier pass. ", "They are included from results/ as requested, but do not represent the corrected frequency and coverage outputs exactly."),
    ]
    for lead, body in observations:
        p = doc.add_paragraph(style="List Bullet"); p.paragraph_format.space_after = Pt(4)
        font_run(p.add_run(lead), 11, bold=True); font_run(p.add_run(body), 11)
    add_body(doc, "For final linguistic conclusions, remove MediaWiki templates and tables robustly, regenerate the cleaned text, sentence lines, frequency and coverage tables, summary, and both plots together, then review the frequent forms, rare forms, zero-token lines, and longest sentence-like lines.")

    add_heading(doc, "Reproducibility files")
    files = [
        "data/raw/knwiki-latest-pages-articles.xml.bz2 — compressed source dump",
        "data/knwiki_raw_extracted.txt — extracted article revision text",
        "data/kannada_clean.txt — current UTF-8 cleaned-text output; residual markup remains",
        "data/sentences.txt — current sentence-like output; incomplete relative to the frequency table",
        "results/type_frequencies.tsv — ranked type frequency table",
        "results/coverage.tsv — cumulative coverage thresholds",
        "results/summary.txt — validated counts plus data-quality notes",
        "results/sentence_length.png and results/word_length.png — existing earlier-pass figures",
    ]
    for item in files:
        p = doc.add_paragraph(style="List Bullet"); p.paragraph_format.space_after = Pt(2)
        font_run(p.add_run(item), 9.5)

    asset_dir = Path(tempfile.mkdtemp(prefix="kannada_report_assets_", dir="/private/tmp"))
    rasterize_kannada_runs(doc, asset_dir)
    doc.core_properties.title = "Kannada Corpus Analysis"
    doc.core_properties.subject = "Type-token, coverage, sentence-length, and word-length analysis"
    doc.core_properties.author = ""
    doc.save(OUTPUT)
    print(OUTPUT)

if __name__ == "__main__": main()
