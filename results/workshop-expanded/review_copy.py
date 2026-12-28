"""Export this manuscript to a single-column Word copy for editing and review."""

import csv
import io
import re
import subprocess
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
src = (ROOT / "paper.typ").read_text("utf8")
doc = Document()
doc.core_properties.author = ""
doc.core_properties.title = "When “Yeah” Starts a Longer Turn"
doc.core_properties.comments = ""
sec = doc.sections[0]
sec.page_width, sec.page_height = Mm(210), Mm(297)
sec.left_margin = sec.right_margin = Mm(20)
sec.top_margin = Mm(18)
sec.bottom_margin = Mm(19)
sec.footer_distance = Mm(9)
c = RGBColor.from_string
for key, size, shade, bold in [
    ("Normal", 12, "132839", False),
    ("Title", 23, "132839", True),
    ("Heading 1", 16, "00675F", True),
    ("Heading 2", 13, "132839", True),
    ("Caption", 10, "42596B", False),
]:
    st = doc.styles[key]
    st.font.name = "Times New Roman"
    st.font.size = Pt(size)
    st.font.color.rgb = c(shade)
    st.font.bold = bold
    st.font.italic = False
    el = st.element
    for el0 in el.xpath(".//w:rFonts"):
        for a in list(el0.attrib):
            if "theme" in a.lower():
                del el0.attrib[a]
    for border in el.xpath(".//w:pBdr"):
        border.getparent().remove(border)
    fmt = st.paragraph_format
    fmt.space_before = Pt(10 if key.startswith("Heading") else 0)
    fmt.space_after = Pt(6)
    fmt.line_spacing = 1.1
    fmt.keep_with_next = key.startswith("Heading") or key == "Title"
    fmt.widow_control = True


def node(name, **attrs):
    x = OxmlElement(name)
    for k, v in attrs.items():
        x.set(qn("w:" + k), str(v))
    return x


footer = sec.footer.paragraphs[0]
footer.alignment = Align.CENTER
footer.paragraph_format.space_after = Pt(0)
r = footer.add_run("Workshop manuscript     ")
r.font.size = Pt(9)
r.font.color.rgb = c("42596B")
footer._p.append(node("w:fldSimple", instr=" PAGE "))


def eq(p, s):
    if "parallel" not in s:
        for v in re.split(r"(_[ij])", s.replace("times", "×").replace("kappa", "κ")):
            if not v:
                continue
            run = p.add_run(v.removeprefix("_"))
            run.font.subscript = v.startswith("_")
            run.italic = len(s) <= 3 or s == "kappa"
        return

    def element(name, children):
        x = OxmlElement("m:" + name)
        for item in children:
            x.append(item)
        return x

    def word(t):
        z = OxmlElement("m:t")
        z.text = t
        return element("r", [z])

    def sub(x, i="i"):
        return element("sSub", [element("e", [word(x)]), element("sub", [word(i)])])

    if "parallel" in s:
        items = [
            sub("D"),
            word(" = "),
            element(
                "f",
                [
                    element(
                        "num",
                        [
                            word("KL("),
                            sub("p"),
                            word(" ‖ "),
                            sub("m"),
                            word(") + KL(q ‖ "),
                            sub("m"),
                            word(")"),
                        ],
                    ),
                    element("den", [word("2")]),
                ],
            ),
        ]
    p._p.append(element("oMath", items))


def inline(p, txt):
    txt = (
        re.sub(r'#cit\("[^"]+"\)\[([^]]+)\]', r"\1", txt).replace("#text(fill:accent)[", "").strip()
    )
    txt = txt.removesuffix("]").strip()
    for part in re.split(r"(\*[^*]+\*|\$[^$]+\$|_[A-Za-z][^_]*_)", txt):
        if not part:
            continue
        if part.startswith("$"):
            eq(p, part[1:-1])
        elif part.startswith("*"):
            p.add_run(part[1:-1]).bold = True
        elif part.startswith("_"):
            p.add_run(part[1:-1]).italic = True
        else:
            p.add_run(part)
    return p


def caption(label, txt):
    p = doc.add_paragraph(style="Caption")
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.keep_together = True
    p.add_run(label + " ").bold = True
    inline(p, txt)


def table(header, rows, widths, small=False):
    t = doc.add_table(rows=0, cols=len(widths))
    t.autofit = False
    for col, w in zip(t.columns, widths, strict=True):
        col.width = Mm(170 * w / sum(widths))
    for i, row in enumerate([header, *rows]):
        r = t.add_row()
        pr = r._tr.get_or_add_trPr()
        pr.append(node("w:cantSplit"))
        if not i:
            pr.append(node("w:tblHeader"))
        for j, (cl, txt, w) in enumerate(zip(r.cells, row, widths, strict=True)):
            cl.width = Mm(170 * w / sum(widths))
            color = "DCECE9" if i == 0 else ("F1F5F7" if i % 2 == 0 else "FFFFFF")
            cl._tc.get_or_add_tcPr().append(node("w:shd", fill=color))
            p = cl.paragraphs[0]
            p.alignment = (
                Align.LEFT if j == 0 or header[j] == "Canonical act codes" else Align.RIGHT
            )
            f = p.paragraph_format
            f.space_before = f.space_after = Pt(2.5 if small else 3)
            f.keep_with_next = not small or i == 0 or i == len(rows) - 1
            f.line_spacing = 1
            s = p.add_run(txt)
            s.bold = i == 0 or (
                small and j == 1 and row[0].startswith("C1-") and not row[0].endswith("P3")
            )
            s.font.size = Pt(9 if small else 10)
    return t


def data(file):
    with (ROOT / "data" / file).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def conditions(batch, title):
    doc.add_heading(title.replace("   ", " "), 2)
    omit = {
        (d["batch"], d["arch"] + "-" + d["prompt"]): d["per_call"]
        for d in data("act_checks.csv")
        if d["specification"] == "Backchannel"
    }
    rows = []
    for r in data("conditions.csv"):
        if r["model"] != batch:
            continue

        def n(k, places=3, record=r):
            return f"{float(record[k]):.{places}f}"

        v = omit.get((batch, r["condition"]))
        rows.append(
            [
                r["condition"],
                n("mean_jsd"),
                n("ci_low") + "–" + n("ci_high"),
                n("pooled_jsd"),
                "—" if v is None else f"{float(v):.3f}",
                n("mean_words_per_turn", 1),
                r["turns"],
                n("standalone_pct_all_turns", 2),
                n("turn_opener_pct_all_turns", 2),
                n("tagged_opener_pct_tags", 1),
            ]
        )
    table(
        [
            "Cell",
            "Mean",
            "95% interval",
            "Pool",
            "Omit",
            "Words",
            "Turns",
            "Solo %",
            "Start %",
            "Tag %",
        ],
        rows,
        [1.04, 0.88, 1.62, 0.87, 0.84, 0.92, 0.88, 0.9, 1, 1],
        True,
    )


def reference(m):
    who, url, title, where = m.groups()
    p = doc.add_paragraph()
    p.paragraph_format.keep_together = True
    p.paragraph_format.left_indent = Pt(13)
    p.paragraph_format.first_line_indent = Pt(-13)
    p.add_run(who + " ")
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), p.part.relate_to(url, RT.HYPERLINK, is_external=True))
    r = p.add_run(title)
    r.font.color.rgb = c("00675F")
    link.append(r._r)
    p._p.append(link)
    p.add_run(" ")
    inline(p, where)


def diagram(name, num, txt):
    path = ROOT / "figures" / f"{name}.pdf"
    try:
        import pymupdf
    except ImportError:
        import shutil

        cmd = shutil.which("pdftoppm") or str(
            Path.home()
            / ".cache/codex-runtimes/codex-primary-runtime/dependencies/native/poppler/Library/bin/pdftoppm.exe"
        )
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "chart"
            subprocess.run(
                [cmd, "-png", "-singlefile", "-r", "300", str(path), str(out)], check=True
            )
            b = out.with_suffix(".png").read_bytes()
    else:
        with pymupdf.open(path) as pdf:
            b = pdf[0].get_pixmap(dpi=300).tobytes("png")
    p = doc.add_paragraph()
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_after = Pt(1)
    pic = p.add_run().add_picture(io.BytesIO(b), width=Mm(169))
    pic._inline.docPr.set("descr", txt)
    caption("Figure " + num + ".", txt)


for title, size in [
    ("When “Yeah” Starts a Longer Turn", 23),
    ("Dialogue acts and listener feedback in simulated telephone calls", 15),
    ("Anonymous workshop draft", 10),
]:
    p = doc.add_paragraph(style="Title" if size == 23 else "Normal")
    p.alignment = Align.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run(title).font.size = Pt(size)

source = src[src.index("*Abstract.*") :]
source = re.sub(r"#let source\(.*?(?=\n#source\()", "", source, flags=re.S)
source = re.sub(r"#let cells=.*?(?=\n#cap\(\"Reading)", "", source, flags=re.S)
source = re.sub(r'\],\s*\n"https://', '],"https://', source)
lines = iter(source.splitlines())
for line in lines:
    line = line.strip()
    if line.startswith("#source("):
        reference(re.fullmatch(r'#source\(\[(.*?)\],"(.*?)",\[(.*?)\],\[(.*?)\]\) <.*>', line))
    elif line.startswith("#page-title["):
        title = line[12:-1].strip()
        p = doc.add_heading(title.replace("   ", "  "), 1)
        if title.startswith(("References", "A  ", "B  ", "C  ")):
            p.paragraph_format.page_break_before = True
    elif line.startswith("="):
        doc.add_heading(line.lstrip("= ").replace("   ", "  "), 2 if line.startswith("==") else 1)
    elif line.startswith("#chart"):
        diagram(*re.fullmatch(r'#chart\("(.*?)",(\d+)\)\[(.*)\]', line).groups())
    elif line.startswith("#cap("):
        caption(*re.fullmatch(r'#cap\("(.*?)"\)\[(.*)\]', line).groups())
    elif line.startswith("#blocktable("):
        conditions(*re.findall(r'"([^"]+)"', line))
    elif line.startswith("#tab(("):
        widths = [float(x) for x in re.findall(r"([\d.]+)fr", line)]
        rows = []
        while True:
            val = next(lines)
            rows.append(
                [
                    re.sub(r'#raw\("([^"]+)"\)', r"\1", x.strip("*"))
                    for x in re.findall(r"\[([^]]+)\]", val)
                ]
            )
            if "])" in val:
                break
        if rows[0][0] == "Design":
            widths = [0.7, 0.85, 0.8, 2.15, 2.12, 1.12]
        table(rows[0], rows[1:], widths)
    elif "parallel" in line:
        p = doc.add_paragraph()
        p.alignment = Align.CENTER
        eq(p, "parallel")
    elif line.startswith(("#text(fill:accent)", "#cit(")) or (line and line[0] not in "#],)"):
        if not line:
            continue
        p = inline(doc.add_paragraph(), line)
        if line.startswith(("*OLMo*", "#text(fill:accent)")):
            p.paragraph_format.left_indent = Pt(16)
            p.paragraph_format.keep_with_next = True
        if line.startswith("*Conclusion.*"):
            p.paragraph_format.keep_together = True
appendix = False
for p in doc.paragraphs:
    if p.style.name.startswith("Heading"):
        p.paragraph_format.keep_with_next = True
    if p.style.name == "Heading 1":
        appendix = p.text.startswith(("A  ", "B  "))
    if appendix:
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1
        if p.style.name.startswith("Heading"):
            p.paragraph_format.space_before = Pt(4)
        if p.style.name == "Normal":
            for run in p.runs:
                run.font.size = Pt(11)
for t in doc.tables[5:7]:
    for row in t.rows:
        for cell in row.cells:
            pf = cell.paragraphs[0].paragraph_format
            pf.space_before = pf.space_after = Pt(1.5)
assert len(doc.tables) == 11 and len(doc.inline_shapes) == 4
assert not [p.text for p in doc.paragraphs if "#" in p.text or "$" in p.text]
doc.save(ROOT / "manuscript.docx")
