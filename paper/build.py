"""Build the paper as a Word file in IEEE conference style. Numbers come from the results files and the settings.

Run: python paper/build.py            (stops with a list if a result is still missing)
     python paper/build.py --draft    (marks what is missing in yellow)
"""
import json
import re
import sys
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH as ALIGN, WD_COLOR_INDEX, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, RGBColor

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from research_platform.config import Settings, quick_settings  # noqa: E402

RESULTS = HERE.parent / "evaluation" / "results"
SECTIONS = ["front", "sections_method", "sections_verification", "sections_comparison", "sections_end"]
NAMES = {"word overlap": "Word overlap", "embedding similarity": "Embedding similarity",
         "embedding + NLI (tuned)": "Embedding + NLI, tuned", "embedding + NLI (platform defaults)": "Embedding + NLI, defaults"}
FIGURES = {"fig.architecture": ("architecture.png", "The agents and the shared research graph. Dashed arrows run only in Deep mode."),
           "fig.graph": ("knowledge_graph.png", "The knowledge graph that the interface draws for one Deep report.")}
AUTHOR = ["Amy Maria Mathew", "[Department]", "[College or university]", "[City, country]", "[Email]", "[Co-authors and guide, if any]"]
GAP = "[To be added from the comparison results]"
ROMAN = ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
COLUMN = 88.0       # width of one text column in mm
WIDE = {"fig.graph": 135.0}      # figures set across both columns, and their width in mm


def table(caption: str, head: list[str], rows: list[list[str]], widths: list[float]) -> str:
    cells = lambda tag, row: "<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in row) + "</tr>"
    return (f"<table data-widths='{','.join(map(str, widths))}'><caption>{caption}</caption>{cells('th', head)}"
            f"{''.join(cells('td', r) for r in rows)}</table>")


def curly(text: str) -> str:
    return re.sub(r'"([^"]*)"', "\u201c\\1\u201d", text).replace("'", "\u2019")


def with_ci(value: float, ci: list[float]) -> str:
    value, low, high = (x + 1e-9 for x in (value, *ci))      # 0.725 is written as 0.73, as in the text
    return f"{value:.2f}<br/>[{low:.2f},\u00a0{high:.2f}]"


def values() -> dict[str, str]:
    s, q = Settings(), quick_settings(Settings())
    out = {"sim": f"{s.similarity_threshold:.2f}", "nli": f"{s.nli_threshold:.2f}", "support": f"{s.support_threshold:.2f}",
           "papers": s.papers_opened_for_tables, "quickpairs": q.max_pairs_per_subquestion, "deeppairs": s.max_pairs_per_subquestion, "quicktables": q.table_claims_per_subquestion, "deeptables": s.table_claims_per_subquestion}
    v = json.loads((RESULTS / "verification.json").read_text(encoding="utf-8"))
    m, default = v["methods"], v["methods"]["embedding + NLI (platform defaults)"]["per_class"]
    percent = lambda x: f"{100 * x:.0f}%"
    out |= {"v.test": v["test_items"], "v.tune": v["tuning_items"], "v.claims": len({i["claim"] for i in v["items"]}),
            "v.acc.sim": f"{m['embedding similarity']['accuracy']:.2f}", "v.acc.tuned": f"{m['embedding + NLI (tuned)']['accuracy']:.2f}",
            "v.def.sp": percent(default["support"]["precision"]), "v.def.cp": percent(default["contradict"]["precision"]),
            "v.def.sr": percent(default["support"]["recall"]), "v.def.cr": percent(default["contradict"]["recall"]),
            **{f"v.cos.{k}": f"{x['mean']:.2f}" for k, x in v["cosine_by_label"].items()},
            "v.table": table("Verification on SciFact, with 95% intervals (P: precision, R: recall)",
                             ["Method", "Accuracy", "Macro-F1", "Support<br/>P / R", "Contradict<br/>P / R"],
                             [[NAMES[n], with_ci(r["accuracy"], r["accuracy_ci"]), with_ci(r["macro_f1"], r["macro_f1_ci"]),
                               *(f"{r['per_class'][k]['precision']:.2f}\u00a0/\u00a0{r['per_class'][k]['recall']:.2f}" for k in ("support", "contradict"))]
                              for n, r in m.items()], [24, 16.5, 16.5, 15, 16])}
    path = RESULTS / "end_to_end_summary.json"
    if path.exists():
        e = json.loads(path.read_text(encoding="utf-8"))
        names = {"closed-book": "Closed-book", "single-pass": "Single-pass", "platform": "Platform"}
        have = [n for n in names if n in e["all"]]
        dash = lambda n, x: "n/a" if n == "closed-book" else x
        rows = [["Questions", *(str(e["all"][n]["n"]) for n in have)]]
        rows += [[f"Accuracy, {g}", *(with_ci(e[g][n]["accuracy"], e[g][n]["accuracy_ci"]) for n in have)] for g in ("all", "general", "medical")]
        rows += [["Traceability rate", *(dash(n, percent(e["all"][n]["traceable"])) for n in have)],
                 ["Checked support", *(dash(n, percent(e["all"][n]["supported"])) for n in have)],
                 ["Sources found", *(dash(n, f"{e['all'][n]['sources_found']:.1f}") for n in have)],
                 ["Sources cited", *(dash(n, f"{e['all'][n]['sources_cited']:.1f}") for n in have)],
                 ["Seconds", *(f"{e['all'][n]['seconds']:.0f}" for n in have)]]
        out["e.table"] = table("The three systems on the same questions, with 95% intervals for accuracy", ["Measure", *(names[n] for n in have)], rows, [28, 20, 20, 20])
        written = HERE / "comparison_text.json"      # the sentences written about these results, once they exist
        out |= json.loads(written.read_text(encoding="utf-8")) if written.exists() else {}
    return {k: str(x) for k, x in out.items()}


def renumber(text: str) -> tuple[str, list[dict]]:
    """Number the references in the order they are cited, as IEEE asks, and write [9, 10] as [9], [10]."""
    rows = {r["n"]: r for r in json.loads((HERE / "references.json").read_text(encoding="utf-8"))}
    order: list[int] = []
    group = re.compile(r"\[(\d+(?:, \d+)*)\]")
    for g in group.findall(text):
        order += [n for n in map(int, g.split(", ")) if n not in order]
    if set(order) != set(rows):
        sys.exit(f"Cited but not listed: {sorted(set(order) - set(rows))}. Listed but not cited: {sorted(set(rows) - set(order))}")
    text = group.sub(lambda m: ", ".join(f"[{n}]" for n in sorted(order.index(int(x)) + 1 for x in m[1].split(", "))), text)
    return text, [rows[n] for n in order]


def reference(r: dict) -> str:
    people = [f"{' '.join(p[0] + '.' for p in given.replace('-', ' ').split())} {family}".strip() for given, family in r["authors"]]
    who = f"{people[0]} <i>et al.</i>" if len(people) > 6 else people[0] if len(people) == 1 else ", ".join(people[:-1]) + (", and " if len(people) > 2 else " and ") + people[-1]
    title = r["title"].rstrip(".")
    if r["venue"] == "arXiv preprint":
        return f"{who}, “{title},” {r['year']}, <i>arXiv:{r['doi'].split('arXiv.')[-1]}</i>."
    pages = f"pp. {r['pages'].replace('-', '–')}, " if r["pages"] else ""
    if r["volume"]:
        return f"{who}, “{title},” <i>{r['venue']}</i>, vol. {r['volume']}, no. {r['issue']}, {pages}{r['year']}, doi: {r['doi']}."
    return f"{who}, “{title},” in <i>{r['venue']}</i>, {r['year']}, {pages}doi: {r['doi']}."


class Paper:
    def __init__(self):
        self.d = Document()
        self.sections = self.subsections = self.tables = self.figures = 0
        s = self.d.sections[0]
        s.page_width, s.page_height = Mm(210), Mm(297)
        s.top_margin, s.bottom_margin, s.left_margin, s.right_margin = Mm(19), Mm(25), Mm(14.5), Mm(14.5)
        # Say that the file is for a current Word, which otherwise opens it in compatibility mode.
        compat = self.d.settings.element.find(qn("w:compat"))
        if compat is None:
            compat = OxmlElement("w:compat")
            self.d.settings.element.append(compat)
        mode = OxmlElement("w:compatSetting")
        for k, v in (("name", "compatibilityMode"), ("uri", "http://schemas.microsoft.com/office/word"), ("val", "15")):
            mode.set(qn(f"w:{k}"), v)
        compat.append(mode)
        self._style("Normal", 10, after=0)
        self._style("Heading 1", 10, before=10, after=4, align=ALIGN.CENTER)
        self._style("Heading 2", 10, before=8, after=3, italic=True)
        self._style("Title", 24, after=10, align=ALIGN.CENTER)
        self._style("Caption", 8, before=4, after=4, align=ALIGN.CENTER)
        self._style("List Bullet", 10, after=2, align=ALIGN.JUSTIFY)

    def _style(self, name, size, before=0, after=0, align=None, italic=False):
        st = self.d.styles[name]
        st.font.name, st.font.size, st.font.bold, st.font.italic, st.font.color.rgb = "Times New Roman", Pt(size), False, italic, RGBColor(0, 0, 0)
        fonts = st.element.get_or_add_rPr().get_or_add_rFonts()
        for k in list(fonts.attrib):
            if "Theme" in k:
                del fonts.attrib[k]
        for k in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            fonts.set(qn(k), "Times New Roman")
        for extra in st.element.findall(".//" + qn("w:pBdr")):
            extra.getparent().remove(extra)
        f = st.paragraph_format
        f.space_before, f.space_after, f.line_spacing_rule = Pt(before), Pt(after), WD_LINE_SPACING.SINGLE
        if align is not None:
            f.alignment = align
        if name.startswith("Heading"):
            f.keep_with_next = True

    def runs(self, p, node, bold=None, italic=None, size=None):
        """Add the text of an HTML node to a paragraph, with bold, italic and marked gaps."""
        for child in node.children if hasattr(node, "children") else [node]:
            if isinstance(child, NavigableString):
                for part in re.split(r"(\[(?:To be|Department|College|City|Email|Co-authors)[^\]]*\])", curly(re.sub(r"[ \t\r\n]+", " ", str(child)))):
                    if part:
                        r = p.add_run(part)
                        r.bold, r.italic = bold, italic
                        if size:
                            r.font.size = Pt(size)
                        if re.match(r"\[[TDCE]", part):
                            r.font.highlight_color = WD_COLOR_INDEX.YELLOW
            elif child.name == "br":
                p.add_run().add_break()
            else:
                self.runs(p, child, True if child.name == "b" else bold, True if child.name == "i" else italic, size)
        return p

    def body(self, node):
        p = self.d.add_paragraph()
        p.alignment, p.paragraph_format.first_line_indent = ALIGN.JUSTIFY, Mm(3.6)
        p.paragraph_format.space_after = Pt(3)
        return self.runs(p, node)

    def heading(self, text, level):
        text = re.sub(r"^\d+(\.\d+)?\.?\s+", "", text)
        if level == 2:
            self.subsections += 1
            return self.d.add_paragraph(f"{chr(64 + self.subsections)}. {text}", style="Heading 2")
        numbered = text != "Acknowledgment" and text != "References"
        self.sections, self.subsections = self.sections + numbered, 0
        p = self.d.add_paragraph(style="Heading 1")
        p.add_run((ROMAN[self.sections] + ". " if numbered else "") + text).font.small_caps = True

    def table(self, node):
        self.tables += 1
        p = self.d.add_paragraph(style="Caption")
        p.paragraph_format.keep_with_next = True
        p.add_run(f"TABLE {ROMAN[self.tables]}").add_break()
        p.add_run(node.caption.get_text()).font.small_caps = True
        rows, widths = node.find_all("tr"), [float(w) for w in node["data-widths"].split(",")]
        t = self.d.add_table(len(rows), len(widths))
        t.autofit = False
        margins = OxmlElement("w:tblCellMar")
        for side in ("left", "right"):
            m = OxmlElement(f"w:{side}")
            m.set(qn("w:w"), "40")
            m.set(qn("w:type"), "dxa")
            margins.append(m)
        t._tbl.tblPr.append(margins)
        for i, (row, tr) in enumerate(zip(t.rows, rows)):
            keep = OxmlElement("w:cantSplit")
            row._tr.get_or_add_trPr().append(keep)
            for j, (cell, td) in enumerate(zip(row.cells, tr.find_all(["th", "td"]))):
                cell.width = Mm(widths[j])
                q = cell.paragraphs[0]
                q.alignment = ALIGN.LEFT if j == 0 else ALIGN.CENTER
                q.paragraph_format.space_before = q.paragraph_format.space_after = Pt(1)
                self.runs(q, td, bold=True if td.name == "th" else None, size=8)
                box = OxmlElement("w:tcBorders")
                for side, on in (("top", i == 0), ("bottom", i in (0, len(rows) - 1))):
                    if on:
                        line = OxmlElement(f"w:{side}")
                        for k, v in (("val", "single"), ("sz", "6"), ("space", "0"), ("color", "000000")):
                            line.set(qn(f"w:{k}"), v)
                        box.append(line)
                cell._tc.get_or_add_tcPr().append(box)
        self.d.add_paragraph().paragraph_format.space_after = Pt(2)

    def columns(self, n):
        """What follows is set in n columns, on the same page."""
        sect = self.d.add_section(WD_SECTION.CONTINUOUS)._sectPr
        cols = sect.find(qn("w:cols"))
        if cols is None:
            cols = sect.makeelement(qn("w:cols"), {})
            sect.append(cols)
        cols.set(qn("w:num"), str(n))
        cols.set(qn("w:space"), str(int(5 / 25.4 * 1440)))

    def figure(self, key):
        self.figures += 1
        wide = key in WIDE and (HERE / "figures" / FIGURES[key][0]).exists()
        if wide:
            self.columns(1)
        name, caption = FIGURES[key]
        p = self.d.add_paragraph()
        p.alignment, p.paragraph_format.keep_with_next, p.paragraph_format.space_before = ALIGN.CENTER, True, Pt(6)
        if (HERE / "figures" / name).exists():
            shape = p.add_run().add_picture(str(HERE / "figures" / name), width=Mm(WIDE[key] if wide else COLUMN - 2))
            shape._inline.docPr.set("descr", caption)
        else:
            self.runs(p, BeautifulSoup(f"[To be added: figure {name}]", "html.parser"))
        c = self.d.add_paragraph(f"Fig. {self.figures}. {caption}", style="Caption")
        c.alignment = ALIGN.CENTER if wide else ALIGN.JUSTIFY
        if wide:
            self.columns(2)

    def front(self, soup):
        self.d.add_paragraph(soup.h1.get_text(), style="Title")
        for i, line in enumerate(AUTHOR):
            p = self.d.add_paragraph()
            p.alignment = ALIGN.CENTER
            self.runs(p, BeautifulSoup(line, "html.parser"), size=11 if i == 0 else 10, italic=True if i in (1, 2) else None)
        p.paragraph_format.space_after = Pt(12)
        self.columns(2)
        for cls, label in (("abstract", "Abstract"), ("keywords", "Keywords")):
            p = self.d.add_paragraph()
            p.alignment = ALIGN.JUSTIFY if cls == "abstract" else ALIGN.LEFT
            p.paragraph_format.space_after, p.paragraph_format.first_line_indent = Pt(6), Mm(3.6)
            r = p.add_run(label + "—")
            r.bold, r.italic, r.font.size = True, True, Pt(9)
            self.runs(p, soup.find("p", cls), bold=True, italic=cls == "keywords", size=9)

    def add(self, html_text):
        for node in BeautifulSoup(html_text, "html.parser").find_all(recursive=False):
            if node.name in ("h2", "h3"):
                self.heading(node.get_text(), int(node.name[1]) - 1)
            elif node.name == "table":
                self.table(node)
            elif node.name == "ul":
                for li in node.find_all("li"):
                    p = self.d.add_paragraph(style="List Bullet")
                    p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Mm(7), Mm(-3.5)
                    p.paragraph_format.tab_stops.add_tab_stop(Mm(7))
                    self.runs(p, li)
            elif node.name == "figure":
                self.figure(node["data-key"])
            else:
                self.body(node)

    def references(self, rows):
        self.heading("References", 1)
        for i, r in enumerate(rows, 1):
            p = self.d.add_paragraph()
            p.alignment = ALIGN.LEFT
            p.paragraph_format.left_indent, p.paragraph_format.first_line_indent, p.paragraph_format.space_after = Mm(6), Mm(-6), Pt(2)
            p.paragraph_format.tab_stops.add_tab_stop(Mm(6))
            p.add_run(f"[{i}]\t").font.size = Pt(8)
            self.runs(p, BeautifulSoup(reference(r).replace("&", "&amp;"), "html.parser"), size=8)


def main() -> None:
    draft = "--draft" in sys.argv
    known = values()
    text = "\n".join((HERE / f"{n}.html").read_text(encoding="utf-8") for n in SECTIONS)
    for k in FIGURES:
        text = text.replace("{{" + k + "}}", f"<figure data-key='{k}'></figure>")
    unknown = sorted({k for k in re.findall(r"\{\{(.+?)\}\}", text) if k not in known})
    if unknown:
        print("Still missing:", ", ".join(unknown))
        if not draft:
            sys.exit(1)
    text = re.sub(r"^\{\{(.+?)\}\}$", lambda m: known.get(m[1], f"<p>{GAP}</p>"), text, flags=re.M)      # on a line of its own
    text = re.sub(r"\{\{(.+?)\}\}", lambda m: known.get(m[1], GAP + "."), text)
    text, cited = renumber(text)
    paper, soup = Paper(), BeautifulSoup(text, "html.parser")
    paper.front(soup)
    paper.add(text[text.index("<h2>"):])
    paper.references(cited)
    paper.d.core_properties.title, paper.d.core_properties.author = soup.h1.get_text(), AUTHOR[0]
    out = HERE / ("EvidenceLoom paper (draft).docx" if unknown else "EvidenceLoom paper.docx")
    paper.d.save(out)
    print("Built", out)


if __name__ == "__main__":
    main()
