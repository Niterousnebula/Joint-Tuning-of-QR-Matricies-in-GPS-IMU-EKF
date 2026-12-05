"""Build the BTP report (Word and PDF) in the NSUT format of Annexure I.

Run from the repository root, after report/make_figures.py:
    python report/build_report.py
Needs python-docx, matplotlib and LibreOffice (soffice) for the PDF and the page numbers.

Format (Annexure I): A4; margins 25 mm top, bottom and right, 37 mm left; 12 pt text at 1.5 line
spacing; page numbers at the bottom centre, roman from the Certificate, arabic from Chapter 1;
figures, tables and equations numbered by chapter; references numbered, listed by year and then
alphabetically within a year.

The contents pages are written in two passes: the first build is converted to PDF to find the page
of every heading and caption, and the second build fills those numbers in.
"""
import re
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_COLOR_INDEX, WD_LINE_SPACING, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "report" / "figures"
EQ = ROOT / "report" / "equations"
OUT_DOCX = ROOT / "report" / "BTP_Report.docx"
FONT = "Times New Roman"
TEXT_WIDTH_MM = 210 - 37 - 25

TITLE = ("Optimization-Based Joint Tuning of the Process and Measurement Noise Covariances (Q, R) "
         "in a GPS–IMU Extended Kalman Filter")

# ------------------------------------------------------------------ references
# (key, year, sort name, text, complete). Numbered by year, then alphabetically within a year
# (Annexure I, option b). complete=False marks entries whose venue details still have to be added;
# they are highlighted in the document.
REFS = [
    ("kalman", 1960, "Kalman", 'Kalman, R.E., 1960, "A new approach to linear filtering and prediction problems," '
     "Journal of Basic Engineering, v 82, N. 1, pp 35-45.", True),
    ("holland", 1975, "Holland", "Holland, J.H., 1975, Adaptation in Natural and Artificial Systems. "
     "University of Michigan Press, Ann Arbor.", True),
    ("kennedy", 1995, "Kennedy", 'Kennedy, J., and Eberhart, R., 1995, "Particle swarm optimization," Proceedings of '
     "the IEEE International Conference on Neural Networks, Perth, v 4, pp 1942-1948.", True),
    ("storn", 1997, "Storn", 'Storn, R., and Price, K., 1997, "Differential evolution - a simple and efficient '
     'heuristic for global optimization over continuous spaces," Journal of Global Optimization, v 11, N. 4, '
     "pp 341-359.", True),
    ("jones", 1998, "Jones", 'Jones, D.R., Schonlau, M., and Welch, W.J., 1998, "Efficient global optimization of '
     'expensive black-box functions," Journal of Global Optimization, v 13, N. 4, pp 455-492.', True),
    ("shi", 1998, "Shi", 'Shi, Y., and Eberhart, R., 1998, "A modified particle swarm optimizer," Proceedings of the '
     "IEEE International Conference on Evolutionary Computation, Anchorage, pp 69-73.", True),
    ("barshalom", 2001, "Bar-Shalom", "Bar-Shalom, Y., Li, X.R., and Kirubarajan, T., 2001, Estimation with "
     "Applications to Tracking and Navigation. John Wiley & Sons, New York.", True),
    ("rasmussen", 2006, "Rasmussen", "Rasmussen, C.E., and Williams, C.K.I., 2006, Gaussian Processes for Machine "
     "Learning. MIT Press, Cambridge, MA.", True),
    ("ginsbourger", 2010, "Ginsbourger", 'Ginsbourger, D., Le Riche, R., and Carraro, L., 2010, "Kriging is '
     'well-suited to parallelize optimization," in Computational Intelligence in Expensive Optimization Problems, '
     "Springer, Berlin, pp 131-162.", True),
    ("goswami", 2011, "Goswami", 'Goswami, B., et al., 2011, "Predictive performance metrics for offline noise '
     'covariance tuning in Kalman filters."', False),
    ("mirjalili", 2014, "Mirjalili", 'Mirjalili, S., Mirjalili, S.M., and Lewis, A., 2014, "Grey wolf optimizer," '
     "Advances in Engineering Software, v 69, pp 46-61.", True),
    ("majdik", 2017, "Majdik", 'Majdik, A.L., Till, C., and Scaramuzza, D., 2017, "The Zurich urban micro aerial '
     'vehicle dataset," International Journal of Robotics Research, v 36, N. 3, pp 269-273.', True),
    ("sola", 2017, "Sola", 'Solà, J., 2017, "Quaternion kinematics for the error-state Kalman filter," '
     "arXiv preprint arXiv:1711.02508.", True),
    ("zhang", 2020, "Zhang", 'Zhang, and Atia, 2020, "An efficient tuning framework for Kalman filter parameter '
     'optimization using design of experiments and genetic algorithms."', False),
    ("chen", 2021, "Chen", 'Chen, et al., 2021, "Kalman filter auto-tuning with consistent and robust Bayesian '
     'optimization."', False),
    ("bertipaglia", 2022, "Bertipaglia", 'Bertipaglia, et al., 2022, "A two-stage Bayesian optimisation for '
     'automatic tuning of an unscented Kalman filter for vehicle sideslip angle estimation."', False),
    ("stenger", 2022, "Stenger", 'Stenger, and Abel, 2022, "Benchmark of Bayesian optimization and metaheuristics '
     'for control engineering tuning problems with crash constraint."', False),
    ("nitsch", 2023, "Nitsch", 'Nitsch, Stenger, and Abel, 2023, "Automated tuning of nonlinear Kalman filters for '
     'optimal trajectory tracking performance of AUVs."', False),
    ("elgizawy", 2024, "El-Gizawy", 'El-Gizawy, et al., 2024, "Extended Kalman filter fine-tuning using downhill '
     'simplex for RISS/GPS integrated navigation."', False),
    ("jibia", 2024, "Jibia", 'Jibia, 2024, "A comparison between conventional and particle swarm optimization '
     '(PSO)-based Kalman filter for aircraft position tracking."', False),
    ("tavares", 2024, "Tavares", 'Tavares Jr., and Oliveira, 2024, "A novel approach for extended Kalman filter '
     'tuning in INS/GNSS integration using Monte Carlo simulation."', False),
    ("yuan", 2024, "Yuan", 'Yuan, et al., 2024, "An improved Kalman filter algorithm for tightly GNSS/INS '
     'integrated navigation system."', False),
    ("freitas", 2025, "Freitas", 'Freitas Iglesias Jr., and Bolic, 2025, "Batch Bayesian auto-tuning for nonlinear '
     'Kalman estimators."', False),
    ("najjarnasab", 2025, "Najjarnasab", 'Najjarnasab, and Salarieh, 2025, "A performance-based hybrid PSO-GA '
     'framework for optimal process noise covariance tuning in INS/GNSS integration."', False),
    ("shen", 2025, "Shen", 'Shen, et al., 2025, "KalmanFormer: end-to-end neural attention replacements for Kalman '
     'gain estimation in mobile robotics."', False),
    ("inavwhu", 2025, "Wuhan", "Wuhan University, iNav-WHU dataset, sequences playground00 and street00 "
     "(ADIS16465 IMU, u-blox F9P GNSS receiver, reference trajectory).", False),
    ("malabo", 2026, "Malabo", 'Malabo, and Gerardo, 2026, "Adaptive tuning of the unscented Kalman filter using '
     'particle swarm optimization for inertial-GPS sensor fusion systems."', False),
    ("zhou", 2026, "Zhou", 'Zhou, et al., 2026, "A dual-adaptive Sage-Husa Kalman filter with model matching check '
     'for GNSS/INS-integrated navigation."', False),
]
REFS.sort(key=lambda r: (r[1], r[2].lower()))
REFNUM = {r[0]: i + 1 for i, r in enumerate(REFS)}


def cite(keys):
    nums = sorted(REFNUM[k.strip()] for k in keys.split(","))
    return "[" + ", ".join(str(n) for n in nums) + "]"


# ------------------------------------------------------------------ equations
EQUATIONS = {
    "1.1": r"$P^{-}_{k} = F_k\,P_{k-1}\,F_k^{\mathsf{T}} + Q_k$",
    "1.2": r"$K_k = P^{-}_{k} H^{\mathsf{T}} \left( H P^{-}_{k} H^{\mathsf{T}} + R \right)^{-1}$",
    "3.1": r"$\mathrm{RMSE}_h = \sqrt{\dfrac{1}{N}\sum_{i=1}^{N}\left[(e_i-\hat{e}_i)^2 + (n_i-\hat{n}_i)^2\right]}$",
    "3.2": r"$\mathrm{NIS}_k = \nu_k^{\mathsf{T}}\, S_k^{-1}\, \nu_k, \qquad S_k = H P^{-}_{k} H^{\mathsf{T}} + R$",
    "3.3": r"$J(\theta) = \mathrm{RMSE}_h(\theta)\,\left(1 + \left|\log_{10}\dfrac{\overline{\mathrm{NIS}}(\theta)}{\mathrm{dof}}\right|\right)$",
}


def render_equations():
    EQ.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"mathtext.fontset": "stix", "font.family": "serif"})
    for num, tex in EQUATIONS.items():
        fig = plt.figure(figsize=(0.01, 0.01))
        fig.text(0, 0, tex, fontsize=12.5)
        fig.savefig(EQ / f"eq{num}.png", dpi=600, bbox_inches="tight", pad_inches=0.02, transparent=False)
        plt.close(fig)


# ------------------------------------------------------------------ low-level helpers
def set_run_font(run, size=None, bold=None, italic=None):
    run.font.name = FONT
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(a), FONT)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def style_font(style, size, bold=False, italic=False, color=None):
    style.font.name = FONT
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.italic = italic
    style.font.color.rgb = color or RGBColor(0, 0, 0)
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for a in list(rfonts.attrib):
        if "Theme" in a:
            del rfonts.attrib[a]
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(a), FONT)


def add_field(paragraph, instr):
    run = paragraph.add_run()
    set_run_font(run, 12)
    for tag, text in (("begin", None), (None, instr), ("separate", None), (None, "1"), ("end", None)):
        if tag:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), tag)
            run._element.append(el)
        elif text == instr:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = f" {instr} "
            run._element.append(el)
        else:
            el = OxmlElement("w:t")
            el.text = text
            run._element.append(el)


def page_number_format(section, fmt, start):
    sectpr = section._sectPr
    pg = sectpr.find(qn("w:pgNumType"))
    if pg is None:
        pg = OxmlElement("w:pgNumType")
        cols = sectpr.find(qn("w:cols"))     # schema order: pgNumType comes before cols
        if cols is not None:
            cols.addprevious(pg)
        else:
            sectpr.append(pg)
    pg.set(qn("w:fmt"), fmt)
    pg.set(qn("w:start"), str(start))


def set_margins(section):
    section.page_width, section.page_height = Mm(210), Mm(297)
    section.top_margin = section.bottom_margin = section.right_margin = Mm(25)
    section.left_margin = Mm(37)
    section.footer_distance = Mm(12)
    section.header_distance = Mm(12)


def shade(cell, fill):
    tcpr = cell._element.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcpr.append(shd)


def repeat_header(row):
    trpr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:tblHeader")
    el.set(qn("w:val"), "true")
    trpr.append(el)


def no_split(row):
    trpr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:cantSplit")
    el.set(qn("w:val"), "true")
    trpr.append(el)


TOKEN = re.compile(r"(\*\*.+?\*\*|\*[^*\s][^*]*?\*|_\{.+?\}|\^\{.+?\}|\{ref:[^}]+\}|\[\[.+?\]\])")


def add_rich(paragraph, text, size=12, bold=False, italic=False):
    """Inline markup: **bold**, *italic*, _{subscript}, ^{superscript}, {ref:key,key}, [[placeholder]]."""
    for part in TOKEN.split(text):
        if not part:
            continue
        b, i, sub, sup, hl = bold, italic, False, False, False
        if part.startswith("**"):
            part, b = part[2:-2], True
        elif part.startswith("{ref:"):
            part = cite(part[5:-1])
        elif part.startswith("[["):
            part, hl = "[" + part[2:-2] + "]", True
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            part, i = part[1:-1], True
        elif part.startswith("_{"):
            part, sub = part[2:-1], True
        elif part.startswith("^{"):
            part, sup = part[2:-1], True
        run = paragraph.add_run(part)
        set_run_font(run, size, b, i)
        if sub:
            run.font.subscript = True
        if sup:
            run.font.superscript = True
        if hl:
            run.font.highlight_color = WD_COLOR_INDEX.YELLOW


# ------------------------------------------------------------------ the report writer
class Report:
    def __init__(self, pages):
        self.pages = pages or {}
        self.doc = Document()
        self.toc = []        # (level, text)
        self.figures = []    # (number, caption)
        self.tables = []
        self._styles()

    # styles
    def _styles(self):
        st = self.doc.styles
        normal = st["Normal"]
        style_font(normal, 12)
        pf = normal.paragraph_format
        pf.line_spacing = 1.5
        pf.space_after = Pt(6)
        pf.space_before = Pt(0)
        for name, size, before, after, align in (("Heading 1", 16, 0, 18, WD_ALIGN_PARAGRAPH.CENTER),
                                                 ("Heading 2", 13, 12, 6, None),
                                                 ("Heading 3", 12, 10, 4, None)):
            s = st[name]
            style_font(s, size, bold=True)
            s.paragraph_format.space_before = Pt(before)
            s.paragraph_format.space_after = Pt(after)
            s.paragraph_format.keep_with_next = True
            s.paragraph_format.line_spacing = 1.15
            if align is not None:
                s.paragraph_format.alignment = align
        for name in ("List Bullet", "List Number"):
            s = st[name]
            style_font(s, 12)
            s.paragraph_format.line_spacing = 1.5
            s.paragraph_format.space_after = Pt(3)
        cap = st["Caption"]
        style_font(cap, 11, italic=False)
        cap.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.line_spacing = 1.15
        cap.paragraph_format.space_before = Pt(4)
        cap.paragraph_format.space_after = Pt(12)

    # blocks
    def p(self, text, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=12, bold=False, italic=False, after=None,
          before=None, spacing=None, keep=False, indent=None):
        para = self.doc.add_paragraph()
        para.alignment = align
        add_rich(para, text, size, bold, italic)
        if after is not None:
            para.paragraph_format.space_after = Pt(after)
        if before is not None:
            para.paragraph_format.space_before = Pt(before)
        if spacing is not None:
            para.paragraph_format.line_spacing = spacing
        if keep:
            para.paragraph_format.keep_with_next = True
        if indent is not None:
            para.paragraph_format.left_indent = Mm(indent)
        return para

    def bullets(self, items, numbered=False):
        for it in items:
            para = self.doc.add_paragraph(style="List Number" if numbered else "List Bullet")
            para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            add_rich(para, it)

    def chapter(self, num, title):
        text = f"Chapter {num}: {title}"
        h = self.doc.add_heading(level=1)
        h.paragraph_format.page_break_before = True
        add_rich(h, text, 16, True)
        self.toc.append((1, text))

    def front_heading(self, text, toc=True):
        h = self.doc.add_heading(level=1)
        add_rich(h, text, 16, True)
        if toc:
            self.toc.append((1, text))

    def section(self, num, title):
        text = f"{num} {title}"
        h = self.doc.add_heading(level=2)
        add_rich(h, text, 13, True)
        self.toc.append((2, text))

    def subsection(self, num, title):
        h = self.doc.add_heading(level=3)
        add_rich(h, f"{num} {title}", 12, True)

    def figure(self, num, file, caption, width_mm=146):
        para = self.doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.keep_with_next = True
        para.paragraph_format.line_spacing = 1.0
        para.paragraph_format.space_before = Pt(6)
        para.add_run().add_picture(str(FIG / file), width=Mm(width_mm))
        cap = self.doc.add_paragraph(style="Caption")
        add_rich(cap, f"**Figure {num}:** {caption}", 11)
        self.figures.append((num, caption))

    def equation(self, num):
        self.doc.paragraphs[-1].paragraph_format.keep_with_next = True
        para = self.doc.add_paragraph()
        pf = para.paragraph_format
        pf.tab_stops.add_tab_stop(Mm(TEXT_WIDTH_MM / 2), WD_TAB_ALIGNMENT.CENTER)
        pf.tab_stops.add_tab_stop(Mm(TEXT_WIDTH_MM), WD_TAB_ALIGNMENT.RIGHT)
        pf.space_before = Pt(4)
        pf.space_after = Pt(8)
        pf.line_spacing = 1.0
        set_run_font(para.add_run("\t"), 12)
        from PIL import Image
        img = EQ / f"eq{num}.png"
        w_px = Image.open(img).size[0]
        para.add_run().add_picture(str(img), width=Mm(w_px / 600 * 25.4))
        set_run_font(para.add_run(f"\t({num})"), 12)

    def table(self, num, caption, header, rows, widths_mm, size=10, align=None, bold_rows=()):
        cap = self.doc.add_paragraph(style="Caption")
        cap.paragraph_format.space_after = Pt(4)
        cap.paragraph_format.keep_with_next = True
        add_rich(cap, f"**Table {num}:** {caption}", 11)
        self.tables.append((num, caption))
        t = self.doc.add_table(rows=1 + len(rows), cols=len(header))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        align = align or ["l"] + ["c"] * (len(header) - 1)
        amap = {"l": WD_ALIGN_PARAGRAPH.LEFT, "c": WD_ALIGN_PARAGRAPH.CENTER, "r": WD_ALIGN_PARAGRAPH.RIGHT}
        for r_i, row in enumerate([header] + rows):
            tr = t.rows[r_i]
            no_split(tr)
            for c_i, val in enumerate(row):
                cell = tr.cells[c_i]
                cell.width = Mm(widths_mm[c_i])
                para = cell.paragraphs[0]
                para.alignment = amap[align[c_i]] if r_i else WD_ALIGN_PARAGRAPH.CENTER
                para.paragraph_format.line_spacing = 1.0
                para.paragraph_format.space_after = Pt(1)
                para.paragraph_format.space_before = Pt(1)
                if r_i < len(rows):
                    para.paragraph_format.keep_with_next = True
                add_rich(para, str(val), size, bold=(r_i == 0 or (r_i - 1) in bold_rows))
                if r_i == 0:
                    shade(cell, "E8EEF7")
        for c_i, w in enumerate(widths_mm):
            t.columns[c_i].width = Mm(w)
        repeat_header(t.rows[0])
        spacer = self.doc.add_paragraph()
        spacer.paragraph_format.space_after = Pt(4)
        spacer.paragraph_format.line_spacing = 1.0
        return t

    def page_break(self):
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    # contents lists
    def _leader_line(self, text, page, indent_mm=0, bold=False):
        para = self.doc.add_paragraph()
        pf = para.paragraph_format
        pf.tab_stops.add_tab_stop(Mm(TEXT_WIDTH_MM), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        pf.left_indent = Mm(indent_mm)
        pf.space_after = Pt(2)
        pf.line_spacing = 1.3
        add_rich(para, text, 12, bold)
        set_run_font(para.add_run(f"\t{page}"), 12, bold)

    def contents(self, entries):
        for level, text in entries:
            self._leader_line(text, self.pages.get(text, "00"), 0 if level == 1 else 8, bold=(level == 1))

    def caption_list(self, kind, items):
        for num, caption in items:
            key = f"{kind} {num}:"
            short = caption.split(". ")[0].rstrip(".")
            self._leader_line(f"{kind} {num}: {short}", self.pages.get(key, "00"), 0)


# ------------------------------------------------------------------ content
def build(pages=None):
    r = Report(pages)
    d = r.doc
    W = WD_ALIGN_PARAGRAPH

    # ---------------- cover (no page number)
    sec = d.sections[0]
    set_margins(sec)
    sec.footer.is_linked_to_previous = False      # the cover carries no page number
    r.p("", after=30)
    r.p(TITLE.upper(), W.CENTER, 16, bold=True, spacing=1.3, after=24)
    r.p("Report submitted in partial fulfillment of the requirements for the", W.CENTER, 12, after=0)
    r.p("B. Tech. degree in Mechanical Engineering", W.CENTER, 12, after=24)
    r.p("By", W.CENTER, 12, after=8)
    names = [("Anish Verma", "2023UME4018"), ("Adrishikhar Deka", "2023UME4026"),
             ("Raghav Anthwal", "2023UME4095"), ("Sanvi Shokeen", "2023UME4125")]
    t = d.add_table(rows=len(names) + 1, cols=2)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, (n, roll) in enumerate([("NAME OF THE STUDENT", "Roll No.")] + names):
        for j, v in enumerate((n, roll)):
            c = t.rows[i].cells[j]
            c.width = Mm(70 if j == 0 else 40)
            para = c.paragraphs[0]
            para.paragraph_format.space_after = Pt(2)
            add_rich(para, v, 12, bold=(i == 0))
    r.p("", after=24)
    r.p("Under the supervision", W.CENTER, 12, after=0)
    r.p("of", W.CENTER, 12, after=8)
    r.p("(Dr Vijayant Agarwal)", W.CENTER, 12, bold=True, after=60)
    r.p("DEPARTMENT OF MECHANICAL ENGINEERING", W.CENTER, 14, bold=True, after=0, spacing=1.2)
    r.p("NETAJI SUBHAS UNIVERSITY OF TECHNOLOGY (NSUT)", W.CENTER, 14, bold=True, after=0, spacing=1.2)
    r.p("DWARKA, NEW DELHI", W.CENTER, 14, bold=True, after=0, spacing=1.2)
    r.p("December 2026", W.CENTER, 12, bold=True, before=6)

    # ---------------- front matter, roman numbers from the Certificate
    sec = d.add_section(WD_SECTION.NEW_PAGE)
    set_margins(sec)
    page_number_format(sec, "lowerRoman", 1)
    # add_section copied the cover's footer reference; drop it so this section gets its own footer
    sec.footer.is_linked_to_previous = True
    sec.footer.is_linked_to_previous = False
    fp = sec.footer.paragraphs[0]
    fp.alignment = W.CENTER
    add_field(fp, "PAGE")

    r.front_heading("Certificate")
    r.p(f"This is to certify that the report entitled “{TITLE}”, submitted by Anish Verma "
        "(2023UME4018), Adrishikhar Deka (2023UME4026), Raghav Anthwal (2023UME4095) and Sanvi Shokeen "
        "(2023UME4125) in partial fulfillment of the requirements for the B. Tech. degree in Mechanical "
        "Engineering at Netaji Subhas University of Technology, New Delhi, is a record of the work carried out "
        "by them under my supervision. To the best of my knowledge, the work in this report has not been "
        "submitted elsewhere for any degree or diploma.")
    r.p("", after=60)
    r.p("Dr Vijayant Agarwal", W.RIGHT, bold=True, after=0)
    r.p("Department of Mechanical Engineering", W.RIGHT, after=0)
    r.p("Netaji Subhas University of Technology, New Delhi", W.RIGHT, after=0)
    r.p("Date: ____________", W.LEFT, before=24)
    r.page_break()

    r.front_heading("Acknowledgement")
    r.p("We thank our supervisor, Dr Vijayant Agarwal, for his guidance throughout this project, for the time "
        "he gave to our questions, and for pushing us to test our claims before making them.")
    r.p("We thank the Department of Mechanical Engineering, NSUT, for the facilities used in this work. We also "
        "thank the teams that recorded and published the ETH Zurich and iNav-WHU datasets; without their ground "
        "truth this study could not have been done.")
    r.p("", after=36)
    r.p("Anish Verma  Adrishikhar Deka  Raghav Anthwal  Sanvi Shokeen", W.CENTER)
    r.page_break()

    r.front_heading("Abstract")
    r.p("A GPS–IMU Kalman filter depends on two matrices: the process noise Q, which sets how far it "
        "trusts the inertial sensors, and the measurement noise R, which sets how far it trusts GPS. They are "
        "usually set by hand. This project tunes both together, offline, with five optimizers: a genetic "
        "algorithm, particle swarm optimization, differential evolution, the grey wolf optimizer and Bayesian "
        "optimization. Each tunes the same seven parameters of one 16-state extended Kalman filter, with 1,000 "
        "filter runs per trial. Three recorded drives were used, with GPS made noisy in two "
        "stretches and cut off in a third. On the two drives with a good IMU, tuning cut horizontal error from "
        "6.58 m to 1.81 m and from 3.94 m to 2.04 m, mainly by bridging the outage. Bayesian optimization "
        "needed the fewest runs; differential evolution was weakest. The tuned values did not carry over "
        "reliably to new data.")
    r.p("**Keywords:** extended Kalman filter; GPS–IMU fusion; noise covariance tuning; metaheuristic "
        "optimization; Bayesian optimization; GPS outage", W.LEFT, before=12)
    r.page_break()

    r.front_heading("Table of Contents", toc=False)
    toc_anchor = d.add_paragraph()           # contents are inserted here once the body is known
    r.page_break()
    r.front_heading("List of Figures")
    lof_anchor = d.add_paragraph()
    r.page_break()
    r.front_heading("List of Tables")
    lot_anchor = d.add_paragraph()
    r.page_break()

    r.front_heading("Nomenclature and Abbreviations")
    r.table("N.1", "Abbreviations", ["Abbreviation", "Meaning"], [
        ["BO", "Bayesian optimization"],
        ["CPU / GPU", "Central / graphics processing unit"],
        ["DE", "Differential evolution"],
        ["EI", "Expected improvement"],
        ["EKF", "Extended Kalman filter"],
        ["ENU", "East–north–up local frame"],
        ["GA", "Genetic algorithm"],
        ["GNSS / GPS", "Global navigation satellite system / Global Positioning System"],
        ["GP", "Gaussian process"],
        ["GWO", "Grey wolf optimizer"],
        ["IMU", "Inertial measurement unit (accelerometer and gyroscope)"],
        ["NIS", "Normalised innovation squared"],
        ["PSO", "Particle swarm optimization"],
        ["RMSE", "Root mean square error"],
    ], [40, 106], size=10.5, align=["l", "l"])
    r.table("N.2", "Symbols", ["Symbol", "Meaning", "Unit"], [
        ["dof", "Number of GPS channels used in each update (6 on ETH, 3 on iNav-WHU)", "–"],
        ["*e*, *n*", "East and north position", "m"],
        ["*F*, *H*", "Jacobians of the motion model and of the GPS measurement", "–"],
        ["*J*", "Optimizer score, equation (3.3)", "m"],
        ["*K*", "Kalman gain", "–"],
        ["*N*", "Number of ground-truth samples in a drive", "–"],
        ["*P*", "State error covariance", "–"],
        ["*Q*", "Process noise covariance", "–"],
        ["*q*_{acc}, *q*_{gyro}", "Accelerometer and gyroscope white-noise densities", "(m/s²)²·s, (rad/s)²·s"],
        ["*q*_{ba}, *q*_{bg}", "Random-walk densities of the accelerometer and gyroscope biases",
         "(m/s²)²/s, (rad/s)²/s"],
        ["*R*", "Measurement (GPS) noise covariance", "–"],
        ["*r*_{xy}, *r*_{z}, *r*_{vel}", "GPS horizontal, vertical and velocity noise variances", "m², m², (m/s)²"],
        ["RMSE_{h}", "Horizontal position RMSE over the whole drive, equation (3.1)", "m"],
        ["*S*", "Innovation covariance", "–"],
        ["*θ*", "Decision vector: log_{10} of the seven noise values", "–"],
        ["*θ*_{0}", "Hand-set starting values of *θ* (the baseline)", "–"],
        ["*ν*", "Innovation: GPS fix minus the filter’s prediction of it", "m, m/s"],
        ["*σ*", "Standard deviation", "as quantity"],
        ["Superscript −", "Predicted value, before the GPS update", "–"],
        ["Subscript *k*", "Time step", "–"],
    ], [34, 82, 30], size=10.5, align=["l", "l", "l"])

    # ---------------- body, arabic numbers from Chapter 1
    sec = d.add_section(WD_SECTION.NEW_PAGE)
    set_margins(sec)
    page_number_format(sec, "decimal", 1)

    # Chapter 1
    h = d.add_heading(level=1)
    add_rich(h, "Chapter 1: Introduction", 16, True)
    r.toc.append((1, "Chapter 1: Introduction"))
    r.section("1.1", "Background")
    r.p("A vehicle that steers itself must know where it is. Two cheap sensors answer that question in different "
        "ways. A GPS receiver gives position, and sometimes velocity, about once a second, with errors of a few "
        "metres. It fails under bridges, near tall buildings and in tunnels. An inertial measurement unit (IMU) "
        "measures acceleration and rotation rate hundreds of times a second and needs nothing from outside, but "
        "its readings must be integrated twice to give position, so a small bias grows into a large drift within "
        "a minute.")
    r.p("The two sensors fail in opposite ways, so they are combined. The Kalman filter {ref:kalman} does this "
        "recursively: it predicts the state forward with the IMU, then corrects the prediction whenever a GPS "
        "fix arrives. The extended Kalman filter (EKF) applies the same idea to nonlinear models, such as the "
        "rotation of a vehicle, by linearising them at each step.")
    r.section("1.2", "Why Q and R matter")
    r.p("Two matrices decide how the filter weighs its sources. The process noise *Q* says how much error the "
        "IMU-driven prediction gains at each step; the measurement noise *R* says how noisy each GPS fix is. "
        "*Q* enters the predicted covariance and *R* enters the Kalman gain:")
    r.equation("1.1")
    r.equation("1.2")
    r.p("If *Q* is too large or *R* too small, the gain is high and the filter follows every jump of the GPS. If "
        "*Q* is too small or *R* too large, the filter trusts the IMU too much and drifts. Their ratio, not "
        "either value alone, sets the behaviour, so the two must be tuned together. In practice they are set by "
        "hand, by trial and error. The result depends on who tunes the filter and how long they spend, and it "
        "is rarely checked against ground truth.")
    r.section("1.3", "Objectives")
    r.p("This project replaces hand tuning with numerical optimization and asks which optimizer does it best. "
        "The objectives were:", keep=True)
    r.bullets([
        "to build one fixed 16-state GPS–IMU EKF and a fair test bench in which every optimizer tunes the "
        "same parameters, with the same score and the same budget;",
        "to tune *Q* and *R* jointly, offline, with five optimizers: a genetic algorithm (GA), particle swarm "
        "optimization (PSO), differential evolution (DE), the grey wolf optimizer (GWO) and Bayesian "
        "optimization (BO);",
        "to compare them on accuracy, speed of search, spread across random seeds and computing cost, on three "
        "recorded drives with degraded GPS;",
        "to check whether the tuned values hold on data that was not used for tuning.",
    ])
    r.section("1.4", "Organisation of the report")
    r.p("Chapter 2 reviews how others have tuned *Q* and *R* and states the problem. Chapter 3 describes the "
        "filter, the data, the score and the five optimizers. Chapter 4 gives the results. Chapter 5 draws the "
        "conclusions and lists future work. Appendix A describes the software and how to run it; Appendix B "
        "lists the best parameter values found.")

    # Chapter 2
    r.chapter(2, "Review of Literature and Statement of Problem")
    r.section("2.1", "How Q and R are tuned")
    r.p("Published methods fall into six groups (Table 2.1). They differ in whether *Q* and *R* are estimated "
        "from sensor data, searched for, or replaced by a learned model.")
    r.table("2.1", "Families of Q/R tuning methods", ["Family", "How it works", "Strength", "Weakness"], [
        ["Statistical", "Noise estimated from sensor data (Allan variance, Monte Carlo) {ref:zhang,tavares}",
         "Simple, cheap, easy to interpret", "Fixed values fail when conditions change"],
        ["Metaheuristic", "GA, PSO, DE, GWO and hybrids search Q/R and score each by filter error "
         "{ref:zhang,najjarnasab,malabo,jibia}", "Handle rough search spaces; no manual tuning",
         "Many filter runs; may stop early on a poor solution"],
        ["Bayesian optimization", "A statistical model of the score chooses the next Q/R to try "
         "{ref:chen,bertipaglia,nitsch,stenger}", "Needs fewer trials", "Sensitive to how the score and search "
         "space are set up"],
        ["Batch Bayesian inference", "Uses the whole dataset to estimate a probability for each Q/R "
         "{ref:freitas}", "Captures several plausible solutions", "Very expensive"],
        ["Adaptive filtering", "Updates Q/R during operation from the innovations {ref:yuan,zhou}",
         "Adapts in real time", "Can lose consistency; harder to interpret"],
        ["Learned filtering", "A neural network learns the filter gain {ref:shen}",
         "Captures complex patterns", "Black box; little physical meaning"],
    ], [27, 55, 32, 32], size=10, align=["l", "l", "l", "l"])
    r.section("2.2", "Optimizer-based tuning")
    r.p("Zhang and Atia {ref:zhang} combined design of experiments with a genetic algorithm to tune a Kalman "
        "filter. Najjarnasab and Salarieh {ref:najjarnasab} tuned the process noise of an INS/GNSS filter with a "
        "hybrid of PSO and GA. Malabo and Gerardo {ref:malabo} used PSO to tune an unscented Kalman filter for "
        "inertial–GPS fusion, and Jibia {ref:jibia} compared a PSO-tuned filter with a conventional one for "
        "aircraft tracking. El-Gizawy et al. {ref:elgizawy} used the downhill simplex method, and Tavares Jr. "
        "and Oliveira {ref:tavares} used Monte Carlo simulation.")
    r.p("Bayesian optimization has been used to tune a filter for vehicle sideslip angle {ref:bertipaglia}, with "
        "attention to filter consistency {ref:chen}, and for underwater vehicles {ref:nitsch}. Stenger and Abel "
        "{ref:stenger} compared Bayesian optimization with metaheuristics on control tuning problems. "
        "Goswami et al. {ref:goswami} discussed which "
        "metrics should judge an offline-tuned filter.")
    r.section("2.3", "Earlier work at NSUT")
    r.p("[[To be completed: list earlier B.Tech. and M.Tech. projects at NSUT on Kalman filtering, sensor fusion "
        "or optimizer-based tuning, with their references. Annexure I requires this section.]]")
    r.section("2.4", "Gaps in the literature")
    r.bullets([
        "**No controlled comparison.** Most studies test one optimizer against a weak or different baseline. "
        "Few compare several optimizers on the same filter, the same data and the same parameters "
        "{ref:nitsch,stenger}.",
        "**Little testing of robustness.** Most report one solution on one trajectory, with no spread across "
        "seeds and no check on unseen data.",
        "**Q and R tuned apart.** Many studies tune only *Q* or only *R*, although the filter depends on their "
        "ratio.",
    ])
    r.section("2.5", "Statement of the problem")
    r.p("Tune the process noise *Q* and the measurement noise *R* of a fixed 16-state GPS–IMU extended Kalman "
        "filter jointly and offline, with five optimizers (GA, PSO, DE, GWO and BO) under identical conditions, "
        "and compare them on accuracy against ground truth, on how quickly they find good values, on their "
        "spread across random seeds, on computing cost, and on how well their results hold on data not used for "
        "tuning.")

    # Chapter 3
    r.chapter(3, "Work Done: Filter, Data and Optimizers")
    r.section("3.1", "Overview")
    r.p("Each optimizer proposes a set of noise values, the filter runs over the whole recorded drive with "
        "those values, and the run is scored against ground truth. The score goes back to the optimizer, which "
        "proposes the next set. Figure 3.1 shows the loop. Only the optimizer changes between experiments; the "
        "filter, the data, the score and the budget stay fixed.")
    r.figure("3.1", "fig3_1_tuning_loop.png", "The tuning loop. One evaluation is one complete EKF run over a "
             "recorded drive.", 140)
    r.section("3.2", "The filter")
    r.p("The filter has 16 states: position (3), velocity (3), attitude as a unit quaternion (4) and the biases "
        "of the accelerometer (3) and gyroscope (3), in a local east–north–up frame. Every IMU sample "
        "drives a prediction; every GPS fix drives an update with position and, where the receiver gives it, "
        "velocity. The quaternion handling follows Solà {ref:sola}. The covariance algebra comes from the "
        "open-source *filterpy* library.")
    r.p("Two further details matter for the results. First, *Q* is given as continuous noise densities and "
        "scaled by each time step, so tuned values do not depend on the IMU rate. Second, a plausibility rule "
        "discards any GPS fix that the vehicle could not have reached since the last accepted fix "
        "(25 m plus 6 m/s times the elapsed time); the filter then keeps its IMU prediction.")
    r.p("To make 1,000 runs per trial affordable, a second copy of the filter runs 100 candidates at once on a "
        "GPU. It was checked against the CPU version to within 10^{−6} in every score, and every number in "
        "Chapter 4 was recomputed on the CPU version.")
    r.section("3.3", "Datasets")
    r.p("A data pipeline converted 93 public recordings into one format. Only three had what the study needs: "
        "IMU, GPS and an accurate reference trajectory over the same time (Table 3.1).")
    r.table("3.1", "Datasets used", ["Dataset", "Platform", "IMU", "GPS", "Duration"], [
        ["ETH Zurich flight {ref:majdik}", "Micro aerial vehicle", "10 Hz", "About 5 Hz, position and velocity",
         "2,714 s"],
        ["iNav-WHU playground00 {ref:inavwhu}", "Ground vehicle", "ADIS16465, 200 Hz",
         "u-blox F9P, 1 Hz, position only", "1,327 s"],
        ["iNav-WHU street00 {ref:inavwhu}", "Ground vehicle", "ADIS16465, 200 Hz",
         "u-blox F9P, 1 Hz, position only", "1,401 s"],
    ], [38, 28, 26, 36, 18], size=10, align=["l", "l", "l", "l", "c"])
    r.p("In the rest of the report the two iNav-WHU drives are called playground00 and street00, and the ETH "
        "flight is called ETH.")
    r.section("3.4", "The degraded-GPS scenario")
    r.p("Raw GPS on these drives is good, so tuning on it alone would test little. Each drive keeps its own raw "
        "GPS, but three stretches of 76.2 m (250 ft) of travel, centred at 25 %, 50 % and 75 % of the path, "
        "are degraded: about 5 m of random error is added to the first, about 15 m to the second, and the "
        "third has no GPS at all (Figure 3.2, Table 3.2). The filter is not told when GPS degrades. All "
        "optimizers see the same degraded fixes.")
    r.figure("3.2", "fig3_2_gps_sections.png", "Horizontal error of the GPS fixes on playground00. The grey line "
             "is the raw receiver; the dots are the fixes used in the study, with the three degraded stretches "
             "shaded.")
    r.table("3.2", "Duration of the degraded stretches (s)", ["Dataset", "5 m noise", "15 m noise", "Outage"], [
        ["ETH", "138", "118", "82"],
        ["playground00", "61", "52", "54"],
        ["street00", "56", "65", "61"],
    ], [50, 32, 32, 32], size=10.5)
    r.section("3.5", "What is tuned")
    r.p("The optimizers search seven numbers, each the base-10 logarithm of a noise value (Table 3.3). Searching "
        "the logarithm lets a step change a value by a factor, which suits quantities that span many orders "
        "of magnitude. *Q* and *R* are diagonal and stay constant over a run.")
    r.table("3.3", "The decision vector θ", ["Parameter", "Meaning", "Search range"], [
        ["log_{10} *q*_{acc}", "Accelerometer white noise", "θ_{0} ± 3"],
        ["log_{10} *q*_{gyro}", "Gyroscope white noise", "θ_{0} ± 3"],
        ["log_{10} *q*_{ba}", "Accelerometer bias random walk", "θ_{0} ± 3"],
        ["log_{10} *q*_{bg}", "Gyroscope bias random walk", "θ_{0} ± 3"],
        ["log_{10} *r*_{xy}", "GPS horizontal position noise", "θ_{0} ± 2"],
        ["log_{10} *r*_{z}", "GPS vertical position noise", "θ_{0} ± 2"],
        ["log_{10} *r*_{vel}", "GPS velocity noise (unused on iNav-WHU)", "θ_{0} ± 2"],
    ], [36, 76, 34], size=10.5, align=["l", "l", "c"])
    r.p("The starting point θ_{0} is the baseline: the hand-set values. On ETH they come from the flight's "
        "own sensor statistics. On iNav-WHU the IMU noise comes from the first 10 s at rest and the GPS noise "
        "from the receiver's reported accuracy. The search range is centred on each dataset's θ_{0}.")
    r.section("3.6", "How a filter is scored")
    r.p("Accuracy is the horizontal position error against ground truth over the whole drive, degraded "
        "stretches included:")
    r.equation("3.1")
    r.p("Accuracy alone can reward a filter whose stated confidence is wrong. The normalised innovation squared "
        "(NIS) measures that confidence {ref:barshalom}. At each GPS update it compares the innovation "
        "ν (the fix minus the filter's prediction of it) with the covariance *S* the filter expected:")
    r.equation("3.2")
    r.p("For an honest filter the mean NIS equals the number of GPS channels used, dof (6 on ETH, 3 on "
        "iNav-WHU). A much larger value means the filter is overconfident; a much smaller one, underconfident. "
        "The optimizers minimise one score that combines both measures:")
    r.equation("3.3")
    r.p("A filter with mean NIS equal to dof scores its RMSE_{h}; one that is ten times over- or underconfident "
        "scores twice its RMSE_{h}. The logarithm treats over- and underconfidence alike. A run that diverges "
        "scores 10^{6}.")
    r.section("3.7", "Rules for a fair comparison")
    r.bullets([
        "Same filter, same seven parameters, same search range and same score for every optimizer.",
        "Same budget: 1,000 filter runs per trial, scored in batches of 100 on the GPU.",
        "Five trials (random seeds 1 to 5) per optimizer and dataset; each seed is recorded, so any run can be "
        "repeated.",
        "The final best values are re-scored on the CPU reference filter before they are reported.",
    ])
    r.section("3.8", "The optimizers")
    r.p("All five are black-box methods: they see only the score of each candidate, never a gradient. The "
        "settings are summarised in Table 3.4.")
    r.subsection("3.8.1", "Genetic algorithm (GA)")
    r.p("*Primer.* A genetic algorithm {ref:holland} copies natural selection. It keeps a population of "
        "candidates. Better candidates are more likely to be chosen as parents; pairs of parents are blended to "
        "make children, and a few values of each child are changed at random (mutation). The best few "
        "candidates pass to the next generation unchanged (elitism).")
    r.p("*Set-up.* 100 candidates for 10 generations. Parents are chosen by tournaments of three. Children are "
        "made by blend crossover (BLX-0.5) with probability 0.9. Each value mutates with probability 0.2, by "
        "Gaussian noise with a standard deviation of 10 % of its range. The two best candidates are kept. "
        "θ_{0} is one member of the first population.")
    r.subsection("3.8.2", "Particle swarm optimization (PSO)")
    r.p("*Primer.* PSO {ref:kennedy} models a flock. Each particle has a position (a candidate) and a velocity. "
        "At every step the velocity is pulled toward the best point that particle has found and toward the best "
        "point the whole swarm has found. An inertia weight sets how much of the old velocity is kept: a high "
        "weight explores, a low weight settles {ref:shi}.")
    r.p("*Set-up.* 100 particles for 10 iterations. The inertia falls from 0.9 to 0.4; both pull coefficients "
        "are 1.494. Speed is capped at 20 % of each range, and a particle that reaches the edge of the range "
        "stops there. θ_{0} is not in the first swarm.")
    r.subsection("3.8.3", "Differential evolution (DE)")
    r.p("*Primer.* DE {ref:storn} makes a trial point for each member of the population by taking a random "
        "member and adding to it a scaled difference of two others. The trial point then swaps some values with "
        "the current member (crossover), and whichever of the two scores better survives.")
    r.p("*Set-up.* The standard DE/rand/1/bin scheme, with scale factor *F* = 0.7 and crossover rate 0.9. 100 "
        "members: one initial population and nine generations of trials. θ_{0} is one member of the first "
        "population.")
    r.subsection("3.8.4", "Grey wolf optimizer (GWO)")
    r.p("*Primer.* GWO {ref:mirjalili} models the hunting of a wolf pack. The three best candidates, called "
        "alpha, beta and delta, lead. Every other wolf moves to the average of three points, each drawn near one "
        "of the leaders. A control value falls from 2 to 0 during the run, so the pack first ranges widely and "
        "then closes in.")
    r.p("*Set-up.* 100 wolves for 10 generations, with the control value falling linearly. The leaders are the "
        "best of the current pack. θ_{0} is one wolf in the first pack.")
    r.subsection("3.8.5", "Bayesian optimization (BO)")
    r.p("*Primer.* The four methods above use each score once, to rank a population, and then discard it. BO "
        "{ref:jones} keeps every score. It fits a statistical model, a Gaussian process {ref:rasmussen}, that "
        "predicts the score anywhere in the search range and says how sure it is. The next candidates are those "
        "with the largest *expected improvement*: points that the model predicts will score well, or about which "
        "it knows little. This suits problems where each evaluation is costly.")
    r.p("*Set-up.* An initial design of 100 points (θ_{0} and 99 spread by Latin hypercube sampling), then "
        "nine batches of 100. The model uses a Matérn-5/2 kernel with one length scale per parameter and is "
        "fitted to the logarithm of the score. Each batch is chosen from 5,120 candidates, one point at a time; "
        "after each pick the model assumes the point scored its predicted value, so that the next pick goes "
        "elsewhere (the *Kriging believer* {ref:ginsbourger}).")
    r.table("3.4", "Optimizer settings. Every optimizer uses 1,000 evaluations per seed and seeds 1–5",
            ["Optimizer", "Structure", "Main settings", "θ_{0} in start"], [
                ["GA", "100 × 10 generations", "Tournament 3, BLX-0.5 crossover (0.9), mutation 0.2, "
                 "2 elites", "Yes"],
                ["PSO", "100 × 10 iterations", "Inertia 0.9 → 0.4, c_{1} = c_{2} = 1.494, speed cap 20 %",
                 "No"],
                ["DE", "100 × (1 + 9)", "DE/rand/1/bin, *F* = 0.7, CR = 0.9", "Yes"],
                ["GWO", "100 × 10 generations", "Alpha, beta, delta leaders; control value 2 → 0", "Yes"],
                ["BO", "100 + 9 batches of 100", "Gaussian process, Matérn-5/2; log expected improvement; "
                 "Kriging believer", "Yes"],
            ], [17, 36, 72, 21], size=10, align=["l", "l", "l", "c"])
    r.section("3.9", "Computing")
    r.p("GA, PSO, DE and GWO ran on an NVIDIA RTX 4060 laptop GPU: 9.75 h for all four optimizers, five seeds "
        "and three datasets. BO was added later and ran on an RTX 3050 laptop GPU in 3.85 h. The filter uses "
        "64-bit arithmetic and is deterministic, so the change of GPU does not change any score; it does change "
        "the wall-clock time, which section 4.7 corrects for.")

    # Chapter 4
    r.chapter(4, "Results and Discussion")
    r.p("Unless stated otherwise, each number is the mean over five seeds, over the whole drive with the "
        "degraded stretches included. Lower is better for the score *J* and for RMSE_{h}.")
    r.section("4.1", "Before tuning")
    r.p("The baseline θ_{0} handles the noisy stretches poorly and the outage badly. When GPS returned "
        "after the outage, the baseline filter was 71 m off on playground00 and 35 m off on street00. On ETH, "
        "whose IMU runs at only 10 Hz, it was 7.4 km off after 82 s, so its whole-drive RMSE_{h} was 609 m. "
        "The baseline was also overconfident on iNav-WHU: mean NIS 17.4 and 13.2 against an honest value of 3.")
    r.section("4.2", "Final accuracy")
    r.p("Table 4.1 and Figure 4.1 give the result at the end of the budget. Tuning cut RMSE_{h} on playground00 "
        "from 6.58 m to 1.81–1.85 m, a fall of about 72 %, and on street00 from 3.94 m to 2.04–2.29 m. "
        "On ETH it fell from 609 m to 23–40 m. Every tuned filter ended with a mean NIS close to dof.")
    pv = "p vs BO"
    r.table("4.1", "Results after 1,000 evaluations (mean ± standard deviation over five seeds). The last "
            "column is the Mann-Whitney p-value of each optimizer against BO; p < 0.05 marks a difference that "
            "is unlikely to be chance",
            ["Dataset", "Method", "Score *J*", "RMSE_{h} (m)", "Mean NIS", pv], [
                ["ETH", "Baseline", "835.7", "609.29", "2.55", "–"],
                ["", "GA", "29.38 ± 6.50", "25.44 ± 6.94", "9.45", "0.31"],
                ["", "PSO", "28.86 ± 7.84", "24.00 ± 6.62", "8.00", "1.00"],
                ["", "DE", "45.83 ± 15.01", "39.90 ± 15.67", "7.10", "**0.032**"],
                ["", "GWO", "28.62 ± 12.11", "26.06 ± 7.68", "5.24", "1.00"],
                ["", "**BO**", "**27.01 ± 2.79**", "**22.75 ± 2.55**", "5.24", "–"],
                ["playground00", "Baseline", "11.60", "6.582", "17.37", "–"],
                ["", "GA", "1.853 ± 0.011", "1.836 ± 0.029", "3.05", "0.095"],
                ["", "PSO", "1.848 ± 0.024", "1.844 ± 0.024", "2.99", "0.056"],
                ["", "DE", "1.922 ± 0.022", "1.847 ± 0.037", "3.17", "**0.008**"],
                ["", "GWO", "1.845 ± 0.025", "1.834 ± 0.028", "2.98", "0.151"],
                ["", "**BO**", "**1.814 ± 0.028**", "**1.812 ± 0.029**", "3.00", "–"],
                ["street00", "Baseline", "6.475", "3.940", "13.20", "–"],
                ["", "GA", "2.265 ± 0.098", "2.222 ± 0.109", "2.95", "**0.008**"],
                ["", "PSO", "2.063 ± 0.055", "2.059 ± 0.056", "3.01", "1.00"],
                ["", "DE", "2.347 ± 0.152", "2.287 ± 0.144", "3.11", "**0.008**"],
                ["", "**GWO**", "**2.041 ± 0.112**", "**2.037 ± 0.110**", "3.00", "0.151"],
                ["", "BO", "2.073 ± 0.040", "2.066 ± 0.040", "3.00", "–"],
            ], [25, 19, 30, 30, 18, 24], size=10, align=["l", "l", "c", "c", "c", "c"])
    r.figure("4.1", "fig4_1_final_scores.png", "Final score of every seed (markers) and the mean of each "
             "optimizer (black bar). The baseline score is given under each title.")
    r.p("BO had the lowest mean score on ETH and playground00, and GWO on street00. BO also had the smallest "
        "spread on ETH and street00, so its result depended least on the seed. DE was last on every dataset. "
        "With only five seeds, however, few differences are significant: at the end of the budget BO beat DE "
        "on all three datasets and GA on street00, but could not be told apart from PSO or GWO. Among the four "
        "population methods, only two results hold up: DE is worse than GA, PSO and GWO on playground00 "
        "(p = 0.008), and PSO and GWO beat GA and DE on street00.")
    r.section("4.3", "Speed of search")
    r.p("Figure 4.2 shows the best score found so far against the number of evaluations, and Table 4.2 samples "
        "it. GA, PSO, DE and GWO draw the same first 100 points for a given seed, so they are level at 100 "
        "evaluations.")
    r.figure("4.2", "fig4_2_convergence.png", "Best score found so far, mean of five seeds, on a logarithmic "
             "scale. The dashed line is the baseline.")
    r.table("4.2", "Mean best score after k evaluations", ["Dataset", "k", "GA", "PSO", "DE", "GWO", "BO"], [
        ["ETH", "300", "70.8", "45.0", "87.4", "51.7", "**39.3**"],
        ["", "500", "41.3", "35.2", "57.5", "38.0", "**29.0**"],
        ["", "1,000", "29.4", "28.9", "45.8", "28.6", "**27.0**"],
        ["playground00", "300", "2.015", "1.950", "2.122", "2.010", "**1.858**"],
        ["", "500", "1.912", "1.879", "2.055", "1.903", "**1.823**"],
        ["", "1,000", "1.853", "1.848", "1.922", "1.845", "**1.814**"],
        ["street00", "300", "2.657", "2.274", "2.725", "2.402", "2.296"],
        ["", "500", "2.338", "2.192", "2.475", "2.208", "**2.159**"],
        ["", "1,000", "2.265", "2.063", "2.347", "**2.041**", "2.073"],
    ], [28, 14, 21, 21, 21, 21, 20], size=10, align=["l", "c", "c", "c", "c", "c", "c"])
    r.p("BO pulled ahead once its model began to choose the points. On playground00 its mean after 300 "
        "evaluations (1.858) matched what GA, PSO and GWO reached after 1,000, and its lead at 300 and 500 "
        "evaluations was significant against all four (p ≤ 0.016). On ETH its mean after 500 evaluations "
        "matched the final values of GA, PSO and GWO. Its initial design alone was no better than theirs (p ≥ 0.15 "
        "at 100 evaluations), so the gain came from the model. By 1,000 evaluations the others had mostly caught "
        "up.")
    r.p("No optimizer had converged. Most runs were still improving after 800 evaluations, and BO's best point "
        "on iNav-WHU came between evaluation 826 and 995 in 9 of 10 seeds. A larger budget would give lower "
        "scores for all five.")
    r.section("4.4", "Behaviour in the degraded stretches")
    r.p("Most of the gain came from the outage. Figure 4.3 shows the error at the moment GPS returned. On "
        "iNav-WHU the tuned filters bridged the 54–61 s gap on the IMU alone: they ended 0.8–3.8 m off "
        "on playground00 and 3.5–11.6 m off on street00, against 71 m and 35 m for the baseline. Figure 4.4 "
        "shows the effect on the map.")
    r.figure("4.3", "fig4_3_outage_end.png", "Horizontal error when GPS returned after the outage: baseline and "
             "the best seed of each optimizer (logarithmic scale).")
    r.figure("4.4", "fig4_4_map_playground.png", "playground00 on OpenStreetMap: ground truth (black) with the "
             "baseline filter (left, RMSE_{h} 6.58 m) and the best BO filter (right, RMSE_{h} 1.79 m). The "
             "baseline leaves the track in the degraded stretches on the west side.", 140)
    r.p("The tuned filters also smoothed the noisy stretches (Figure 4.5). In the 15 m stretch, where the GPS "
        "itself was about 17 m off, they stayed at 5.7–7.3 m RMSE_{h} against 9.1–10.0 m for the "
        "baseline; in the 5 m stretch, at 1.9–2.2 m against 2.8 m.")
    r.figure("4.5", "fig4_5_sections_street.png", "Horizontal error around the three degraded stretches of "
             "street00 (shaded): baseline (dashed), GA (blue), PSO (orange), DE (green), GWO (red), BO (purple); "
             "grey dots are the GPS fixes.")
    r.p("The gain has a price and a limit. Outside the degraded stretches the tuned iNav-WHU filters were "
        "0.04–0.17 m worse than the baseline (1.16–1.29 m against 1.12 m), because they trust GPS "
        "less. No filter, tuned or not, beat raw GPS there: almost all of the GPS error is a slow bias that a "
        "GPS–IMU filter cannot see.")
    r.p("On ETH the outage dominates everything. It covers 3 % of the drive but nearly all of the error. "
        "Tuning cut the drift from 7.4 km to 50–299 m, but the 10 Hz IMU, which also reads 9.03 m/s² at "
        "rest instead of 9.81 m/s², cannot carry the filter through 82 s. Even the best tuned ETH filter "
        "(16.5 m) is worse than simply holding the last GPS fix through the outage (9.30 m).")
    r.p("A note on the GPS reference: the raw-GPS error quoted by the software draws a straight line across the "
        "outage to the first fix after it, which uses future data. A receiver that holds its last fix scores "
        "9.3–10.2 m over the whole drive, not the 3.1–4.6 m quoted. Against that fair reference, "
        "the tuned iNav-WHU filters (about 2 m) are far better than GPS alone.")
    r.section("4.5", "Is the filter's confidence honest?")
    r.p("Every tuned filter ended with a mean NIS close to dof, but that is what the score asked for, so it "
        "proves little. Table 4.3 splits the NIS of the best runs into updates inside and outside the noisy "
        "stretches.")
    r.table("4.3", "Mean NIS of the best runs, inside and outside the two noisy stretches",
            ["Dataset (dof)", "Whole drive", "Inside stretches", "Outside stretches"], [
                ["ETH (6)", "4.7–13.5", "28–122", "0.55–2.9"],
                ["playground00 (3)", "2.7–3.0", "30–34", "0.07–0.10"],
                ["street00 (3)", "2.9–3.2", "33–36", "0.04–0.08"],
            ], [38, 34, 37, 37], size=10.5)
    r.p("On iNav-WHU the tuned filters are about ten times overconfident inside the noisy stretches and 30 to "
        "75 times underconfident outside them; the average only looks right. A constant *R* cannot match both "
        "a 1 m receiver and a 15 m one, so no optimizer can make this filter consistent in this scenario. All "
        "five optimizers, BO included, show the same split.")
    r.section("4.6", "Do the tuned values carry over?")
    r.p("All the results above use the same drive and the same random noise for tuning and for scoring. To test "
        "the tuned values, the best θ of each optimizer was scored again on three new draws of the "
        "stretch noise (Figure 4.6).")
    r.figure("4.6", "fig4_6_held_out.png", "Whole-drive RMSE_{h} of each optimizer's best θ on the noise "
             "it was tuned on (filled) and on three new noise draws (hollow). ‘base’ is the "
             "baseline θ_{0}.")
    r.bullets([
        "**iNav-WHU: partly.** The tuned values beat the baseline in 29 of 30 new (θ, noise) pairs, but "
        "their error rose by up to 90 %, for example from 1.81 m to 3.42 m. Values tuned on one drive scored "
        "3.1–4.6 m on the other, against about 2.0 m for that drive's own tuning.",
        "**ETH: no.** Scores of 16–21 m on the tuning noise became 68–367 m on new noise. Every ETH "
        "result and every ETH ranking describes one noise draw only.",
        "**Rankings change.** On street00 BO's θ was third on the tuning noise but best on all three new "
        "draws (2.13, 2.30 and 2.52 m). Each point is one θ per optimizer, so this ranks parameter sets, "
        "not optimizers.",
    ])
    r.p("The tuned values are also poorly determined. Several sit on the edge of the search range, and runs "
        "of equal accuracy on playground00 differ in log_{10} *q*_{acc} by more than three units. BO's model "
        "found, from the scores alone, that *r*_{vel} has no effect on iNav-WHU, which has no GPS velocity. The "
        "tuned numbers are working values for one drive that absorb errors the model leaves out; they are not "
        "the sensors' true noise figures.")
    r.section("4.7", "Computing cost")
    r.p("The cost of an evaluation is the same whichever optimizer chose the candidate. The only extra cost is "
        "BO's model, which took 59–85 s per seed. Table 4.4 puts it on the same GPU as the others.")
    r.table("4.4", "Time per seed on the RTX 4060 GPU", ["Dataset", "GA, PSO, DE, GWO", "BO (estimated)",
                                                         "BO overhead"], [
        ["ETH", "1.8 min", "3.0 min", "+72 %"],
        ["playground00", "12.2 min", "13.4 min", "+9 %"],
        ["street00", "12.9 min", "14.0 min", "+9 %"],
    ], [36, 38, 38, 34], size=10.5)
    r.p("BO's model costs about the same whatever the filter costs, so the dearer the filter run, the smaller "
        "BO's share. On iNav-WHU, whose drives are ten times longer in IMU steps, it added only 9 %.")

    # Chapter 5
    r.chapter(5, "Conclusions and Scope for Future Work")
    r.section("5.1", "Conclusions")
    r.bullets([
        "**Tuning Q and R pays where the IMU is good.** On the two iNav-WHU drives, joint tuning let the filter "
        "bridge a one-minute GPS outage and cut whole-drive error from 6.58 m to 1.81 m and from 3.94 m to "
        "2.04 m. Outside the degraded stretches it cost at most 0.17 m.",
        "**Bayesian optimization finds good values in the fewest runs.** It reached in 300–500 evaluations "
        "the scores the others reached in 1,000, and on two of the three drives it varied least between seeds. At the full budget it was "
        "level with PSO and GWO. Its model added 9 % to the run time when filter runs were expensive.",
        "**PSO and GWO are sound choices among the population methods; DE with these settings is the weakest.**",
        "**Five seeds separate few optimizers.** Most rankings were not significant, and some flipped on new "
        "noise.",
        "**The tuned values are specific to the drive and the noise they were tuned on.** They held partly on "
        "iNav-WHU and not at all on ETH, whose 10 Hz IMU cannot bridge an 82 s outage under this model.",
        "**A constant R cannot be honest about both good and bad GPS.** The mean NIS looked right only because "
        "the score asked for it.",
    ], numbered=True)
    r.section("5.2", "Scope for future work")
    r.bullets([
        "Let *R* change during the run, from the receiver's reported accuracy or from the innovations, so that "
        "the filter can be consistent in good and bad GPS alike.",
        "Rank optimizers on noise draws and drives not used for tuning, with more than five seeds.",
        "Drop GPS velocity noise from the search when a receiver gives no velocity, and widen the ranges that "
        "the best values hit.",
        "Add an accelerometer scale factor to the model, or correct the ETH data, before drawing conclusions on "
        "ETH.",
        "Test smaller budgets, where BO's lead should be larger.",
        "Record our own drives with the ESP32, MPU-9250 IMU and u-blox M6 GPS rig built in the first phase, and "
        "repeat the benchmark on them.",
    ])

    # References
    h = d.add_heading(level=1)
    h.paragraph_format.page_break_before = True
    add_rich(h, "References", 16, True)
    r.toc.append((1, "References"))
    for key, _, _, text, complete in REFS:
        para = d.add_paragraph()
        pf = para.paragraph_format
        pf.left_indent = Mm(10)
        pf.first_line_indent = Mm(-10)
        pf.line_spacing = 1.15
        pf.space_after = Pt(6)
        para.alignment = WD_ALIGN_PARAGRAPH.LEFT
        add_rich(para, f"[{REFNUM[key]}]\t{text}", 12)
        pf.tab_stops.add_tab_stop(Mm(10))
        if not complete:
            for run in para.runs[1:]:
                run.font.highlight_color = WD_COLOR_INDEX.YELLOW

    # Appendix A
    h = d.add_heading(level=1)
    h.paragraph_format.page_break_before = True
    add_rich(h, "Appendix A: Program Listing and User Guide", 16, True)
    r.toc.append((1, "Appendix A: Program Listing and User Guide"))
    r.p("All code is in Python. The complete source, the processed data and every result file are on the "
        "accompanying CD and in the project repository. Table A.1 lists the main files.")
    r.table("A.1", "Main program files", ["File", "Purpose"], [
        ["ekf/filter.py", "The 16-state EKF (built on filterpy)"],
        ["ekf/gpu.py", "The same filter run on 100 candidates at once on the GPU"],
        ["ekf/tuning.py", "Decision vector, search range, score and evaluation counter"],
        ["ekf/data.py", "Loads a dataset and sets its starting values θ_{0}"],
        ["GA.py, PSO.py, DE.py, GWO.py, BO.py", "The five optimizers; settings in <name>_config.py"],
        ["main.py", "Prepares the data, runs every optimizer on every dataset, writes all tables and figures"],
        ["make_noisy_gps.py", "Writes the degraded-GPS copy of a dataset"],
        ["data_pipeline/", "Converts raw public datasets to one format"],
        ["plot_response.py, plot_maps.py, plot_sections.py", "Tables, convergence plots, maps and stretch plots"],
        ["report/make_figures.py, report/build_report.py", "The figures and the text of this report"],
    ], [60, 86], size=10, align=["l", "l"])
    r.p("**System requirements.** Python 3.10 or later with the packages in requirements.txt; an NVIDIA GPU with "
        "a CUDA build of PyTorch for the full benchmark (the CPU reference filter runs anywhere, but about 100 "
        "times slower).", before=6)
    r.p("**Running the benchmark.** From the repository root:", keep=True)
    for line in ("pip install -r requirements.txt",
                 "python main.py --plan        # prepare data, show plan",
                 "python main.py               # full benchmark",
                 "python main.py --optimizers BO --datasets eth_outages_s0",
                 "python main.py --plots-only  # rebuild tables, figures"):
        para = d.add_paragraph()
        para.paragraph_format.line_spacing = 1.0
        para.paragraph_format.space_after = Pt(0)
        para.paragraph_format.left_indent = Mm(6)
        run = para.add_run(line)
        run.font.name = "Courier New"
        run.font.size = Pt(10)
    r.p("The run can be stopped and restarted; finished seeds are skipped. Results go to results/outages/, with "
        "one folder per dataset and a summary/ folder for the combined tables and figures.", before=8)

    # Appendix B
    h = d.add_heading(level=1)
    h.paragraph_format.page_break_before = True
    add_rich(h, "Appendix B: Best Parameter Values", 16, True)
    r.toc.append((1, "Appendix B: Best Parameter Values"))
    r.p("Table B.1 gives the best seed of each optimizer on each dataset. All values are log_{10} of the noise "
        "value in the units of Table N.2; RMSE_{h} is in metres.")
    best = [
        ["ETH", "θ_{0}", "609.29", "0.20", "−3.00", "−5.00", "−8.00", "1.00", "1.50", "0.00"],
        ["", "GA (5)", "19.60", "−0.22", "−0.30", "−8.00", "−6.16", "0.77", "0.49", "0.52"],
        ["", "PSO (2)", "16.49", "−0.27", "−1.92", "−2.23", "−6.93", "0.72", "0.13", "−0.36"],
        ["", "DE (2)", "20.33", "−0.26", "−2.20", "−2.20", "−6.90", "0.57", "0.25", "−0.62"],
        ["", "GWO (1)", "16.63", "0.40", "−0.30", "−3.79", "−6.08", "0.30", "1.73", "−0.17"],
        ["", "BO (5)", "20.61", "−0.68", "−0.80", "−7.48", "−6.98", "1.42", "0.99", "−0.44"],
        ["playground00", "θ_{0}", "6.582", "−5.40", "−8.32", "−5.00", "−8.00", "−0.22", "0.30", "–"],
        ["", "GA (3)", "1.828", "−8.40", "−6.73", "−6.78", "−10.28", "0.54", "1.40", "–"],
        ["", "PSO (2)", "1.813", "−6.03", "−6.95", "−5.81", "−10.16", "0.50", "2.17", "–"],
        ["", "DE (3)", "1.802", "−7.27", "−7.11", "−7.90", "−9.43", "1.31", "0.56", "–"],
        ["", "GWO (5)", "1.810", "−5.39", "−6.93", "−8.00", "−9.22", "1.18", "0.53", "–"],
        ["", "BO (2)", "1.792", "−4.70", "−6.82", "−7.42", "−9.16", "1.42", "0.48", "–"],
        ["street00", "θ_{0}", "3.940", "−5.57", "−8.84", "−5.00", "−8.00", "−0.01", "0.47", "–"],
        ["", "GA (4)", "2.161", "−4.05", "−5.84", "−5.94", "−8.80", "1.40", "0.55", "–"],
        ["", "PSO (3)", "1.981", "−4.10", "−5.84", "−7.71", "−8.88", "1.73", "0.52", "–"],
        ["", "DE (1)", "2.094", "−3.18", "−7.47", "−6.73", "−7.69", "1.99", "0.45", "–"],
        ["", "GWO (4)", "1.974", "−4.08", "−5.91", "−6.90", "−8.72", "1.88", "0.51", "–"],
        ["", "BO (3)", "2.010", "−4.17", "−6.16", "−7.06", "−9.85", "1.26", "0.58", "–"],
    ]
    r.table("B.1", "Best θ per optimizer and dataset (seed in brackets). *r*_{vel} is unused on iNav-WHU",
            ["Dataset", "Run", "RMSE_{h}", "*q*_{acc}", "*q*_{gyro}", "*q*_{ba}", "*q*_{bg}", "*r*_{xy}", "*r*_{z}",
             "*r*_{vel}"], best, [20, 18, 15, 13, 13, 13, 14, 13, 13, 14], size=9,
            align=["l", "l"] + ["c"] * 8)

    # Plagiarism report
    h = d.add_heading(level=1)
    h.paragraph_format.page_break_before = True
    add_rich(h, "Plagiarism Report", 16, True)
    r.toc.append((1, "Plagiarism Report"))
    r.p("[[Attach the self-attested similarity report here. Annexure I requires a similarity index below 10 %.]]")

    # fill the contents pages now that every heading and caption is known
    fill(r, toc_anchor, lambda: r.contents(
        [(1, "Certificate"), (1, "Acknowledgement"), (1, "Abstract"), (1, "List of Figures"),
         (1, "List of Tables"), (1, "Nomenclature and Abbreviations")] +
        [e for e in r.toc if e[1] not in ("Certificate", "Acknowledgement", "Abstract", "List of Figures",
                                           "List of Tables", "Nomenclature and Abbreviations")]))
    fill(r, lof_anchor, lambda: r.caption_list("Figure", r.figures))
    fill(r, lot_anchor, lambda: r.caption_list("Table", [t for t in r.tables if not t[0].startswith("N")]))
    return r


def fill(r, anchor, writer):
    """Run writer() (which appends paragraphs at the end) and move its paragraphs to the anchor."""
    body = r.doc.element.body
    before = len(body)
    sectpr = body[-1]
    writer()
    new = [el for el in list(body)[before - 1:] if el is not sectpr]
    for el in new:
        anchor._p.addprevious(el)
    anchor._p.getparent().remove(anchor._p)


# ------------------------------------------------------------------ pages and PDF
def to_pdf(docx_path, outdir):
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(outdir), str(docx_path)],
                   check=True, capture_output=True)
    return Path(outdir) / (Path(docx_path).stem + ".pdf")


def roman(n):
    vals = [(10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")]
    s = ""
    for v, c in vals:
        while n >= v:
            s += c
            n -= v
    return s


FRONT = {"Certificate", "Acknowledgement", "Abstract", "List of Figures", "List of Tables",
         "Nomenclature and Abbreviations"}


def find_pages(pdf, report):
    text = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True).stdout
    pages = [p.splitlines() for p in text.split("\f")]

    def clean(line):
        return re.sub(r"\s+", " ", line).strip()

    def locate(key, prefix=False, start=1):
        for i, lines in enumerate(pages[start - 1:], start=start):
            for line in lines:
                c = clean(line)
                if "...." in c or ". . ." in c:
                    continue
                if prefix and c.startswith(key):
                    return i
                # a long heading may wrap: accept its first line
                if not prefix and (c == key or (len(c) > 20 and key.startswith(c))):
                    return i
        return None

    body_start = locate("Chapter 1: Introduction")
    found, missing = {}, []

    def label(phys):
        return str(phys - body_start + 1) if phys >= body_start else roman(phys - 1)

    for _, text_ in [(1, "Certificate"), (1, "Acknowledgement"), (1, "Abstract"), (1, "List of Figures"),
                     (1, "List of Tables"), (1, "Nomenclature and Abbreviations")] + report.toc:
        in_body = text_ not in FRONT
        p = locate(text_, start=body_start if in_body else 1)
        if p is None:
            missing.append(text_)
        else:
            found[text_] = label(p)
    for kind, items in (("Figure", report.figures), ("Table", report.tables)):
        for num, _ in items:
            if num.startswith("N"):
                continue
            key = f"{kind} {num}:"
            p = locate(key, prefix=True, start=body_start)
            if p is None:
                missing.append(key)
            else:
                found[key] = label(p)
    return found, missing, len(pages) - 1


def main():
    render_equations()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        pages = None
        for attempt in range(3):
            rep = build(pages)
            path = tmp / "BTP_Report.docx"
            rep.doc.save(path)
            pdf = to_pdf(path, tmp)
            new_pages, missing, n = find_pages(pdf, rep)
            if missing:
                print("not found in PDF:", missing)
            if new_pages == pages:
                break
            pages = new_pages
        rep.doc.save(OUT_DOCX)
        pdf = to_pdf(OUT_DOCX, OUT_DOCX.parent)
        print(f"wrote {OUT_DOCX} and {pdf} ({n} pages, {attempt + 1} passes)")


if __name__ == "__main__":
    main()
