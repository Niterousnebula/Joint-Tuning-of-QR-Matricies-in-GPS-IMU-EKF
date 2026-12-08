"""Build the BTP report (Word and PDF) in the NSUT format of Annexures I and III.

Run from the repository root, after report/make_figures.py:
    python report/build_report.py
Needs python-docx, matplotlib and LibreOffice (soffice) for the PDF and the page numbers.

Format (Annexure I): A4; margins 25 mm top, bottom and right, 37 mm left; 12 pt text at 1.5 line
spacing; page numbers at the bottom centre, roman from the Certificate, arabic from Chapter 1;
figures, tables and equations numbered by chapter; references numbered, listed by year and then
alphabetically within a year.
Layout of the front matter and chapters (Annexure III, Index): Candidate(s) Declaration, Certificate,
Acknowledgments, Abstract, Index, lists of figures, tables and algorithms; four chapters (Introduction and
Literature Review; Mathematical Modeling/Experimental Methods and Materials; Results and Discussion;
Conclusions and Scope for Future Work); References, Appendix, Plagiarism Report.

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
PLAG = ROOT / "report" / "plagiarism"
OUT_DOCX = ROOT / "report" / "BTP_Report.docx"
FONT = "Times New Roman"
TEXT_WIDTH_MM = 210 - 37 - 25

TITLE = ("Optimization-Based Joint Tuning of the Process and Measurement Noise Covariances (Q, R) "
         "in a GPS/IMU Extended Kalman Filter")

# ------------------------------------------------------------------ references
# (key, year, sort name, text, complete). Numbered by year, then alphabetically within a year
# (Annexure I, option b). complete=False marks entries whose venue details still have to be added;
# they are highlighted in the document.
REFS = [
    ("mann", 1947, "Mann", 'Mann, H.B., and Whitney, D.R., 1947, "On a test of whether one of two random variables is '
     'stochastically larger than the other," Annals of Mathematical Statistics, v 18, N. 1, pp 50-60.', True),
    ("holm", 1979, "Holm", 'Holm, S., 1979, "A simple sequentially rejective multiple test procedure," Scandinavian '
     "Journal of Statistics, v 6, N. 2, pp 65-70.", True),
    ("newson", 2009, "Newson", 'Newson, P., and Krumm, J., 2009, "Hidden Markov map matching through noise and '
     'sparseness," Proceedings of the 17th ACM SIGSPATIAL International Conference on Advances in Geographic '
     "Information Systems, Seattle, pp 336-343.", True),
    ("osm", 2026, "OpenStreetMap", "OpenStreetMap contributors, 2026, OpenStreetMap road data, "
     "https://www.openstreetmap.org, Open Database License.", True),
    ("kalman", 1960, "Kalman", 'Kalman, R.E., 1960, "A new approach to linear filtering and prediction problems," '
     "Journal of Basic Engineering, v 82, N. 1, pp 35-45.", True),
    ("holland", 1975, "Holland", "Holland, J.H., 1975, Adaptation in Natural and Artificial Systems. "
     "University of Michigan Press, Ann Arbor.", True),
    ("kennedy", 1995, "Kennedy", 'Kennedy, J., and Eberhart, R., 1995, "Particle swarm optimization," Proceedings of '
     "the IEEE International Conference on Neural Networks, Perth, v 4, pp 1942-1948.", True),
    ("storn", 1997, "Storn", 'Storn, R., and Price, K., 1997, "Differential evolution: a simple and efficient '
     'heuristic for global optimization over continuous spaces," Journal of Global Optimization, v 11, N. 4, '
     "pp 341-359.", True),
    ("shi", 1998, "Shi", 'Shi, Y., and Eberhart, R., 1998, "A modified particle swarm optimizer," Proceedings of the '
     "IEEE International Conference on Evolutionary Computation, Anchorage, pp 69-73.", True),
    ("barshalom", 2001, "Bar-Shalom", "Bar-Shalom, Y., Li, X.R., and Kirubarajan, T., 2001, Estimation with "
     "Applications to Tracking and Navigation. John Wiley & Sons, New York.", True),
    ("agarwal2016", 2016, "Agarwal", 'Agarwal, V., 2016, "An extended Kalman filter for real time estimation and '
     'control of Omni robot with stochastic noise."', False),
    ("rana2018", 2018, "Rana", 'Rana, R., Gaur, Agarwal, V., and Parthasarathy, H., 2018, "An efficient unscented '
     'Kalman filter for joint angles estimation and control of Omni bundle with noise."', False),
    ("rana2019", 2019, "Rana", 'Rana, R., Gaur, Agarwal, V., and Parthasarathy, H., 2019, "Tremor estimation and '
     'removal in robot-assisted surgery using Lie groups and EKF."', False),
    ("rana2021", 2021, "Rana", 'Rana, R., et al., 2021, "Estimation of robot states with Poisson process based on '
     'EKF approximate of Kushner filter."', False),
    ("goswami", 2011, "Goswami", 'Goswami, B., et al., 2011, "Predictive performance metrics for offline noise '
     'covariance tuning in Kalman filters."', False),
    ("mirjalili", 2014, "Mirjalili", 'Mirjalili, S., Mirjalili, S.M., and Lewis, A., 2014, "Grey wolf optimizer," '
     "Advances in Engineering Software, v 69, pp 46-61.", True),
    ("sola", 2017, "Sola", 'Solà, J., 2017, "Quaternion kinematics for the error-state Kalman filter," '
     "arXiv preprint arXiv:1711.02508.", True),
    ("zhang", 2020, "Zhang", 'Zhang, and Atia, 2020, "An efficient tuning framework for Kalman filter parameter '
     'optimization using design of experiments and genetic algorithms."', False),
    ("elgizawy", 2024, "El-Gizawy", 'El-Gizawy, et al., 2024, "Extended Kalman filter fine-tuning using downhill '
     'simplex for RISS/GPS integrated navigation."', False),
    ("jibia", 2024, "Jibia", 'Jibia, 2024, "A comparison between conventional and particle swarm optimization '
     '(PSO)-based Kalman filter for aircraft position tracking."', False),
    ("tavares", 2024, "Tavares", 'Tavares Jr., and Oliveira, 2024, "A novel approach for extended Kalman filter '
     'tuning in INS/GNSS integration using Monte Carlo simulation."', False),
    ("yuan", 2024, "Yuan", 'Yuan, et al., 2024, "An improved Kalman filter algorithm for tightly GNSS/INS '
     'integrated navigation system."', False),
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
    "2.1": r"$\omega_m = \omega + b_g + n_g, \qquad f_m = f + b_a + n_a$",
    "2.2": r"$\dot{p} = v, \qquad \dot{v} = R(q)\,(f_m - b_a) + g$",
    "2.3": r"$\dot{q} = \frac{1}{2}\, q \otimes (\omega_m - b_g)$",
    "2.4": r"$\dot{b}_a = w_{ba}, \qquad \dot{b}_g = w_{bg}$",
    "2.5": r"$\mathrm{RMSE}_h = \sqrt{\dfrac{1}{N}\sum_{i=1}^{N}\left[(e_i-\hat{e}_i)^2 + (n_i-\hat{n}_i)^2\right]}$",
    "2.6": r"$\mathrm{NIS}_k = \nu_k^{\mathsf{T}}\, S_k^{-1}\, \nu_k, \qquad S_k = H P^{-}_{k} H^{\mathsf{T}} + R$",
    "2.7": r"$J(\theta) = \mathrm{RMSE}_h(\theta)\,\left(1 + \left|\log_{10}\dfrac{\overline{\mathrm{NIS}}(\theta)}{\mathrm{dof}}\right|\right)$",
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
        self.algorithms = []  # (number, caption)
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

    def algorithm(self, num, caption, lines):
        """A boxed step list. lines: (indent level, text); steps are numbered 1, 2, ..."""
        cap = self.doc.add_paragraph(style="Caption")
        cap.paragraph_format.space_after = Pt(4)
        cap.paragraph_format.keep_with_next = True
        add_rich(cap, f"**Algorithm {num}:** {caption}", 11)
        self.algorithms.append((num, caption))
        t = self.doc.add_table(rows=1, cols=1)
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        t.columns[0].width = Mm(TEXT_WIDTH_MM - 4)
        cell = t.rows[0].cells[0]
        cell.width = Mm(TEXT_WIDTH_MM - 4)
        no_split(t.rows[0])
        step = 0
        for i, (level, text) in enumerate(lines):
            para = cell.paragraphs[0] if i == 0 else cell.add_paragraph()
            para.alignment = WD_ALIGN_PARAGRAPH.LEFT
            para.paragraph_format.line_spacing = 1.15
            para.paragraph_format.space_after = Pt(2)
            para.paragraph_format.space_before = Pt(2)
            para.paragraph_format.left_indent = Mm(6 * max(level, 0))
            if level >= 0:
                step += 1
                text = f"{step}.  {text}"
            add_rich(para, text, 11)
        spacer = self.doc.add_paragraph()
        spacer.paragraph_format.space_after = Pt(4)
        spacer.paragraph_format.line_spacing = 1.0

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
        """The Index, as in Annexure III: front matter in capitals; for each chapter a bold CHAPTER line
        with its page range, then the title in capitals and the sections; then the bold closing items."""
        for i, (level, text) in enumerate(entries):
            page = self.pages.get(text, "00")
            if level == 1 and text.startswith("Chapter "):
                num, title = text[len("Chapter "):].split(": ", 1)
                end = "00"
                for nxt_level, nxt_text in entries[i + 1:]:
                    if nxt_level == 1:
                        nxt = self.pages.get(nxt_text, "00")
                        end = str(int(nxt) - 1) if nxt.isdigit() else "00"
                        break
                self._leader_line(f"CHAPTER {num}", f"{page}-{end}", bold=True)
                self._leader_line(title.upper(), page)
            elif level == 1:
                self._leader_line(text.upper(), page, bold=text not in FRONT)
            else:
                self._leader_line(text, page)

    def caption_list(self, kind, items):
        """List of figures, tables or algorithms, grouped by chapter as in Annexure III."""
        groups = {}
        for num, caption in items:
            if num.startswith("N"):
                continue
            chap = num.split(".")[0]
            groups.setdefault(f"CHAPTER {chap}" if chap.isdigit() else "APPENDIX", []).append((num, caption))
        for k, (label, group) in enumerate(groups.items()):
            self.p(label, WD_ALIGN_PARAGRAPH.LEFT, bold=True, before=12 if k else 6, after=2, keep=True)
            for num, caption in group:
                short = caption.split(". ")[0].rstrip(".")
                shown = {"Figure": f"Fig {num} {short}", "Table": f"TABLE {num}: {short}",
                         "Algorithm": f"Algorithm {num}: {short}"}[kind]
                self._leader_line(shown, self.pages.get(f"{kind} {num}:", "00"))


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

    # ---------------- front matter, roman numbers from the Candidate(s) Declaration (Annexure III)
    sec = d.add_section(WD_SECTION.NEW_PAGE)
    set_margins(sec)
    page_number_format(sec, "lowerRoman", 1)
    # add_section copied the cover's footer reference; drop it so this section gets its own footer
    sec.footer.is_linked_to_previous = True
    sec.footer.is_linked_to_previous = False
    fp = sec.footer.paragraphs[0]
    fp.alignment = W.CENTER
    add_field(fp, "PAGE")

    r.front_heading("Candidate(s) Declaration")
    r.p("We, Anish Verma (2023UME4018), Adrishikhar Deka (2023UME4026), Raghav Anthwal (2023UME4095) and Sanvi "
        "Shokeen (2023UME4125), students of the B. Tech. programme in Mechanical Engineering at Netaji Subhas "
        f"University of Technology, New Delhi, declare that the report entitled “{TITLE}” is our own work, carried "
        "out under the supervision of Dr Vijayant Agarwal. It is submitted in partial fulfillment of the "
        "requirements for the B. Tech. degree and has not been submitted elsewhere for any degree or diploma. "
        "The work of others that we have used is acknowledged in the text and in the list of references.")
    r.p("", after=36)
    for n, roll in names:
        r.p(f"{n} ({roll})", W.RIGHT, after=0)
    r.p("Date: ____________", W.LEFT, before=24, after=0)
    r.p("Place: New Delhi", W.LEFT)
    r.page_break()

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

    r.front_heading("Acknowledgments")
    r.p("We thank our supervisor, Dr Vijayant Agarwal, for his guidance throughout this project, for the time "
        "he gave to our questions, and for pushing us to test our claims before making them.")
    r.p("We thank the Department of Mechanical Engineering, NSUT, for the facilities used in this work. We also "
        "thank the teams that recorded and published the iNav-WHU dataset, without whose ground "
        "truth this study could not have been done, and the OpenStreetMap contributors, whose road map gave "
        "the reference for our own drives.")
    r.p("", after=36)
    r.p("Anish Verma  Adrishikhar Deka  Raghav Anthwal  Sanvi Shokeen", W.CENTER)
    r.page_break()

    r.front_heading("Abstract")
    r.p("A GPS/IMU Kalman filter depends on two matrices: the process noise Q, which sets how far it "
        "trusts the inertial sensors, and the measurement noise R, which sets how far it trusts GPS. They are "
        "usually set by hand. This project tunes both together, offline, with four optimizers: a genetic "
        "algorithm, particle swarm optimization, differential evolution and the grey wolf optimizer. Each "
        "tunes up to seven noise values of one 16-state extended Kalman filter, with 1,000 filter runs per "
        "trial and ten trials. Five drives were used: two public drives with degraded GPS and three car drives "
        "from our own low-cost rig. Tuning cut horizontal error on every drive: from 6.58 m to 1.82 m and "
        "from 3.94 m to 2.07 m on the public drives, and by 14 to 24 % on the cars. Particle swarm "
        "optimization and the grey wolf optimizer did best; differential evolution did worst.")
    r.p("**Keywords:** extended Kalman filter; GPS/IMU fusion; noise covariance tuning; metaheuristic "
        "optimization; GPS outage; low-cost sensor rig", W.LEFT, before=12)
    r.page_break()

    r.front_heading("Index")
    toc_anchor = d.add_paragraph()           # contents are inserted here once the body is known
    r.page_break()
    r.front_heading("List of Figures")
    lof_anchor = d.add_paragraph()
    r.page_break()
    r.front_heading("List of Tables")
    lot_anchor = d.add_paragraph()
    r.page_break()
    r.front_heading("List of Algorithms")
    loa_anchor = d.add_paragraph()
    r.page_break()

    r.front_heading("Nomenclature and Abbreviations")
    r.table("N.1", "Abbreviations", ["Abbreviation", "Meaning"], [
        ["CAD", "Computer-aided design"],
        ["CPU / GPU", "Central / graphics processing unit"],
        ["DE", "Differential evolution"],
        ["EKF", "Extended Kalman filter"],
        ["ENU", "East, north, up local frame"],
        ["GA", "Genetic algorithm"],
        ["GNSS / GPS", "Global navigation satellite system / Global Positioning System"],
        ["GWO", "Grey wolf optimizer"],
        ["HMM", "Hidden Markov model"],
        ["I2C", "Inter-integrated circuit bus"],
        ["IMU", "Inertial measurement unit (accelerometer and gyroscope)"],
        ["NIS", "Normalised innovation squared"],
        ["OSM", "OpenStreetMap"],
        ["PCB", "Printed circuit board"],
        ["PLA", "Polylactic acid"],
        ["PSO", "Particle swarm optimization"],
        ["RMSE", "Root mean square error"],
        ["UART", "Universal asynchronous receiver-transmitter"],
    ], [40, 106], size=10.5, align=["l", "l"])
    r.table("N.2", "Symbols", ["Symbol", "Meaning", "Unit"], [
        ["dof", "Number of GPS channels used in each update (3 on iNav-WHU, 5 on the cars)", "none"],
        ["*b*_{a}, *b*_{g}", "Accelerometer and gyroscope biases", "m/s², rad/s"],
        ["*e*, *n*", "East and north position", "m"],
        ["*f*", "Specific force measured by the accelerometers", "m/s²"],
        ["*g*", "Gravity vector in the navigation frame", "m/s²"],
        ["*F*, *H*", "Jacobians of the motion model and of the GPS measurement", "none"],
        ["*J*", "Optimizer score, equation (2.7)", "m"],
        ["*K*", "Kalman gain", "none"],
        ["*p*, *v*", "Position and velocity in the navigation frame", "m, m/s"],
        ["*q*, *R*(*q*)", "Attitude quaternion and its rotation matrix", "none"],
        ["*N*", "Number of ground-truth samples in a drive", "none"],
        ["*P*", "State error covariance", "none"],
        ["*Q*", "Process noise covariance", "none"],
        ["*q*_{acc}, *q*_{gyro}", "Accelerometer and gyroscope white-noise densities", "(m/s²)²·s, (rad/s)²·s"],
        ["*q*_{ba}, *q*_{bg}", "Random-walk densities of the accelerometer and gyroscope biases",
         "(m/s²)²/s, (rad/s)²/s"],
        ["*R*", "Measurement (GPS) noise covariance", "none"],
        ["*r*_{xy}, *r*_{z}, *r*_{vel}", "GPS horizontal, vertical and velocity noise variances", "m², m², (m/s)²"],
        ["RMSE_{h}", "Horizontal position RMSE over the whole drive, equation (2.5)", "m"],
        ["*S*", "Innovation covariance", "none"],
        ["*θ*", "Decision vector: log_{10} of up to seven noise values", "none"],
        ["*θ*_{0}", "Hand-set starting values of *θ* (the baseline)", "none"],
        ["*ω*", "Angular rate of the body, measured by the gyroscopes", "rad/s"],
        ["*ν*", "Innovation: GPS fix minus the filter’s prediction of it", "m, m/s"],
        ["*σ*", "Standard deviation", "as quantity"],
        ["Superscript −", "Predicted value, before the GPS update", "none"],
        ["Subscript *k*", "Time step", "none"],
    ], [34, 82, 30], size=10.5, align=["l", "l", "l"])

    # ---------------- body, arabic numbers from Chapter 1
    sec = d.add_section(WD_SECTION.NEW_PAGE)
    set_margins(sec)
    page_number_format(sec, "decimal", 1)

    # ================= Chapter 1
    h = d.add_heading(level=1)
    add_rich(h, "Chapter 1: Introduction and Literature Review", 16, True)
    r.toc.append((1, "Chapter 1: Introduction and Literature Review"))
    r.section("1.1", "Motivation")
    r.subsection("1.1.1", "Background")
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
    r.subsection("1.1.2", "Why Q and R matter")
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
    r.subsection("1.1.3", "How Q and R are tuned")
    r.p("Published methods fall into four groups (Table 1.1). They differ in whether *Q* and *R* are estimated "
        "from sensor data, searched for, or replaced by a learned model.")
    r.table("1.1", "Families of Q/R tuning methods", ["Family", "How it works", "Strength", "Weakness"], [
        ["Statistical", "Noise estimated from sensor data (Allan variance, Monte Carlo) {ref:zhang,tavares}",
         "Simple, cheap, easy to interpret", "Fixed values fail when conditions change"],
        ["Metaheuristic", "GA, PSO, DE, GWO and hybrids search Q/R and score each by filter error "
         "{ref:zhang,najjarnasab,malabo,jibia}", "Handle rough search spaces; no manual tuning",
         "Many filter runs; may stop early on a poor solution"],
        ["Adaptive filtering", "Updates Q/R during operation from the innovations {ref:yuan,zhou}",
         "Adapts in real time", "Can lose consistency; harder to interpret"],
        ["Learned filtering", "A neural network learns the filter gain {ref:shen}",
         "Captures complex patterns", "Black box; little physical meaning"],
    ], [27, 55, 32, 32], size=10, align=["l", "l", "l", "l"])
    r.subsection("1.1.4", "Optimizer-based tuning")
    r.p("Zhang and Atia {ref:zhang} combined design of experiments with a genetic algorithm to tune a Kalman "
        "filter. Najjarnasab and Salarieh {ref:najjarnasab} tuned the process noise of an INS/GNSS filter with a "
        "hybrid of PSO and GA. Malabo and Gerardo {ref:malabo} used PSO to tune an unscented Kalman filter for "
        "inertial GPS fusion, and Jibia {ref:jibia} compared a PSO-tuned filter with a conventional one for "
        "aircraft tracking. El-Gizawy et al. {ref:elgizawy} used the downhill simplex method, and Tavares Jr. "
        "and Oliveira {ref:tavares} used Monte Carlo simulation.")
    r.p("Goswami et al. {ref:goswami} discussed which metrics should judge an offline-tuned filter.")
    r.subsection("1.1.5", "Work done earlier at NSUT")
    r.p("Kalman filtering has been studied at NSUT before. Table 1.2 "
        "lists the earlier work on the extended Kalman filter (EKF) and the unscented Kalman filter (UKF).",
        keep=True)
    r.table("1.2", "Earlier work at NSUT on Kalman filtering", ["Filter", "Authors and title", "Year"], [
        ["EKF", "Agarwal {ref:agarwal2016}, “An Extended Kalman Filter for Real Time Estimation and Control of "
         "Omni Robot with Stochastic Noise”", "2016"],
        ["EKF", "Rana et al. {ref:rana2019}, “Tremor Estimation and Removal in Robot-Assisted Surgery Using Lie "
         "Groups and EKF”", "2019"],
        ["EKF", "Rana et al. {ref:rana2021}, “Estimation of Robot States with Poisson Process Based on EKF "
         "Approximate of Kushner Filter”", "2021"],
        ["UKF", "Rana et al. {ref:rana2018}, “An Efficient Unscented Kalman Filter for Joint Angles Estimation "
         "and Control of Omni Bundle with Noise”", "2018"],
    ], [18, 116, 14], size=10, align=["l", "l", "c"])
    r.p("These papers apply the EKF and the UKF to the estimation of robot states under stochastic noise: an "
        "omni-directional robot and its joint angles, hand tremor in robot-assisted surgery, and states driven by "
        "a Poisson process. This project follows the same line of work on the EKF but takes up a different "
        "question: how the process and measurement noise of a GPS/IMU filter for a vehicle can be chosen by "
        "numerical optimization.")
    r.section("1.2", "Key Challenges")
    r.p("The review shows three gaps in the literature. They are also the main challenges of this project:",
        keep=True)
    r.bullets([
        "**No controlled comparison.** Most studies test one optimizer against a weak or different baseline. "
        "Few compare several optimizers on the same filter, the same data and the same parameters.",
        "**Little testing of robustness.** Most report one solution on one trajectory, with no spread across "
        "seeds and no check on unseen data.",
        "**Q and R tuned apart.** Many studies tune only *Q* or only *R*, although the filter depends on their "
        "ratio.",
    ])
    r.section("1.3", "Problem Addressed in the Report")
    r.p("Tune the process noise *Q* and the measurement noise *R* of a fixed 16-state GPS/IMU extended Kalman "
        "filter jointly and offline, with four optimizers (GA, PSO, DE and GWO) under identical conditions, "
        "and compare them on accuracy against ground truth, on how quickly they find good values, on their "
        "spread across random seeds and on computing cost.")
    r.p("The objectives were:", keep=True)
    r.bullets([
        "to build one fixed 16-state GPS/IMU EKF and a fair test bench in which every optimizer tunes the "
        "same parameters, with the same score and the same budget;",
        "to tune *Q* and *R* jointly, offline, with four optimizers: a genetic algorithm (GA), particle swarm "
        "optimization (PSO), differential evolution (DE) and the grey wolf optimizer (GWO);",
        "to compare them on accuracy, speed of search, spread across random seeds and computing cost, on two "
        "public drives with degraded GPS and three car drives recorded with our own sensor rig;",
        "to include a consistency term, the normalised innovation squared, in the score.",
    ])
    r.section("1.4", "Approach to the Problem and Organization of the Report")
    r.p("Each optimizer proposes a set of noise values, the filter runs over a recorded drive with those values, "
        "and the run is scored against ground truth. The score goes back to the optimizer, which proposes the "
        "next set. Only the optimizer changes between experiments. The filter, the data, the score and the "
        "budget stay fixed.")
    r.p("Chapter 2 describes the methods and materials: IMU kinematics, the filter, the data, the sensor rig, the "
        "score and the four optimizers. Chapter 3 gives the results and discusses them. Chapter 4 draws the conclusions, "
        "reviews the contributions and lists future work. The Appendix describes the software and how to run it "
        "(A) and lists the best parameter values found (B).")

    # ================= Chapter 2
    r.chapter(2, "Mathematical Modeling/Experimental Methods and Materials")
    r.p("Each optimizer proposes a set of noise values, the filter runs over the whole recorded drive with "
        "those values, and the run is scored against ground truth. The score goes back to the optimizer, which "
        "proposes the next set. Figure 2.1 shows the loop and Algorithm 2.1 states it step by step.")
    r.figure("2.1", "fig3_1_tuning_loop.png", "The tuning loop. One evaluation is one complete EKF run over a "
             "recorded drive.", 140)
    r.algorithm("2.1", "The tuning loop for one optimizer, one drive and one random seed", [
        (-1, "**Input:** a recorded drive, the starting values θ_{0}, the search range, the optimizer and a "
             "budget of 1,000 evaluations."),
        (0, "Draw the first population of candidates θ, with θ_{0} as one member."),
        (0, "**repeat**"),
        (1, "**for** each new candidate θ **do**"),
        (2, "Build *Q* and *R* from θ and run the EKF over the whole drive."),
        (2, "Compute RMSE_{h} and the score *J*(θ) (equation 2.7)."),
        (1, "The optimizer builds the next population from the scores."),
        (0, "**until** the 1,000 evaluations are used."),
        (0, "Re-score the best θ on the CPU reference filter and report it."),
    ])
    r.section("2.1", "Basic IMU Kinematics")
    r.p("An IMU holds three gyroscopes and three accelerometers fixed to the vehicle. The gyroscopes measure the "
        "rate at which the body turns, ω, in body axes. The accelerometers measure specific force, *f*: the "
        "acceleration of the body minus gravity, also in body axes. A parked IMU therefore reads 1 g upward, "
        "not zero. Each reading also carries a slowly drifting bias, *b*, and white noise, *n*:")
    r.equation("2.1")
    r.p("The filter works in a local east, north, up frame. The attitude of the body is a unit quaternion *q*, "
        "and *R*(*q*) is the matrix that turns a body vector into that frame. A quaternion has four numbers and "
        "no singular angle, whereas roll, pitch and yaw lock up when the vehicle pitches to 90°. Three steps "
        "turn the readings into motion. The gyroscope rate, with its bias removed, turns the attitude. The "
        "corrected specific force is rotated into the navigation frame and gravity *g* = (0, 0, −9.81) m/s² is "
        "added, which gives acceleration. Integrating acceleration gives velocity, and integrating velocity "
        "gives position:", keep=True)
    r.equation("2.2")
    r.equation("2.3")
    r.p("In equation (2.3) the corrected rate is treated as a quaternion with zero scalar part and ⊗ is the "
        "quaternion product. The biases are not known. They are modelled as random walks, which means that "
        "each one is moved by its own small white noise:")
    r.equation("2.4")
    r.p("These equations show why a GPS is needed. Every error is integrated along with the signal. A constant "
        "accelerometer bias of 0.01 m/s² grows into a velocity error of 0.6 m/s after one minute and a "
        "position error of 18 m. A gyroscope bias tilts the estimated attitude, and a tilt of 0.01 rad leaves "
        "0.1 m/s² of gravity in the acceleration, which is integrated in the same way. The filter can estimate "
        "the biases only while GPS is there to compare against. When GPS is lost, the biases it has learnt "
        "decide how far the position drifts.")
    r.section("2.2", "The Filter")
    r.p("The filter has 16 states: position (3), velocity (3), attitude as a unit quaternion (4), accelerometer "
        "bias (3) and gyroscope bias (3). Every IMU sample applies equations (2.2) to (2.4) over one time step "
        "and moves the covariance forward by equation (1.1). Every GPS fix drives an update with position and, "
        "where the receiver gives it, velocity. The quaternion handling follows Solà {ref:sola}. The covariance "
        "algebra comes from the open-source *filterpy* library. A fix that the vehicle could not have reached "
        "since the last accepted fix is discarded, and the filter keeps its IMU prediction.")
    r.p("*Q* is built from four noise densities, one for each noise source in equations (2.1) and (2.4). "
        "The accelerometer noise enters the velocity, turned by *R*(*q*). The gyroscope noise enters the "
        "attitude. The two bias noises enter the biases. Position gets noise only through velocity. Each density "
        "is multiplied by the time step, so the tuned values do not depend on the IMU rate. *R* is diagonal, "
        "with one value each for horizontal position, vertical position and velocity. These seven numbers are "
        "what the optimizers tune.")
    r.p("To make 1,000 runs per trial affordable, a second copy of the filter runs on a GPU and scores 1,000 "
        "candidates at once, the ten trials of an optimizer side by side. On every drive it agreed with the CPU "
        "version to within 10^{−6}. Every number in Chapter 3 was recomputed on the CPU version.")
    r.section("2.3", "Datasets and Test Scenarios")
    r.subsection("2.3.1", "Public drives")
    r.p("A data pipeline converted 93 public recordings into one format. Only three had IMU, GPS and an "
        "accurate reference trajectory over the same time. Two of them, the iNav-WHU drives {ref:inavwhu}, are "
        "used here. The third was dropped because its IMU drifts too far in an outage of this length for the "
        "result to mean anything. To the two public drives we added three car drives recorded with our own "
        "sensor rig (Table 2.1).")
    r.table("2.1", "Datasets used", ["Dataset", "Platform", "IMU", "GPS", "Length"], [
        ["playground00 {ref:inavwhu}", "Ground vehicle", "ADIS16465, 200 Hz", "u-blox F9P, 1 Hz, position",
         "1,327 s"],
        ["street00 {ref:inavwhu}", "Ground vehicle", "ADIS16465, 200 Hz", "u-blox F9P, 1 Hz, position",
         "1,401 s"],
        ["carA (own rig)", "Car", "MPU-9250, 100 Hz", "u-blox M6, 0.5 Hz, position and velocity",
         "552 s, 6.7 km"],
        ["carB (own rig)", "Car", "MPU-9250, 100 Hz", "u-blox M6, 0.5 Hz, position and velocity",
         "450 s, 4.2 km"],
        ["carC (own rig)", "Car", "MPU-9250, 100 Hz", "u-blox M6, 0.5 Hz, position and velocity",
         "414 s, 3.7 km"],
    ], [32, 26, 30, 36, 22], size=10, align=["l", "l", "l", "l", "c"])
    r.subsection("2.3.2", "The degraded-GPS scenario")
    r.p("Raw GPS on the iNav-WHU drives is good to about 1 m, so tuning on it alone would test little. Each "
        "drive keeps its own raw GPS, but three stretches of 76.2 m (250 ft) of travel, centred at 25 %, 50 % "
        "and 75 % of the path, are degraded. About 5 m of random error is added to the first, about 15 m to the "
        "second, and the third has no GPS at all (Figure 2.2, Table 2.2). The filter is not told when GPS "
        "degrades. All optimizers tune on the same degraded fixes.")
    r.figure("2.2", "fig3_2_gps_sections.png", "Horizontal error of the GPS fixes on playground00. The grey line "
             "is the raw receiver. The dots are the fixes used in the study, with the three degraded stretches "
             "shaded.")
    r.table("2.2", "Duration of the degraded stretches (s)", ["Dataset", "5 m noise", "15 m noise", "Outage"], [
        ["playground00", "61", "52", "54"],
        ["street00", "56", "65", "61"],
    ], [50, 32, 32, 32], size=10.5)
    r.subsection("2.3.3", "Our own car drives")
    r.p("The rig built in the first phase of the project, an ESP32 board with an MPU-9250 IMU and a u-blox "
        "NEO-6M receiver (section 2.4), logged three drives on city roads in east Delhi. The IMU ran at 100 Hz and its magnetometer "
        "was not used. The receiver gave a fix every 2 s with position, speed and course, so the filter uses "
        "five GPS channels: three of position and two of horizontal velocity. The cars reached 24 m/s.")
    r.p("The rig has no reference system, so the ground truth was traced from the map. The GPS fixes were "
        "matched to OpenStreetMap roads {ref:osm} with a hidden Markov model {ref:newson}, and the truth follows "
        "the centre line of the roads driven. Across the road it comes from the map alone. Along the road it "
        "follows the GPS, smoothed by the receiver's speed (Figure 2.3). Against this truth the raw fixes are "
        "5.3 to 6.8 m off (RMS), almost all of it across the road. Part of that is real GPS error and part is "
        "the truth's own, since a car in its lane is a few metres from the centre line. The car drives were not "
        "degraded. Their GPS is already coarse and sparse.")
    r.figure("2.3", "fig3_3_rig_truth.png", "Ground truth for carB. Left: the road centre line traced from "
             "OpenStreetMap (red) and the GPS fixes (blue). Right: the point of largest disagreement. Bottom: GPS "
             "minus truth along and across the road.", 146)
    r.section("2.4", "The Sensor Rig: Design, Development and Use")
    r.p("The three car drives were recorded with a sensor rig that we designed and built ourselves. It was "
        "developed in two stages, a perfboard prototype and then a custom printed circuit board (PCB). "
        "Alongside it we explored a separate camera rig, meant to give a reference measurement of motion in "
        "future data collection. Figures 2.4 to 2.8 show the hardware.")
    r.subsection("2.4.1", "Stage 1: the perfboard prototype")
    r.p("The first version was built on a perfboard and was presented at the BTP mid-semester evaluation "
        "(Figure 2.4). It joins three parts: an ESP32 development board, which reads the sensors and passes "
        "their data to a laptop; an MPU-9250 IMU; and a NEO-6M GPS module, whose ceramic patch antenna sits on "
        "the board and connects to the module by a thin cable. The prototype was built to check the electrical "
        "interfaces, the communication with each sensor, the power connections and the data-logging chain "
        "before a board was made.")
    r.figure("2.4", "fig2_4_perfboard.jpg", "The first ESP32, MPU-9250 and NEO-6M perfboard prototype, used for "
             "the BTP mid-semester evaluation.", 70)
    r.subsection("2.4.2", "Stage 2: the custom PCB")
    r.p("Once the prototype worked, we designed a PCB from scratch (Figures 2.5 and 2.6). The aim was a compact "
        "and repeatable build in which the sensors always sit in the same place, which the hand-wired perfboard "
        "could not give. The connections between the modules were mapped and the traces routed by hand. The "
        "board has sockets for the ESP32, the MPU-9250 and the NEO-6M module, and a place for the GPS patch "
        "antenna, which connects to the module by a u.FL cable. The area under the ESP32's own antenna is left "
        "free of copper. The board is marked rev 1.1.")
    r.p("Two interfaces carry the data. The MPU-9250 is on the I2C bus of the ESP32, with its clock line on pin "
        "G22 and its data line on G21. The NEO-6M is on a UART, with the module's TX on G16 and its RX on G17. "
        "Grounding the IMU's AD0 pin sets its bus address to 0x68, and tying its NCS pin to 3V3 selects I2C. "
        "The IMU's INT pin goes to G4, so that the IMU can tell the ESP32 when a new sample is ready. The IMU is "
        "powered from the 3V3 rail and the GPS module from the 5 V pin. The auxiliary I2C pins of the IMU (EDA "
        "and ECL) are not connected.", keep=True)
    r.figure("2.5", "fig2_5_pin_map_pcb_layout.png", "Hardware connection mapping (left) and PCB layout (right) "
             "for the ESP32, MPU-9250 and NEO-6M GPS.", 146)
    r.figure("2.6", "fig2_6_pcb_fabricated.jpg", "The fabricated PCB. Left: the front, with the outlines of the "
             "modules. Right: the rear, with the routed traces.", 146)
    r.subsection("2.4.3", "Using the rig")
    r.p("On a drive the board was connected to a laptop by a USB serial link at 921,600 baud. The IMU was read "
        "at about 100 Hz, paced by its interrupt line. The GPS module sent its standard NMEA sentences, and a "
        "fix with position, speed and course arrived every 2 s. The laptop's logger wrote four records of each "
        "drive: the IMU samples, the GPS fixes, the raw NMEA sentences with the result of their checksums, and "
        "a session file with the start and stop times and the offset between the board's clock and the "
        "laptop's. The board also sent a status line every 5 s, with the measured IMU rate, the number of GPS "
        "sentences and the count of bus errors, which let us see during and after a drive that it had been "
        "logged cleanly.")
    r.p("Every IMU sample and GPS sentence carries the board's own microsecond clock, so the timing does not "
        "depend on how quickly the laptop read the serial port. After the drive, the data pipeline shifts that "
        "clock onto GPS time, converts the gyroscope readings to rad/s and drops incomplete rows and fixes that "
        "have no solution or a poor horizontal dilution of precision. The three drives of Table 2.1 are "
        "recordings of this kind. Together they hold 141,795 IMU samples and 708 GPS fixes. Every sentence "
        "could be read, the board did not restart in any of them, and the measured IMU rate stayed at 100.0 to "
        "100.2 Hz.")
    r.p("No reference system was fitted for these drives, so their ground truth comes from the map "
        "(section 2.3.3). The camera rig described next was not used on them.")
    r.subsection("2.4.4", "A camera rig for future data collection")
    r.p("The accuracy that can be shown on the car drives is limited by the map-traced truth (section 3.5). To "
        "remove that limit in future drives we explored a second, separate rig that measures the motion of the "
        "platform directly. It is not part of any result in this report.")
    r.p("*Principle.* The rig projects laser points onto the ground. The points are calibrated with respect to "
        "the camera, and motion is inferred from how the observed pattern of points moves away from the "
        "calibrated reference positions. This gives a visual reference that is independent of the GPS and the "
        "IMU, against which the motion estimated by the filter can be checked.")
    r.p("*Mechanical design.* The assembly was designed in CAD and printed in PLA reinforced with short carbon "
        "fibre. It holds the camera and its electronics in a fixed geometry, so that the calibration does not "
        "change between drives. In the built version (Figure 2.7) an ESP32-CAM module sits in a ring at the "
        "centre of a four-armed frame, with a second small board mounted above it and wired to it. The CAD "
        "model (Figure 2.8) also provides for mounting, an enclosure and the routing of the cables, and gives a "
        "light and stiff mounting platform.")
    r.figure("2.7", "fig2_7_camera_rig.jpg", "The camera rig: the ESP32-CAM and its electronics on the printed "
             "frame.", 110)
    r.figure("2.8", "fig2_8_camera_cad.jpg", "CAD model of the enclosure and mounting structure: outline view, "
             "the board and its enclosure, a cross-section, and the closed enclosure.", 130)
    r.p("*Intended use.* The PCB and the camera rig are meant to work together as one data-acquisition system. "
        "The PCB logs the GPS and IMU measurements on board, and the camera rig supplies the independent motion "
        "reference. Together they form a repeatable platform for controlled motion experiments, on which the "
        "filtering and estimation pipeline can be judged against a measured reference and not a traced one. The "
        "hardware has been built, but no drive has been recorded with it yet.")
    r.section("2.5", "What Is Tuned and How a Filter Is Scored")
    r.subsection("2.5.1", "The decision vector")
    r.p("The optimizers search up to seven numbers, each the base-10 logarithm of a noise value (Table 2.3). "
        "Searching the logarithm lets a step change a value by a factor, which suits quantities that span many "
        "orders of magnitude. *Q* and *R* are diagonal and stay constant over a run. The iNav-WHU receiver gives "
        "no velocity, so *r*_{vel} has no effect there and is not searched. That makes six parameters on "
        "iNav-WHU and seven on the cars.")
    r.table("2.3", "The decision vector θ", ["Parameter", "Meaning", "Search range"], [
        ["log_{10} *q*_{acc}", "Accelerometer white noise", "θ_{0} ± 4"],
        ["log_{10} *q*_{gyro}", "Gyroscope white noise", "θ_{0} ± 4"],
        ["log_{10} *q*_{ba}", "Accelerometer bias random walk", "θ_{0} ± 4"],
        ["log_{10} *q*_{bg}", "Gyroscope bias random walk", "θ_{0} ± 4"],
        ["log_{10} *r*_{xy}", "GPS horizontal position noise", "θ_{0} ± 3"],
        ["log_{10} *r*_{z}", "GPS vertical position noise", "θ_{0} ± 3"],
        ["log_{10} *r*_{vel}", "GPS velocity noise (cars only)", "θ_{0} ± 3"],
    ], [36, 76, 34], size=10.5, align=["l", "l", "c"])
    r.p("The starting point θ_{0} is the baseline. The IMU white noise comes from the first 10 s of each "
        "drive. On iNav-WHU the GPS noise comes from the receiver's reported accuracy. The rig's receiver "
        "reports none, so the cars start from hand-set GPS values, as do the bias random walks on every drive. "
        "The search range is centred on each drive's θ_{0}.")
    r.subsection("2.5.2", "The score")
    r.p("The optimizer sees one number for each candidate, the score *J*, and tries to make it small. The "
        "score has two parts: how close the filter is to the truth, and how well the filter's covariance "
        "matches its own error.")
    r.p("*Accuracy.* This is the horizontal position error against ground truth over the whole drive, "
        "degraded stretches included. It is the root mean square distance, in metres, between the filter's "
        "position and the true one:", keep=True)
    r.equation("2.5")
    r.p("*Consistency.* Accuracy alone is not enough. The filter also reports how uncertain it is, in its "
        "covariance. That report sets the gain, so a filter whose covariance disagrees with its real error "
        "weighs GPS and IMU badly, even if it happens to score well on one drive. The normalised innovation "
        "squared (NIS) checks the report {ref:barshalom}. At each GPS update it compares the innovation ν, the "
        "fix minus the filter's prediction of it, with the covariance *S* the filter expected for it:",
        keep=True)
    r.equation("2.6")
    r.p("For a filter whose covariance matches its errors the mean NIS equals the number of GPS channels used, "
        "dof (3 on iNav-WHU, 5 on the cars). NIS needs no ground truth, only the filter's own innovations, so it "
        "can be computed on any drive.")
    r.p("*The score.* NIS enters the score as a penalty on the accuracy term:", keep=True)
    r.equation("2.7")
    r.p("When the mean NIS equals dof the factor is 1 and *J* is the RMSE_{h}. A mean NIS ten times away from "
        "dof, in either direction, doubles the score, because the logarithm treats the two alike. A filter "
        "with an RMSE_{h} of 2.0 m and a mean NIS of 30 against a dof of 3 scores 4.0. A filter with an "
        "RMSE_{h} of 3.0 m and a mean NIS equal to dof scores 3.0, and wins. A run that diverges scores "
        "10^{6}. Without the penalty an optimizer could buy a small error by trusting one sensor far beyond "
        "what its noise justifies. With it, *Q* and *R* must also agree with how large the errors really are.")
    r.p("The filter is also compared with GPS alone, taken as what a receiver gives in real time: the last fix, "
        "held until the next one arrives. Holding through the outage, and through the 2 s gaps of a car at "
        "speed, costs a lot: 9.7 to 10.2 m over the iNav-WHU drives and 14.0 to 17.2 m over the car drives.")
    r.section("2.6", "The Optimizers")
    r.p("All four are black-box methods. They see only the score of each candidate, never a gradient. The "
        "settings are summarised in Table 2.4.")
    r.subsection("2.6.1", "Genetic algorithm (GA)")
    r.p("*Primer.* A genetic algorithm {ref:holland} copies natural selection. It keeps a population of "
        "candidates. Better candidates are more likely to be chosen as parents. Pairs of parents are blended to "
        "make children, and a few values of each child are changed at random (mutation). The best few "
        "candidates pass to the next generation unchanged (elitism).")
    r.p("*Set-up.* A first population of 100, then 98 new children per generation. Parents are chosen by "
        "tournaments of three. Children are made by blend crossover (BLX-0.5) with probability 0.9. Each value "
        "mutates with probability 0.2, by Gaussian noise with a standard deviation of 10 % of its range. The "
        "two best candidates are kept with their scores, so no run is spent scoring them again.")
    r.subsection("2.6.2", "Particle swarm optimization (PSO)")
    r.p("*Primer.* PSO {ref:kennedy} models a flock. Each particle has a position (a candidate) and a velocity. "
        "At every step the velocity is pulled toward the best point that particle has found and toward the best "
        "point the whole swarm has found. An inertia weight sets how much of the old velocity is kept. A high "
        "weight explores and a low weight settles {ref:shi}.")
    r.p("*Set-up.* 100 particles for 10 iterations. The inertia falls from 0.9 to 0.4 and both pull "
        "coefficients are 1.494. Speed is capped at 20 % of each range, and a particle that reaches the edge of "
        "the range stops there.")
    r.subsection("2.6.3", "Differential evolution (DE)")
    r.p("*Primer.* DE {ref:storn} makes a trial point for each member of the population by taking a random "
        "member and adding to it a scaled difference of two others. The trial point then swaps some values with "
        "the current member (crossover), and whichever of the two scores better survives.")
    r.p("*Set-up.* The standard DE/rand/1/bin scheme, with scale factor *F* = 0.7 and crossover rate 0.9. 100 "
        "members: one initial population and nine generations of trials.")
    r.subsection("2.6.4", "Grey wolf optimizer (GWO)")
    r.p("*Primer.* GWO {ref:mirjalili} models the hunting of a wolf pack. The three best candidates, called "
        "alpha, beta and delta, lead. Every other wolf moves to the average of three points, each drawn near one "
        "of the leaders. A control value falls from 2 to 0 during the run, so the pack first ranges widely and "
        "then closes in.")
    r.p("*Set-up.* 100 wolves for 10 generations, with the control value falling linearly. The leaders are the "
        "three best wolves found so far, so the pack never loses its best point.")
    r.table("2.4", "Optimizer settings. Every optimizer uses 1,000 evaluations per seed and seeds 1 to 10, and "
            "starts with θ_{0} in its first population",
            ["Optimizer", "Structure", "Main settings"], [
                ["GA", "100, then 98 children × 9", "Tournament 3, BLX-0.5 crossover (0.9), mutation 0.2, "
                 "2 elites"],
                ["PSO", "100 × 10 iterations", "Inertia 0.9 → 0.4, c_{1} = c_{2} = 1.494, speed cap 20 %"],
                ["DE", "100 × (1 + 9)", "DE/rand/1/bin, *F* = 0.7, CR = 0.9"],
                ["GWO", "100 × 10 generations", "Best three wolves so far lead; control value 2 → 0"],
            ], [20, 42, 84], size=10, align=["l", "l", "l"])
    r.section("2.7", "Rules for a Fair Comparison")
    r.bullets([
        "Same filter, same parameters, same search range and same score for every optimizer.",
        "Same budget: 1,000 filter runs per trial.",
        "Ten trials (random seeds 1 to 10) per optimizer and dataset. Each optimizer draws from its own random "
        "stream, so its trials are independent of the others', and any run can be repeated.",
        "θ_{0} is one member of every optimizer's first population.",
        "The final best values are re-scored on the CPU reference filter before they are reported.",
        "Optimizers are compared with the two-sided Mann-Whitney U test {ref:mann} over the ten final scores, "
        "with Holm's correction {ref:holm} for the six pairs on each drive.",
    ])
    r.section("2.8", "Computing")
    r.p("The full benchmark ran on an NVIDIA RTX 4060 laptop GPU. The filter uses 64-bit arithmetic and is "
        "deterministic, so a run can be repeated exactly.")

    # ================= Chapter 3
    r.chapter(3, "Results and Discussion")
    r.p("Unless stated otherwise, each number is the mean over ten seeds, over the whole drive with the "
        "degraded stretches included. Lower is better for the score *J* and for RMSE_{h}.")
    r.section("3.1", "Before Tuning")
    r.p("On iNav-WHU the baseline θ_{0} handles the noisy stretches poorly and the outage badly. When GPS "
        "returned after the outage, the baseline filter was 71.4 m off on playground00 and 34.7 m off on "
        "street00, which made its whole-drive RMSE_{h} 6.58 m and 3.94 m. Its mean NIS was 17.4 and 13.2, "
        "against a dof of 3. On the cars the baseline was 6.4 to 8.9 m off over the drive, with a mean NIS of "
        "2.0 to 2.5 on carA and carB and 16.4 on carC, against a dof of 5.")
    r.section("3.2", "Final Accuracy")
    r.p("Table 3.1 and Figure 3.1 give the result at the end of the budget. Tuning cut RMSE_{h} on every drive: "
        "on playground00 from 6.58 m to 1.82 to 1.88 m, a fall of about 72 %; on street00 from 3.94 m to "
        "2.07 to 2.27 m, about 45 %; and on the cars by 14 to 24 %. Every tuned filter ended with a mean NIS "
        "within 4 % of dof.")
    pv = "p vs best"
    r.table("3.1", "Results after 1,000 evaluations (mean ± standard deviation over ten seeds). GPS is the "
            "error of holding the last fix. The last column is the Holm-adjusted Mann-Whitney p-value of "
            "each optimizer against the one with the lowest mean score (bold); p < 0.05 marks a difference "
            "that is unlikely to be chance",
            ["Dataset", "Method", "Score *J*", "RMSE_{h} (m)", "Mean NIS", pv], [
                ["playground00", "Baseline", "11.60", "6.582", "17.37", "n/a"],
                ["GPS 9.74 m", "GA", "1.869 ± 0.024", "1.856 ± 0.021", "3.00", "**0.014**"],
                ["dof 3", "PSO", "1.840 ± 0.024", "1.830 ± 0.028", "3.03", "0.345"],
                ["", "DE", "1.932 ± 0.058", "1.875 ± 0.044", "2.89", "**0.002**"],
                ["", "**GWO**", "**1.823 ± 0.035**", "**1.818 ± 0.034**", "3.00", "n/a"],
                ["street00", "Baseline", "6.475", "3.940", "13.20", "n/a"],
                ["GPS 10.16 m", "GA", "2.202 ± 0.084", "2.170 ± 0.089", "3.02", "**0.036**"],
                ["dof 3", "**PSO**", "**2.093 ± 0.057**", "**2.066 ± 0.049**", "3.01", "n/a"],
                ["", "DE", "2.366 ± 0.164", "2.274 ± 0.184", "3.03", "**0.005**"],
                ["", "GWO", "2.225 ± 0.135", "2.217 ± 0.136", "3.00", "0.162"],
                ["carA", "Baseline", "10.40", "7.949", "2.46", "n/a"],
                ["GPS 17.18 m", "GA", "6.668 ± 0.015", "6.658 ± 0.015", "5.01", "**0.042**"],
                ["dof 5", "PSO", "6.660 ± 0.012", "6.652 ± 0.009", "5.00", "0.425"],
                ["", "DE", "6.712 ± 0.036", "6.675 ± 0.018", "5.01", "**0.003**"],
                ["", "**GWO**", "**6.653 ± 0.008**", "**6.649 ± 0.009**", "5.00", "n/a"],
                ["carB", "Baseline", "8.876", "6.355", "2.01", "n/a"],
                ["GPS 14.11 m", "GA", "5.461 ± 0.018", "5.449 ± 0.020", "5.00", "1.00"],
                ["dof 5", "**PSO**", "**5.459 ± 0.035**", "**5.452 ± 0.035**", "5.00", "n/a"],
                ["", "DE", "5.528 ± 0.050", "5.478 ± 0.036", "4.99", "**0.018**"],
                ["", "GWO", "5.463 ± 0.039", "5.453 ± 0.027", "4.98", "1.00"],
                ["carC", "Baseline", "13.53", "8.925", "16.42", "n/a"],
                ["GPS 14.04 m", "GA", "6.846 ± 0.045", "6.819 ± 0.042", "4.99", "0.558"],
                ["dof 5", "**PSO**", "**6.821 ± 0.045**", "**6.804 ± 0.047**", "4.98", "n/a"],
                ["", "DE", "6.911 ± 0.034", "6.873 ± 0.033", "4.99", "**0.002**"],
                ["", "GWO", "6.839 ± 0.028", "6.834 ± 0.031", "5.00", "0.615"],
            ], [25, 19, 30, 30, 18, 24], size=9.5, align=["l", "l", "c", "c", "c", "c"])
    r.figure("3.1", "fig4_1_final_scores.png", "Final score of every seed (markers) and the mean of each "
             "optimizer (black bar). The baseline score is given in each title.")
    r.p("DE was last on every drive and significantly worse than the best optimizer on all five. GA was "
        "significantly worse than the best on playground00, street00 and carA. PSO and GWO could never be told "
        "apart from the best: PSO had the lowest mean on street00, carB and carC, and GWO on playground00 and "
        "carA. On the cars GA, PSO and GWO ended within 0.03 of each other. With ten seeds, then, the data rank "
        "DE last and GA next, and leave PSO and GWO level.")
    r.section("3.3", "Speed of Search")
    r.p("Figure 3.2 shows the best score found so far against the number of evaluations, and Table 3.2 samples "
        "it. After the first 100 evaluations no optimizer was clearly ahead.")
    r.figure("3.2", "fig4_2_convergence.png", "Best score found so far, mean of ten seeds, on a logarithmic "
             "scale. The dashed line is the baseline.")
    r.table("3.2", "Mean best score after k evaluations; the lowest in each row is bold",
            ["Dataset", "k", "GA", "PSO", "DE", "GWO"], [
                ["playground00", "200", "2.228", "2.126", "2.541", "**2.103**"],
                ["", "500", "1.939", "**1.896**", "2.119", "1.935"],
                ["", "1,000", "1.869", "1.840", "1.932", "**1.823**"],
                ["street00", "200", "2.873", "**2.574**", "3.253", "2.781"],
                ["", "500", "2.342", "**2.267**", "2.658", "2.371"],
                ["", "1,000", "2.202", "**2.093**", "2.366", "2.225"],
                ["carA", "200", "7.074", "7.119", "6.897", "**6.772**"],
                ["", "500", "6.707", "6.718", "6.775", "**6.674**"],
                ["", "1,000", "6.668", "6.660", "6.712", "**6.653**"],
                ["carB", "200", "5.772", "5.728", "5.701", "**5.651**"],
                ["", "500", "5.511", "5.528", "5.552", "**5.500**"],
                ["", "1,000", "5.461", "**5.459**", "5.528", "5.463"],
                ["carC", "200", "7.058", "7.036", "7.073", "**7.023**"],
                ["", "500", "6.890", "**6.874**", "6.962", "6.875"],
                ["", "1,000", "6.846", "**6.821**", "6.911", "6.839"],
            ], [30, 16, 24, 24, 24, 24], size=10, align=["l", "c", "c", "c", "c", "c"])
    r.p("PSO and GWO found good values soonest. At 200 evaluations GWO had the lowest mean on four drives and "
        "PSO on the fifth. At 500 PSO led on three drives and GWO on two. DE was slowest on the iNav-WHU "
        "drives: after 500 evaluations it was still behind what the other three reached after 1,000.")
    r.p("No optimizer had clearly finished. On average a run reached 99 % of its final improvement only "
        "after 350 to 920 evaluations, so a larger budget would lower all four scores a little.")
    r.section("3.4", "Behaviour in the Degraded Stretches")
    r.p("On iNav-WHU most of the gain came from the outage. Figure 3.3 shows the error at the moment GPS "
        "returned. The tuned filters bridged the 54 to 61 s gap on the IMU alone: the best seed of each "
        "optimizer ended 1.3 to 4.3 m off on playground00 and 4.4 to 7.5 m off on street00, against 71.4 m and "
        "34.7 m for the baseline. Figure 3.4 shows the effect on the map.")
    r.figure("3.3", "fig4_3_outage_end.png", "Horizontal error when GPS returned after the outage: baseline and "
             "the best seed of each optimizer (logarithmic scale).")
    r.figure("3.4", "fig4_4_map_playground.png", "playground00 on OpenStreetMap: ground truth (black) with the "
             "baseline filter (left, RMSE_{h} 6.58 m) and the best GWO filter (right, RMSE_{h} 1.76 m). The "
             "baseline leaves the track in the degraded stretches on the west side.", 140)
    r.p("The tuned filters also smoothed the noisy stretches. In the 15 m stretch, where the GPS itself was "
        "about 17 m off, they stayed at 5.8 to 7.3 m RMSE_{h} against 9.1 to 10.0 m for the baseline. In the "
        "5 m stretch they stayed at 1.9 to 2.2 m against 2.8 m.")
    r.p("The gain has a small price. Outside the degraded stretches the tuned filters were 0.07 to 0.12 m worse "
        "than the baseline (1.19 to 1.24 m against 1.12 m), because they trust GPS less. They were still "
        "slightly better there than holding the last GPS fix (1.39 m and 1.30 m).")
    r.section("3.5", "The Car Drives")
    r.p("On the cars the tuned filters ended at 6.65 m, 5.45 m and 6.81 m. That is far better than holding the "
        "last fix (14.0 to 17.2 m), but almost exactly the error of the GPS fixes themselves against the traced "
        "truth (6.54 m, 5.31 m and 6.83 m when the fixes are joined by straight lines). The tuned filter does "
        "not place the car more accurately than the GPS does. It fills the 2 s gaps between fixes with the IMU.")
    r.p("The truth sets this floor. It is the centre line of the road, and most of the GPS error lies across "
        "the road, where neither the IMU nor the GPS can tell the filter which lane the car is in. A sharper "
        "truth, from an RTK receiver, a reference INS or the camera rig of section 2.4.4, is needed before the "
        "cars can show more.")
    r.section("3.6", "Computing Cost")
    r.p("The cost of an evaluation is the same whichever optimizer chose the candidate, because the filter run "
        "dominates. Ten seeds run side by side took 50 to 54 min on each iNav-WHU drive and 8 to 11 min on each "
        "car drive on the RTX 4060 GPU, apart from one run that was slowed by other work on the machine. "
        "Running ten seeds side by side made the search about 2.4 times faster per seed than running them one "
        "at a time.")

    # ================= Chapter 4
    r.chapter(4, "Conclusions and Scope for Future Work")
    r.section("4.1", "Task, Achievement and Possible Beneficiaries")
    r.p("*Task.* To replace the hand tuning of *Q* and *R* in a GPS/IMU extended Kalman filter with numerical "
        "optimization, and to find out which of four optimizers (GA, PSO, DE and GWO) does it best under "
        "identical conditions.")
    r.p("*Achievement.* We built a fixed 16-state filter, a test bench that scores 1,000 candidates at once on "
        "a GPU, and five test drives, three of them recorded with our own rig. Joint tuning cut the horizontal "
        "error on every drive: from 6.58 m to 1.82 m and from 3.94 m to 2.07 m on the two public drives, and by "
        "14 to 24 % on the cars. PSO and GWO did best and DE did worst.")
    r.p("*Possible beneficiaries.* Students and small teams who build navigation filters from low-cost GPS and "
        "IMU sensors and now tune *Q* and *R* by hand. Researchers who compare optimizers for filter tuning, for "
        "whom the test bench and the code give a controlled starting point.")
    r.section("4.2", "Review of Contributions")
    r.bullets([
        "**A controlled test bench.** One filter, one score, one budget and ten seeds for every optimizer, with "
        "a statistical test of the differences, on public drives and on our own.",
        "**Our own sensor rig.** A GPS/IMU rig taken from a perfboard prototype to a custom PCB, which recorded "
        "the three car drives, and a camera rig, built and explored for future data collection.",
        "**Tuning Q and R pays on every drive.** On the two iNav-WHU drives joint tuning let the filter bridge a "
        "one-minute GPS outage and cut whole-drive error from 6.58 m to 1.82 m and from 3.94 m to 2.07 m. "
        "Outside the degraded stretches it cost at most 0.12 m. On our own car drives it cut error by "
        "14 to 24 %.",
        "**PSO and GWO did best; DE did worst.** PSO had the lowest mean on three drives and GWO on two, and "
        "neither was ever significantly behind the best. GA was significantly behind on three drives. DE was "
        "significantly worse than the best on all five.",
        "**PSO and GWO also found good values soonest.** They led at 200 and at 500 evaluations on every "
        "drive. No optimizer had finished at 1,000.",
        "**The NIS term held the mean NIS of every tuned filter within 4 % of dof.**",
        "**On the cars the map-traced truth limits what can be shown.** The tuned filter matched the GPS fixes' "
        "own error. It filled the gaps between fixes and did not improve on them.",
    ], numbered=True)
    r.section("4.3", "Scope for Future Work")
    r.bullets([
        "Let *R* change during the run, from the receiver's reported accuracy or from the innovations, since a "
        "constant *R* must serve both good and poor GPS.",
        "Tune on several drives and noise draws at once, and test the values on drives not used for tuning.",
        "Give the rig a better reference, such as an RTK receiver or the camera rig of section 2.4.4, so that "
        "the car drives can be judged to better than the width of a lane, and degrade their GPS as well.",
        "Add an accelerometer scale factor to the model, so that slow or poorly calibrated IMUs can be "
        "included.",
        "Test smaller budgets, where speed of search matters more.",
    ])

    # ================= References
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

    # ================= Appendix
    h = d.add_heading(level=1)
    h.paragraph_format.page_break_before = True
    add_rich(h, "Appendix", 16, True)
    r.toc.append((1, "Appendix"))
    r.section("A.", "Program Listing and User Guide")
    r.p("All code is in Python. The complete source, the processed data and every result file are on the "
        "accompanying CD and in the project repository. Table A.1 lists the main files.")
    r.table("A.1", "Main program files", ["File", "Purpose"], [
        ["ekf/filter.py", "The 16-state EKF (built on filterpy)"],
        ["ekf/gpu.py", "The same filter run on 1,000 candidates at once on the GPU"],
        ["ekf/tuning.py", "Decision vector, search range, score and evaluation counter"],
        ["ekf/data.py", "Loads a dataset and sets its starting values θ_{0}"],
        ["GA.py, PSO.py, DE.py, GWO.py", "The four optimizers; settings in <name>_config.py"],
        ["main.py", "Prepares the data, runs every optimizer on every dataset, writes all tables and figures"],
        ["make_noisy_gps.py", "Writes the degraded-GPS copies of a dataset"],
        ["data_pipeline/", "Converts raw datasets, including the rig's, to one format; traces the cars' truth "
         "from OpenStreetMap"],
        ["plot_response.py, plot_maps.py, plot_sections.py", "Tables, convergence plots, maps and stretch plots"],
        ["report/make_figures.py, report/build_report.py", "The figures and the text of this report"],
    ], [60, 86], size=10, align=["l", "l"])
    r.p("**System requirements.** Python 3.10 or later with the packages in requirements.txt; an NVIDIA GPU with "
        "a CUDA build of PyTorch and 8 GB of memory for the full benchmark (the CPU reference filter runs "
        "anywhere, but about 100 times slower).", before=6)
    r.p("**Running the benchmark.** From the repository root:", keep=True)
    for line in ("pip install -r requirements.txt",
                 "python main.py --plan        # prepare data, show plan",
                 "python main.py               # full benchmark",
                 "python main.py --scenario rig  # the car drives only",
                 "python main.py --plots-only  # rebuild tables, figures"):
        para = d.add_paragraph()
        para.paragraph_format.line_spacing = 1.0
        para.paragraph_format.space_after = Pt(0)
        para.paragraph_format.left_indent = Mm(6)
        run = para.add_run(line)
        run.font.name = "Courier New"
        run.font.size = Pt(10)
    r.p("The run can be stopped and restarted; finished seeds are skipped. Results go to results/benchmark/, "
        "with one folder per dataset and a summary/ folder for the combined tables and figures.", before=8)

    r.section("B.", "Best Parameter Values")
    r.p("Table B.1 gives the best seed of each optimizer on each dataset. All values are log_{10} of the noise "
        "value in the units of Table N.2; RMSE_{h} is in metres.")
    best = [
        ["playground00", "θ_{0}", "6.582", "−5.40", "−8.32", "−5.00", "−8.00", "−0.22", "0.30", "n/a"],
        ["", "GA (1)", "1.811", "−5.48", "−6.61", "−8.23", "−9.39", "1.05", "0.58", "n/a"],
        ["", "PSO (6)", "1.793", "−2.66", "−9.75", "−4.53", "−7.60", "2.67", "0.39", "n/a"],
        ["", "DE (6)", "1.834", "−6.56", "−11.36", "−7.25", "−8.99", "1.33", "0.49", "n/a"],
        ["", "GWO (4)", "1.765", "−1.87", "−7.82", "−8.55", "−7.13", "2.78", "0.36", "n/a"],
        ["street00", "θ_{0}", "3.940", "−5.57", "−8.84", "−5.00", "−8.00", "−0.01", "0.47", "n/a"],
        ["", "GA (3)", "2.081", "−6.75", "−7.64", "−5.11", "−7.62", "2.08", "0.48", "n/a"],
        ["", "PSO (9)", "2.014", "−3.09", "−8.11", "−4.55", "−7.25", "2.52", "0.46", "n/a"],
        ["", "DE (6)", "2.059", "−3.15", "−8.35", "−7.41", "−7.28", "2.48", "0.48", "n/a"],
        ["", "GWO (1)", "2.011", "−3.20", "−5.78", "−5.43", "−7.57", "2.42", "0.47", "n/a"],
        ["carA", "θ_{0}", "7.949", "−1.59", "−2.97", "−5.00", "−8.00", "1.00", "1.50", "0.00"],
        ["", "GA (7)", "6.643", "−2.73", "−5.38", "−6.01", "−5.88", "−1.17", "3.98", "0.12"],
        ["", "PSO (3)", "6.644", "−3.35", "−4.38", "−7.08", "−8.86", "−1.05", "0.45", "0.20"],
        ["", "DE (8)", "6.650", "−5.59", "−4.48", "−3.91", "−12.00", "−1.12", "−0.93", "0.57"],
        ["", "GWO (5)", "6.636", "−4.37", "−4.11", "−5.22", "−10.58", "−1.39", "0.05", "0.92"],
        ["carB", "θ_{0}", "6.355", "−2.34", "−3.51", "−5.00", "−8.00", "1.00", "1.50", "0.00"],
        ["", "GA (6)", "5.431", "−0.96", "−5.01", "−5.65", "−7.14", "−1.43", "0.14", "−0.29"],
        ["", "PSO (8)", "5.422", "−0.97", "−6.73", "−4.23", "−11.88", "−1.75", "−1.42", "0.17"],
        ["", "DE (9)", "5.439", "−1.41", "−3.87", "−5.40", "−6.21", "−1.68", "−0.14", "−0.12"],
        ["", "GWO (7)", "5.418", "−1.03", "−6.94", "−3.31", "−9.19", "−1.15", "1.14", "−0.19"],
        ["carC", "θ_{0}", "8.925", "−3.15", "−4.71", "−5.00", "−8.00", "1.00", "1.50", "0.00"],
        ["", "GA (8)", "6.754", "−5.47", "−6.16", "−6.98", "−5.63", "−0.02", "1.70", "0.16"],
        ["", "PSO (7)", "6.750", "−3.76", "−5.15", "−3.86", "−5.57", "−0.08", "2.32", "0.10"],
        ["", "DE (5)", "6.844", "−0.67", "−6.48", "−3.51", "−8.49", "−0.67", "−1.50", "0.88"],
        ["", "GWO (7)", "6.777", "−6.12", "−4.20", "−3.96", "−6.45", "−0.12", "−0.95", "0.78"],
    ]
    r.table("B.1", "Best θ per optimizer and dataset (seed in brackets). *r*_{vel} is not searched on iNav-WHU",
            ["Dataset", "Run", "RMSE_{h}", "*q*_{acc}", "*q*_{gyro}", "*q*_{ba}", "*q*_{bg}", "*r*_{xy}", "*r*_{z}",
             "*r*_{vel}"], best, [20, 18, 15, 13, 13, 13, 14, 13, 13, 14], size=9,
            align=["l", "l"] + ["c"] * 8)

    # ================= Plagiarism report
    h = d.add_heading(level=1)
    h.paragraph_format.page_break_before = True
    add_rich(h, "Plagiarism Report", 16, True)
    r.toc.append((1, "Plagiarism Report"))
    r.p("The similarity report from DrillBit is given on the next two pages. The similarity index is 2 %, "
        "below the limit of 10 %.", keep=True)
    for k, img in enumerate(sorted(PLAG.glob("drillbit-*.png"))):
        para = d.add_paragraph()
        para.alignment = W.CENTER
        para.paragraph_format.line_spacing = 1.0
        para.paragraph_format.keep_with_next = False
        if k:
            para.paragraph_format.page_break_before = True
        para.add_run().add_picture(str(img), width=Mm(136))
    r.p("Self-attested: ____________", W.LEFT, before=12)

    # fill the contents pages now that every heading and caption is known
    fill(r, toc_anchor, lambda: r.contents(list(r.toc)))
    fill(r, lof_anchor, lambda: r.caption_list("Figure", r.figures))
    fill(r, lot_anchor, lambda: r.caption_list("Table", r.tables))
    fill(r, loa_anchor, lambda: r.caption_list("Algorithm", r.algorithms))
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


FRONT = {"Candidate(s) Declaration", "Certificate", "Acknowledgments", "Abstract", "Index", "List of Figures",
         "List of Tables", "List of Algorithms", "Nomenclature and Abbreviations"}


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

    body_start = locate("Chapter 1: Introduction and Literature Review")
    found, missing = {}, []

    def label(phys):
        return str(phys - body_start + 1) if phys >= body_start else roman(phys - 1)

    for _, text_ in report.toc:
        in_body = text_ not in FRONT
        p = locate(text_, start=body_start if in_body else 1)
        if p is None:
            missing.append(text_)
        else:
            found[text_] = label(p)
    for kind, items in (("Figure", report.figures), ("Table", report.tables),
                        ("Algorithm", report.algorithms)):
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
