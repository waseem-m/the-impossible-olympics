"""Render the frozen teaching report in a clean temporary directory. No training imports."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parent
REV = "bdd4ecea9adb8d47ae020e087a6ee8620692354f"
REPO = "https://github.com/waseem-m/the-impossible-olympics/blob/"
CHAPTERS = """README worlds athletes methods experiments results common recovery running-test hurdle-test conclusions roadmap
interim cue-panel roster ledger reference reading index catalog curves versions maintenance""".split()
NAVY, TEAL = "#112F47", "#00786F"
INK, GOLD, PALE = "#091D34", "#FFC44C", "#EEF5F6"
ACCENTS = ["#FF8947", "#DA95F5", "#58D7F5"]


def fonts():
    for family, weight in (("Regular", "regular"), ("Bold", "bold"), ("Heavy", "heavy")):
        name = subprocess.check_output(
            ["fc-match", "-f", "%{file}", f"Lato:style={family}"], text=True
        )
        pdfmetrics.registerFont(TTFont(weight, name))


def cover():
    w, h = A4
    c = canvas.Canvas("cover.pdf", pagesize=A4, invariant=1)
    c.setFillColor(HexColor(INK))
    c.rect(0, 0, w, h, fill=1, stroke=0)

    def text(x, y, label, size=11, face="regular", colour="#F3F7FA"):
        c.setFont(face, size)
        c.setFillColor(HexColor(colour))
        c.drawString(x, y, label)

    for i, colour in enumerate(ACCENTS):
        c.setStrokeColor(HexColor(colour))
        c.setLineWidth(7)
        c.line(41 + 12 * i, h - 64, 50 + 12 * i, h - 43)
    text(96, h - 58, "UNIVERSITY OF HAIFA     /     REINFORCEMENT LEARNING", 10, "bold", GOLD)
    text(37, h - 137, "The Impossible Olympics", 43, "heavy")
    text(39, h - 184, "Robust reinforcement learning", 27, "regular")
    for tag, y, heading, lines in [
        ("cat-medley", 398, "01    /    RUNNING", ("Changing the laws", "of motion")),
        ("biped-field", 163, "02    /    HURDLES", ("Changing heights", "and spacing")),
    ]:
        width = 354
        c.drawImage(tag+".jpg", w-width, y, width, width*9/16)
        text(40, y+144, heading, 12, "heavy", GOLD)
        text(40, y+109, lines[0], 18, "bold")
        text(40, y+85, lines[1], 18, "bold")
    c.setLineWidth(0.7)
    c.setStrokeColor(HexColor("#426075"))
    c.line(40, 131, w - 40, 131)
    text(40, 96, "The Olympians", 16, "bold")
    text(40, 68, "Research report    /    Version 1.2", 12)
    text(40, 47, "Evidence through 23 December 2026, 05:04:20 Jerusalem", 10, "regular", "#B6D5E6")
    c.save()


def diagrams(md, dest):
    """Put the Markdown graph labels on an explicit, printable layout."""
    if "xychart" in md:
        lines = [json.loads(t) for t in re.findall(r"line (\[.*\])", md)]
        c = canvas.Canvas(dest, pagesize=(480, 175), invariant=1)
        c.setFont("regular", 9)
        c.setFillColor(HexColor(NAVY))
        for n in range(0, 8, 2):
            c.setStrokeColor(HexColor("#D2E3E6"))
            c.line(27, 29 + 16 * n, 464, 29 + 16 * n)
            c.drawRightString(21, 26 + 16 * n, f"{n}%")
        for n in range(0, 17, 2):
            c.drawCentredString(27 + 27 * n, 16, str(n * 8))
        c.drawCentredString(245, 3, "Training units")
        for i, (line, name, colour) in enumerate(
            zip(lines, ["Direct", "Progressive", "Academy"], [TEAL, "#C56822", NAVY], strict=True)
        ):
            assert len(line) == 17
            c.setFillColor(HexColor(colour))
            c.setStrokeColor(HexColor(colour))
            c.setLineWidth(1.7)
            c.setDash([[], [5, 2], [2, 2]][i])
            c.line(64 + i * 140, 158, 83 + i * 140, 158)
            c.setFont("bold", 10)
            c.drawString(89 + i * 140, 154, name)
            p = c.beginPath()
            p.moveTo(27, 29 + line[0] * 16)
            for j, rate in enumerate(line[1:], 1):
                p.lineTo(27 + 27 * j, 29 + 16 * rate)
            c.drawPath(p)
        c.save()
        return
    labels = dict(re.findall(r'(\w+)\["(.*?)"\]', md))
    if "Can changes" in md:
        grid = [["A"], ["B"], ["C"], ["D"], ["E"], ["F", "G"], ["H", "I"], ["J", "K"], ["L"]]
    elif "Same starting" in md:
        grid = [
            ["S"],
            ["P", "B", "R"],
            ["T", "C", "E"],
            ["X", "Z"],
            ["Y", "K"],
            ["O", "F"],
            ["Q", "U"],
            ["H"],
        ]
    elif "bound/six" in md:
        grid = [["B"], ["T"], ["R"], ["Q"], ["H"], ["M", "H2"], ["E", "L"], ["P", "D", "A"], ["C"]]
    elif "Blitz" in md:
        grid = [["B"], ["J"], ["R"], ["P"], ["U"], ["V", "G"], ["S"], ["A", "F", "W"]]
    else:
        grid = [["S"], ["A", "D", "P"], ["B"], ["C"], ["V"]]
    assert set(labels) == {i for row in grid for i in row}
    step = 43 if "Blitz" in md or "bound/six" in md else 50
    label_size = 10 if step == 43 else 9
    width, height = 480, step * len(grid) + 8
    points = {}
    for i, row in enumerate(grid):
        for j, key in enumerate(row):
            span = 431 / len(row)
            points[key] = (24 + (j + 0.5) * span, height - 23 - step * i, min(239, span - 10))

    # Align direct descendants and keep parallel policy branches separated.
    def align(k, anchor):
        x, y, size = points[k]
        points[k] = points[anchor][0], y, min(size, points[anchor][2])

    if "Can changes" in md:
        align("L", "K")
    elif "Same starting" in md:
        align("H", "Q")
    elif "Blitz" in md:
        align("S", "V")
    c = canvas.Canvas(dest, pagesize=(width, height), invariant=1)
    for line in md.splitlines():
        link = re.sub(r"\[.*?\]", "", line).strip()
        if not link or link.startswith("flowchart"):
            continue
        a, *op, b = link.split()
        if op != ["-->"] and (a, b) == ("B", "C"):
            labels["C"] = "Coach at graduation with frozen targets"
            continue
        emph = op != ["-->"]
        if emph and b == "A":
            labels[b] = "External labels for separate students"
        if a == "F" and b == "Q":
            labels[a] = "Spring Early provides expert labels"
        if a == "U" and b == "H":
            labels[a] = "Earlier recovery self provides labels"
        x, y, sw = points[a]
        u, v, dw = points[b]
        y -= 15
        v += 15
        colour = HexColor("#BF6815" if emph else TEAL)
        c.setStrokeColor(colour)
        c.setFillColor(colour)
        c.setLineWidth(1.15)
        c.setDash([3, 2] if emph else [])
        p = c.beginPath()
        p.moveTo(x, y)
        if y - v > 24:
            route = 9 if (u < 235 or (a, b) == ("E", "C")) else 471
            p.lineTo(x, y - 6)
            p.lineTo(route, y - 6)
            p.lineTo(route, v + 7)
            p.lineTo(u, v + 7)
        else:
            bend = min(8, (y - v) * 0.45)
            p.lineTo(x, y - bend)
            p.lineTo(u, v + bend)
        p.lineTo(u, v)
        c.drawPath(p)
        c.setDash([])
        p = c.beginPath()
        p.moveTo(u, v)
        p.lineTo(u - 2.6, v + 5)
        p.lineTo(u + 2.6, v + 5)
        p.close()
        c.drawPath(p, fill=1, stroke=0)
    for key, (x, y, w) in points.items():
        start = key == grid[0][0]
        c.setFillColor(HexColor(NAVY if start else PALE))
        c.setStrokeColor(HexColor(TEAL))
        c.setLineWidth(0.5)
        c.roundRect(x - w / 2, y - 14, w, 28, 4, fill=1, stroke=1)
        c.setFillColor(HexColor("#FFFFFF" if start else NAVY))
        c.setFont("bold", label_size)
        lines = [""]
        for bit in labels[key].split():
            newer = (lines[-1] + " " + bit).strip()
            if pdfmetrics.stringWidth(newer, "bold", label_size) > w - 6:
                lines.append(bit)
            else:
                lines[-1] = newer
        assert 0 < len(lines) <= 2, (lines, key)
        for j, t in enumerate(lines):
            c.drawCentredString(x, y - 3 + 5 * (len(lines) - 1) - j * 10, t)
    c.save()


HEAD = r"""
\documentclass[10pt,a4paper]{article}
\usepackage[margin=19mm,top=22mm,bottom=22mm,headheight=15pt]{geometry}
\usepackage{fontspec,amsmath,amssymb,longtable,booktabs,array,calc,graphicx,fancyhdr,titlesec,parskip,needspace}
\usepackage{xcolor,colortbl,eso-pic}
\definecolor{navy}{HTML}{132F48}\definecolor{teal}{HTML}{00786F}\definecolor{pale}{HTML}{EEF5F6}
\usepackage[colorlinks=true,linkcolor=teal,urlcolor=teal,pdftitle={The Impossible Olympics | RL Research Report 1.2},pdfauthor={The Olympians}]{hyperref}
\setmainfont{Lato}\setmonofont[Scale=.82]{DejaVu Sans Mono}
\newcommand{\tightlist}{\setlength{\itemsep}{2pt}}
\setcounter{secnumdepth}{-1}\setcounter{tocdepth}{1}
\titleformat{\section}{\color{navy}\huge\bfseries}{}{0pt}{}
\titleformat{\subsection}{\color{teal}\Large\bfseries}{}{0pt}{}
\titleformat{\subsubsection}{\color{navy}\large\bfseries}{}{0pt}{}
\pagestyle{fancy}\fancyhf{}\lhead{\color{teal}\small\bfseries THE IMPOSSIBLE OLYMPICS}\rhead{\small ROBUST REINFORCEMENT LEARNING   /   1.2}
\lfoot{\small University of Haifa  ·  The Olympians}\rfoot{\bfseries\thepage}
\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.22}
\setlength{\emergencystretch}{1em}
\clubpenalty=10000\widowpenalty=10000
\begin{document}\raggedright\color{navy}
\thispagestyle{empty}
\AddToShipoutPictureBG*{\AtPageLowerLeft{\includegraphics[width=\paperwidth,height=\paperheight]{cover.pdf}}}
\null\clearpage
{\small\setlength{\parskip}{.8pt}\tableofcontents}
"""
WIDTHS = {
    ("recovery", 7): [.28,.12,.12,.12,.12,.12,.12],
    ("hurdle-test", 7): [.13,.13,.14,.14,.14,.17,.15],
    ("hurdle-test", 6): [.24,.14,.14,.14,.14,.20],
    ("running-test", 7): [.20,.13,.13,.13,.13,.13,.15],
    ("running-test", 5): [.30,.175,.175,.175,.175],
    ("running-test", 4): [.29,.20,.20,.31],
    ("roster", 7): [0.09, 0.204, 0.074, 0.125, 0.204, 0.111, 0.192],
    ("ledger", 7): [0.215, 0.07, 0.197, 0.098, 0.109, 0.105, 0.206],
    ("reading", 4): [0.205, 0.065, 0.108, 0.622],
    ("versions", 3): [0.12, 0.67, 0.21],
    ("catalog", 2): [0.28, 0.72],
    ("catalog", 3): [0.22, 0.39, 0.39],
    ("index", 4): [0.19, 0.285, 0.25, 0.275],
    ("roadmap", 8): [0.16, 0.12, 0.13, 0.17, 0.105, 0.10, 0.105, 0.11],
    ("interim", 6): [0.09, 0.19, 0.09, 0.21, 0.21, 0.21],
    ("athletes", 5): [0.18, 0.15, 0.27, 0.16, 0.24],
    ("common", 7): [0.245, 0.106, 0.097, 0.148, 0.115, 0.105, 0.184],
    ("common", 6): [0.20, 0.19, 0.12, 0.15, 0.16, 0.18],
    ("curves", 9): [0.185, 0.08, 0.065, 0.07, 0.072, 0.075, 0.215, 0.12, 0.118],
    ("conclusions", 3): [0.30, 0.31, 0.39],
    ("results", 8): [0.15, 0.118, 0.10, 0.10, 0.129, 0.131, 0.13, 0.142],
}


def table(m, chapter):
    value = m[0]
    n = value.count("begin{minipage}") or 2
    widths = WIDTHS.get((chapter, n), [0.32, 0.68] if n == 2 else [1 / n] * n)
    if chapter == "conclusions" and "Minutes" in value:
        widths = [0.105, 0.435, 0.46]
    if chapter == "results" and "Physics Coach" in value:
        widths = [0.139, 0.135, 0.135, 0.135, 0.14, 0.14, 0.176]
    assert abs(sum(widths) - 1) < 0.001, (chapter, n, widths)
    width = iter(widths)
    value = re.sub(r"real\{[0-9.]+\}", lambda m: "real{%.5f}" % next(width), value)
    value = value.replace(r"\toprule\noalign{}", r"\toprule\rowcolor{pale}")
    value = value.replace("\\\\\n", "\\\\\\arrayrulecolor{pale}\\hline\n")
    size = (
        r"\fontsize{8.2}{10}\selectfont "
        if n >= 6 or chapter in ("ledger", "catalog", "index")
        else r"\small "
    )
    return r"\begingroup" + size + value + r"\endgroup"


def chapter_body(f):
    a = (ROOT / (f + ".md")).read_text()
    if f == "README":
        a = "# Executive summary\n" + a.split("## Executive summary")[1]
    else:
        a = a.split("\n", 1)[1]
    if f in ("interim", "cue-panel"):
        a = a.replace(
            "\n\n",
            "\n\n**Historical appendix.** This is a frozen version 1.0 snapshot. Use the completed cohort for current claims.\n\n",
            1,
        )
    a = re.sub(r"\]\(([-\w]+)\.md(?:#[^)]*)?\)", r"](#doc-\1)", a)
    a = a.replace("## 2 ·", "# 2 ·").replace("<code>", "\x60").replace("</code>", "\x60")
    a = a.replace("[Appendix A · Research roadmap](#doc-roadmap) · [Report home](#doc-README)", "")
    visuals = []

    def scene(m):
        n = len(visuals)
        if m[1]:
            path = f"diagram-{f}-{n}.pdf"
            diagrams(m[1], path)
        else:
            path = Path(m[2]).name
            if (ROOT / "figures" / path).is_file():
                shutil.copy(ROOT / "figures" / path, path)
        assert Path(path).is_file(), path
        visuals.append(path)
        return f"\n\nILLUSTRATION{n}END\n\n"

    a = re.sub(r"\x60{3}mermaid\n(.*?)\x60{3}|!\[.*?\]\((.*?png)\)", scene, a, flags=re.S)
    a = a.replace("](../../", "](" + REPO + REV + "/")
    a = re.sub(
        r"\]\((exam(?:/|-)[^)]+)\)", lambda m: "](" + REPO + REV + "/docs/rl-study/" + m[1] + ")", a
    )
    a = a.replace("](figures/", "](" + REPO + REV + "/docs/rl-study/figures/")
    b = subprocess.check_output(
        ["pandoc", "-f", "markdown", "-t", "latex", "--wrap=none"], input=a, text=True
    )

    def place(m):
        path = visuals[int(m[1])]
        limit = "14.9" if path.endswith(".pdf") else "9.8"
        caption = ""
        if f == "roster" and path.endswith(".pdf"):
            title = (
                "The cat hurdlers and their racing rewards",
                "Spring and Leap share a running history",
                "A runner teaches itself to compete without a gauge",
            )[int(m[1])]
            caption = r"{\noindent\large\bfseries\color{teal}" + title + r"\par\smallskip}"
            if int(m[1]) < 2:
                limit = "10.6"
            if int(m[1]) == 0:
                return (
                    r"\clearpage\begin{center}"
                    + caption
                    + r"\includegraphics[width=.97\linewidth,height="
                    + limit
                    + r"cm,keepaspectratio]{"
                    + path
                    + r"}\end{center}"
                )
        if f == "athletes":
            caption = (
                r"{\large\color{teal}\bfseries Separate teachers, separate training families\par}"
            )
        return (
            r"\begin{center}"
            + caption
            + r"\includegraphics[width=.97\linewidth,height="
            + limit
            + r"cm,keepaspectratio]{"
            + path
            + r"}\end{center}"
        )

    b = re.sub(r"ILLUSTRATION(\d+)END", place, b)
    b = re.sub(r"\\begin\{longtable\}.*?\\end\{longtable\}", lambda m: table(m, f), b, flags=re.S)
    if f == "results":
        b = b.replace("{the-blind-medley}", "{the-blind-medley-scores}")
    if f == "catalog":
        b = b.replace(
            r"\subsection{Updated study files", r"\clearpage\subsection{Updated study files"
        )
    b = b.replace(r"\subsection{Reading paths", r"\clearpage\subsection{Reading paths")
    b = b.replace(r"\subsection{", r"\Needspace{5\baselineskip}\subsection{")
    b = b.replace(r"\subsubsection{", r"\Needspace{4\baselineskip}\subsubsection{")
    return "\n\\clearpage\\hypertarget{doc-" + f + "}{}\\label{doc-" + f + "}\n" + b


def build(opts, folder):
    os.chdir(folder)
    if opts.previous:
        subprocess.run(
            ["pdfimages", "-f", "21", "-l", "21", "-png", opts.previous, "old"], check=True
        )
        for name, ix in (("algorithms", "000"), ("cohorts", "002")):
            shutil.copy("old-" + ix + ".png", name + ".png")
    else:
        for name in ("algorithms.png", "cohorts.png"):
            shutil.copy(opts.charts / name, name)
    films = ROOT.parents[1] / "extras/tier1/films"
    for name, stamp in (("cat-medley", "9.4"), ("biped-field", "7.46")):
        source = films / (name+".mp4")
        if hashlib.sha256(source.read_bytes()).hexdigest() != json.loads(source.with_suffix(".json").read_text())["sha256"]:
            raise ValueError("Unexpected film revision for "+name)
        subprocess.run(["ffmpeg","-v","error","-threads","1","-ss",stamp,"-i",source,
                        "-frames:v","1","-q:v","2","-threads","1",name+".jpg"], check=True)
    fonts()
    cover()
    Path("book.tex").write_text(HEAD + "".join(map(chapter_body, CHAPTERS)) + r"\end{document}")
    prev = None
    for i in range(4):
        with open("typeset.log", "w") as log:
            done = subprocess.run(
                [
                    "xelatex",
                    "-no-shell-escape",
                    "-interaction=nonstopmode",
                    "-halt-on-error",
                    "book.tex",
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        if done.returncode:
            raise RuntimeError(Path("typeset.log").read_text()[-850:])
        toc = Path("book.toc").read_bytes()
        if toc and toc == prev and i >= 2:
            break
        prev = toc
    else:
        raise RuntimeError("Contents page did not stabilize")
    text = Path("book.log").read_text(errors="replace")
    for line in text.splitlines():
        if any(
            k in line
            for k in ("Overfull", "Missing character", "undefined reference", "multiply defined")
        ):
            raise RuntimeError(line)
    if opts.output:
        with opts.output.open("xb") as target, open("book.pdf", "rb") as done:
            shutil.copyfileobj(done, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--previous", type=Path, help="Published 68-page v1.0 PDF")
    sources.add_argument(
        "--charts", type=Path, help="Folder with the published algorithms.png and cohorts.png"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work", type=Path, help="Keep intermediate files in a new directory")
    opts = parser.parse_args()
    for k, v in vars(opts).items():
        if isinstance(v, Path):
            setattr(opts, k, v.resolve())
    if opts.output.exists():
        raise FileExistsError(opts.output)
    here = Path.cwd()
    try:
        if opts.work:
            opts.work.mkdir()
            build(opts, opts.work)
        else:
            with tempfile.TemporaryDirectory() as temp:
                build(opts, temp)
    finally:
        os.chdir(here)


if __name__ == "__main__":
    main()
