#!/usr/bin/env python3
"""Build paper.pdf from paper.md. Requires reportlab (pip install reportlab)."""
import html, re, sys
from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER, TA_LEFT
from reportlab.lib import colors
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                TableStyle, Image, HRFlowable, KeepTogether)

HERE = Path(__file__).resolve().parent
SRC = HERE / "paper.md"
OUT = HERE / "paper.pdf"

def tex_to_text(s):
    repl = [(r"\tau","τ"),(r"\langle r^2\rangle","&lt;r<super>2</super>&gt;"),(r"\approx","≈"),
            (r"\sim","~"),(r"\cdot","·"),(r"\%","%"),(r"\theta^*","θ<super>§</super>"),(r"N^*","N<super>§</super>"),
            (r"\times","×"),(r"\le","≤"),(r"\ge","≥"),(r"\theta","θ"),
            (r"\alpha","α"),(r"\sum","Σ"),(r"\pm","±"),(r"\in","∈"),
            (r"\rightarrow","→"),(r"\mathrm{ext}","ext"),(r"\mathrm{net}","net"),
            (r"\mathrm{effectiveness}","effectiveness"),(r"\mathrm{fuel}","fuel"),
            (r"\mathrm{upper}","upper"),(r"\mathrm{seed}","seed"),
            (r"\mathrm{asinh}","asinh"),(r"\mathrm{eff}","eff"),
            (r"\text{ today}"," today"),(r"\quad","  "), (r"\qquad","    "),
            (r"\{","{"),(r"\}","}"),(r"\,"," ")]
    for a,b in repl: s = s.replace(a,b)
    s = re.sub(r"10\^\{(-?\d+)\}", r"10<super>\1</super>", s)
    s = re.sub(r"\^\{([^}]*)\}", r"<super>\1</super>", s)
    s = re.sub(r"_\{([^}]*)\}", r"<sub>\1</sub>", s)
    s = re.sub(r"_([A-Za-z0-9])", r"<sub>\1</sub>", s)
    s = s.replace("$","")
    return s

def inline(s):
    s = html.escape(s.strip())
    codes=[]
    def _stash(m):
        codes.append(m.group(1)); return f"\x00{len(codes)-1}\x00"
    s = re.sub(r"`([^`]+?)`", _stash, s)
    s = tex_to_text(s)
    for idx,code in enumerate(codes):
        s = s.replace(f"\x00{idx}\x00", f'<font face="Courier" size="8.5">{code}</font>')
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"<i>\1</i>", s)
    s = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r'<link href="\2" color="#1a4f8a">\1</link>', s)
    s = s.replace("§","*")
    # bare URLs
    s = re.sub(r"(https://github\.com/[^\s<]+)", r'<link href="\1" color="#1a4f8a">\1</link>', s)
    return s

styles = {
 "title": ParagraphStyle("title", fontName="Times-Bold", fontSize=19, leading=23, alignment=TA_CENTER, spaceAfter=6),
 "subtitle": ParagraphStyle("subtitle", fontName="Times-Roman", fontSize=10.5, leading=14, alignment=TA_CENTER, textColor=colors.HexColor("#444444"), spaceAfter=2),
 "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=12, leading=15, spaceBefore=14, spaceAfter=5, textColor=colors.HexColor("#123a5f")),
 "body": ParagraphStyle("body", fontName="Times-Roman", fontSize=10.5, leading=14.5, alignment=TA_JUSTIFY, spaceAfter=6),
 "abstract": ParagraphStyle("abstract", fontName="Times-Roman", fontSize=10, leading=14, alignment=TA_JUSTIFY, spaceAfter=4),
 "caption": ParagraphStyle("caption", fontName="Times-Italic", fontSize=9, leading=12, alignment=TA_CENTER, textColor=colors.HexColor("#333333"), spaceBefore=3, spaceAfter=8),
 "eq": ParagraphStyle("eq", fontName="Times-Italic", fontSize=11, leading=15, alignment=TA_CENTER, spaceBefore=4, spaceAfter=8),
 "ref": ParagraphStyle("ref", fontName="Times-Roman", fontSize=9.5, leading=13, alignment=TA_LEFT, leftIndent=14, firstLineIndent=-14, spaceAfter=3),
 "cell": ParagraphStyle("cell", fontName="Helvetica", fontSize=8.2, leading=10.5, alignment=TA_CENTER),
 "cellL": ParagraphStyle("cellL", fontName="Helvetica", fontSize=8.2, leading=10.5, alignment=TA_LEFT),
 "cellH": ParagraphStyle("cellH", fontName="Helvetica-Bold", fontSize=8.2, leading=10.5, alignment=TA_CENTER, textColor=colors.white),
}

def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8); canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawString(20*mm, 12*mm, "Maneuver Externality ML — simulation research, not for operational use")
    canvas.drawRightString(A4[0]-20*mm, 12*mm, str(doc.page))
    canvas.restoreState()

def main():
    lines = SRC.read_text(encoding="utf-8").splitlines()
    story, i, first_title = [], 0, True
    while i < len(lines):
        line = lines[i].rstrip()
        if not line.strip():
            i += 1; continue
        if line.startswith("# "):
            story.append(Paragraph(inline(line[2:]), styles["title"])); i += 1; continue
        if line.startswith("### "):
            story.append(Paragraph(inline(line[4:]), styles["h2"])); i += 1; continue
        if line.startswith("## "):
            story.append(Paragraph(inline(line[3:]), styles["h2"])); i += 1; continue
        if line.startswith("!["):
            m = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", line)
            img = (HERE / m.group(2)).resolve()
            story.append(Image(str(img), width=150*mm, height=150*mm*0.62, kind="proportional"))
            i += 1; continue
        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            data = []
            for r, row in enumerate(rows):
                data.append([Paragraph(inline(c), styles["cellH"] if r==0 else (styles["cellL"] if j==0 else styles["cell"]))
                             for j, c in enumerate(row)])
            t = Table(data, colWidths=[62*mm] + [22*mm]*(len(rows[0])-1), repeatRows=1)
            t.setStyle(TableStyle([
                ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#123a5f")),
                ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white, colors.HexColor("#eef3f8")]),
                ("GRID",(0,0),(-1,-1),0.4,colors.HexColor("#b9c9d8")),
                ("VALIGN",(0,0),(-1,-1),"MIDDLE"),
                ("TOPPADDING",(0,0),(-1,-1),3),("BOTTOMPADDING",(0,0),(-1,-1),3),
            ]))
            story.append(Spacer(1,4)); story.append(t); story.append(Spacer(1,2))
            continue
        if line.startswith("**dolan**") or line.startswith("Code and data:"):
            story.append(Paragraph(inline(line), styles["subtitle"])); i += 1
            if line.startswith("Code"):
                story.append(Spacer(1,4)); story.append(HRFlowable(width="100%", color=colors.HexColor("#123a5f"), thickness=0.7))
            continue
        # paragraph: gather until blank / heading / table / image
        buf = [line]; i += 1
        while i < len(lines) and lines[i].strip() and not lines[i].startswith(("#","|","![")):
            buf.append(lines[i].rstrip()); i += 1
        text = " ".join(buf)
        if text.startswith("**dolan**") or text.startswith("Code and data:"):
            story.append(Paragraph(inline(text), styles["subtitle"]))
            if text.startswith("Code"):
                story.append(Spacer(1,4)); story.append(HRFlowable(width="100%", color=colors.HexColor("#123a5f"), thickness=0.7))
        elif text.startswith("$$") or (text.startswith("$") and text.endswith("$")):
            story.append(Paragraph(inline(text.replace("$$","")), styles["eq"]))
        elif text.startswith("*Table") or text.startswith("*Figure"):
            story.append(Paragraph(inline(text), styles["caption"]))
        elif re.match(r"\[\d+\]", text):
            story.append(Paragraph(inline(text), styles["ref"]))
        elif text.startswith("**Keywords:**"):
            story.append(Paragraph(inline(text), styles["abstract"]))
            story.append(HRFlowable(width="100%", color=colors.HexColor("#b9c9d8"), thickness=0.5, spaceBefore=4))
        else:
            story.append(Paragraph(inline(text), styles["body"]))
    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=20*mm, rightMargin=20*mm,
                            topMargin=18*mm, bottomMargin=16*mm,
                            title="When Avoiding a Collision Creates One: The Maneuver Externality",
                            author="dolan")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"wrote {OUT}")

if __name__ == "__main__":
    main()
