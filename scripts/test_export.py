import sys, traceback
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
from frontend.integration import assess, LOCAL
result = assess(LOCAL, 'vijayawada_floods')

# Temporarily make export_pdf NOT catch exceptions
from fpdf import FPDF
from engine.export import _now
import json

rows = result.rows
scenario = 'vijayawada_floods'
metrics = None

class Report(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(49, 214, 189)
        self.cell(0, 10, "DisasterLens AI – Damage Assessment Report", align="C", new_x="LMARGIN", new_y="NEXT")
        self.set_font("Helvetica", "", 9)
        self.set_text_color(160, 170, 185)
        self.cell(0, 6, f"Team CodeNova · IGNITE 2026 · Generated {_now()}", align="C", new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(0, 0, 0)
        self.ln(2)
    def footer(self):
        self.set_y(-13)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(130, 140, 155)
        self.cell(0, 6, f"Page {self.page_no()}", align="C")

pdf = Report(orientation="L", unit="mm", format="A4")
pdf.set_auto_page_break(auto=True, margin=14)
pdf.add_page()

pdf.set_font("Helvetica", "B", 11)
pdf.set_fill_color(14, 26, 44)
pdf.set_text_color(230, 240, 255)
pdf.cell(0, 8, f"Scenario: {scenario.replace('_',' ').title()} · {len(rows)} locations assessed",
         fill=True, new_x="LMARGIN", new_y="NEXT")
pdf.ln(3)

pdf.set_font("Helvetica", "I", 8)
pdf.set_text_color(180, 100, 60)
pdf.multi_cell(0, 5, "DISCLAIMER: Scores are AI-generated estimates.")
pdf.ln(4)

cols = ["#", "Location", "Priority", "Score", "Conf%", "Img", "Txt", "Conflict", "Review"]
widths = [9, 55, 22, 18, 18, 16, 16, 20, 20]
pdf.set_font("Helvetica", "B", 9)
pdf.set_fill_color(18, 29, 46)
pdf.set_text_color(49, 214, 189)
for col, w in zip(cols, widths):
    pdf.cell(w, 7, col, border=1, fill=True, align="C")
pdf.ln()

priority_colors = {
    "Critical": (239, 68, 68), "High": (249, 115, 22),
    "Moderate": (234, 179, 8), "Low": (34, 197, 94), "Unassessed": (100, 116, 139)
}

def fmt(v):
    return "—" if v is None else f"{v:.1f}"

pdf.set_font("Helvetica", "", 8)
for n, r in enumerate(rows, 1):
    fill = (n % 2 == 0)
    if fill:
        pdf.set_fill_color(14, 22, 36)
    else:
        pdf.set_fill_color(18, 29, 46)
    pc = priority_colors.get(r.get("priority", "Unassessed"), (160, 170, 185))
    vals = [
        str(n), r.get("location","")[:30], r.get("priority",""),
        fmt(r.get("priority_score")), fmt(r.get("confidence")),
        fmt(r.get("image_score")), fmt(r.get("text_score")),
        "YES" if r.get("conflict") else "No", "YES" if r.get("review_required") else "No",
    ]
    for col_i, (val, w) in enumerate(zip(vals, widths)):
        if col_i == 2:
            pdf.set_text_color(*pc)
        else:
            pdf.set_text_color(210, 220, 235)
        pdf.cell(w, 6, val, border=1, fill=True, align="C" if col_i != 1 else "L")
    pdf.ln()

out = bytes(pdf.output())
print("PDF OK:", len(out), "bytes — proper PDF!")
