"""Quick PDF debug script."""
import traceback
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))

from frontend.integration import assess, LOCAL

result = assess(LOCAL, 'vijayawada_floods')

try:
    from fpdf import FPDF

    class Report(FPDF):
        def header(self):
            self.set_font("Helvetica", "B", 14)
            self.set_text_color(49, 214, 189)
            self.cell(0, 10, "DisasterLens AI", align="C", new_x="LMARGIN", new_y="NEXT")
        def footer(self):
            self.set_y(-13)
            self.set_font("Helvetica", "I", 8)
            self.cell(0, 6, f"Page {self.page_no()}", align="C")

    pdf = Report(orientation="L", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_fill_color(14, 26, 44)
    pdf.set_text_color(230, 240, 255)
    pdf.cell(0, 8, "Scenario: vijayawada_floods", fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    for n, r in enumerate(result.rows, 1):
        pdf.set_font("Helvetica", "", 8)
        pdf.set_text_color(210, 220, 235)
        line = f"{n}. {r['location']} | {r['priority']} | Score: {r['priority_score']}"
        pdf.cell(0, 6, line, new_x="LMARGIN", new_y="NEXT")

    out = bytes(pdf.output())
    print("PDF OK:", len(out), "bytes")

except Exception:
    traceback.print_exc()
