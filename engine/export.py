"""
Export engine: PDF, CSV, JSON, GeoJSON reports.
Uses optional fpdf2. Falls back to a raster PDF if unavailable.
"""
import csv
import io
import json
from datetime import datetime, timezone


EVIDENCE = ("image_method", "text_method", "feature_distance", "passage",
            "refit_p10", "refit_p90", "clip_before", "clip_after", "clip_delta",
            "image_contribution", "text_contribution", "image_weight", "text_weight",
            "disagreement", "image_quality", "text_quality", "image_evidence", "text_evidence",
            "image_source", "report_source", "data_kind")


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


# ── CSV ────────────────────────────────────────────────────────────────────────

def export_csv(rows: list) -> bytes:
    """Export assessment rows as UTF-8 CSV."""
    if not rows:
        return b""
    fields = ["rank", "scenario_id", "location", "latitude", "longitude", "priority", "priority_score",
              "confidence", "image_score", "text_score", "conflict", "review_required",
              "explanation", "assessment_timestamp", "report", "before_image_path", "image_path", *EVIDENCE]
    out = io.StringIO(newline="")
    w = csv.writer(out)
    w.writerow(fields)
    for n, r in enumerate(rows, 1):
        def safe(v):
            if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")):
                return "'" + v
            return v
        w.writerow([safe(n if f == "rank" else r.get(f, "")) for f in fields])
    return out.getvalue().encode("utf-8-sig")


# ── GeoJSON ────────────────────────────────────────────────────────────────────

def export_geojson(rows: list) -> bytes:
    """Export assessed locations as GeoJSON FeatureCollection."""
    features = []
    for r in rows:
        lat = r.get("latitude")
        lon = r.get("longitude")
        if lat is None or lon is None:
            continue
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [lon, lat]},
            "properties": {
                **{key: r.get(key) for key in (*EVIDENCE, "image_score", "text_score")},
                "location":    r.get("location", ""),
                "priority":    r.get("priority", ""),
                "score":       r.get("priority_score"),
                "confidence":  r.get("confidence"),
                "conflict":    r.get("conflict", False),
                "review":      r.get("review_required", False),
                "explanation": r.get("explanation", ""),
                "timestamp":   r.get("assessment_timestamp", ""),
            }
        })
    return json.dumps({
        "type": "FeatureCollection",
        "features": features,
        "metadata": {"generated": _now(), "source": "DisasterLens AI · CodeNova · IGNITE 2026"},
    }, indent=2).encode("utf-8")


# ── JSON ───────────────────────────────────────────────────────────────────────

def export_json(rows: list, scenario: str, metrics: dict = None) -> bytes:
    """Export full analysis results as JSON."""
    return json.dumps({
        "generated":  _now(),
        "scenario":   scenario,
        "source":     "DisasterLens AI · CodeNova · IGNITE 2026",
        "disclaimer": "Scores are AI estimates for decision support only. Verify before action.",
        "locations":  rows,
        "evaluation": metrics,
    }, indent=2, default=str).encode("utf-8")


# ── PDF ────────────────────────────────────────────────────────────────────────

def _safe(text: str) -> str:
    """Remove non-latin-1 chars for core FPDF fonts."""
    return text.encode("latin-1", errors="replace").decode("latin-1")


def export_pdf(rows: list, scenario: str, metrics: dict = None) -> bytes:
    """
    Generate a PDF assessment report.
    Uses fpdf2 if available; falls back to a raster PDF encoded as bytes.
    """
    try:
        from fpdf import FPDF

        class Report(FPDF):
            def header(self):
                self.set_font("Helvetica", "B", 14)
                self.set_text_color(49, 214, 189)
                self.cell(0, 10, _safe("DisasterLens AI - Damage Assessment Report"),
                          align="C", new_x="LMARGIN", new_y="NEXT")
                self.set_font("Helvetica", "", 9)
                self.set_text_color(160, 170, 185)
                self.cell(0, 6, _safe(f"Team CodeNova | IGNITE 2026 | Generated {_now()}"),
                          align="C", new_x="LMARGIN", new_y="NEXT")
                self.set_text_color(0, 0, 0)
                self.ln(2)

            def footer(self):
                self.set_y(-13)
                self.set_font("Helvetica", "I", 8)
                self.set_text_color(130, 140, 155)
                self.cell(0, 6, _safe(f"Page {self.page_no()} | DisasterLens AI | For demonstration only"),
                          align="C")

        pdf = Report(orientation="L", unit="mm", format="A4")
        pdf.set_auto_page_break(auto=True, margin=14)
        pdf.add_page()

        # Scenario summary
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_fill_color(14, 26, 44)
        pdf.set_text_color(230, 240, 255)
        pdf.cell(0, 8, _safe(f"Scenario: {scenario.replace('_',' ').title()} | {len(rows)} locations assessed"),
                 fill=True, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)

        # Disclaimer
        pdf.set_font("Helvetica", "I", 8)
        pdf.set_text_color(180, 100, 60)
        pdf.multi_cell(0, 5, _safe(
            "DISCLAIMER: Scores are AI-generated estimates using simulated/historical data. "
            "These are decision-support tools only and must be verified by qualified personnel before "
            "any emergency response action."))
        pdf.ln(4)

        # Table header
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
            # Priority color
            pc = priority_colors.get(r.get("priority", "Unassessed"), (160, 170, 185))
            vals = [
                str(n), _safe(r.get("location","")[:30]),
                _safe(r.get("priority","")), fmt(r.get("priority_score")),
                fmt(r.get("confidence")), fmt(r.get("image_score")),
                fmt(r.get("text_score")),
                "YES" if r.get("conflict") else "No",
                "YES" if r.get("review_required") else "No",
            ]
            for col_i, (val, w) in enumerate(zip(vals, widths)):
                if col_i == 2:
                    pdf.set_text_color(*pc)
                else:
                    pdf.set_text_color(210, 220, 235)
                pdf.cell(w, 6, val, border=1, fill=True, align="C" if col_i != 1 else "L")
            pdf.ln()

        # Explanation section
        pdf.ln(5)
        pdf.set_font("Helvetica", "B", 10)
        pdf.set_text_color(49, 214, 189)
        pdf.cell(0, 7, "Evidence Explanations", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 8)
        for r in rows:
            if r.get("explanation"):
                pdf.set_text_color(230, 240, 255)
                pdf.set_font("Helvetica", "B", 8)
                pdf.cell(0, 5, _safe(r.get("location","")), new_x="LMARGIN", new_y="NEXT")
                pdf.set_font("Helvetica", "", 7.5)
                pdf.set_text_color(180, 195, 215)
                pdf.multi_cell(0, 4.5, _safe(r.get("explanation","")))
                pdf.ln(1)

        # Evaluation
        if metrics:
            pdf.add_page()
            pdf.set_font("Helvetica", "B", 10)
            pdf.set_text_color(49, 214, 189)
            pdf.cell(0, 7, "Model Evaluation", new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", "", 8)
            pdf.set_text_color(210, 220, 235)
            pdf.multi_cell(0, 5, json.dumps(metrics, indent=2, default=str))

        return bytes(pdf.output())

    except Exception:
        return _pillow_pdf(rows, scenario, metrics)


def _pillow_pdf(rows, scenario, metrics):
    """Portable image-backed PDF for installations without fpdf2."""
    from PIL import Image, ImageDraw, ImageFont
    from textwrap import wrap

    pages = []
    font = ImageFont.load_default(size=18)
    header = ImageFont.load_default(size=25)
    lines = ["Screening only. Confidence is heuristic support. Verify every assessment."]
    for i, row in enumerate(rows, 1):
        lines.extend(["", f"{i}. {row['location']} | {row['priority']} | "
                      f"Score {row.get('priority_score')} | Review {row.get('review_required')}"])
        lines.extend(wrap(str(row.get("explanation", "")), 80))
    if metrics:
        lines.extend(wrap(json.dumps(metrics), 80))
    for start in range(0, len(lines), 49):
        page = Image.new("RGB", (1240, 1754), "white")
        draw = ImageDraw.Draw(page)
        draw.text((64, 55), f"DisasterLens AI / {scenario} / {len(pages)+1}", "#12465a", font=header)
        for j, line in enumerate(lines[start:start+49]):
            draw.text((64, 128+j*31), line, "#172534", font=font)
        pages.append(page)
    output = io.BytesIO()
    pages[0].save(output, "PDF", save_all=True, append_images=pages[1:], resolution=150)
    return output.getvalue()
