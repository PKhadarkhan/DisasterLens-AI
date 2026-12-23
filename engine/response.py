"""A4 response sheet. Keep score, uncertainty and review status on the same line."""
import io


def response_pdf(rows, scenario, minimum, total, mode):
    if not rows:
        raise ValueError("No locations match the active filters")
    from frontend.records import ranked
    ordered = ranked(rows)
    try:
        from matplotlib.backends.backend_pdf import PdfPages
        from matplotlib.figure import Figure
        from matplotlib.patches import Rectangle
    except ImportError:
        from engine.export import export_pdf
        return export_pdf(ordered, f"{scenario} - {len(rows)} of {total} - support >= {minimum}")

    def fmt(v):
        return "—" if v is None else f"{v:.1f}"

    output = io.BytesIO()
    per_page = 12
    ink, teal = "#142c41", "#00685f"
    stamp = str(rows[0].get("assessment_timestamp", ""))[:19].replace("T", " ")
    with PdfPages(output, metadata={"Title": "DisasterLens response priorities"}) as pdf:
        for offset in range(0, len(rows), per_page):
            fig = Figure(figsize=(210/25.4, 297/25.4))
            ax = fig.add_axes([0, 0, 1, 1])
            ax.set_xlim(0, 595)
            ax.set_ylim(842, 0)
            ax.axis("off")

            def text(x, y, value, size=9, bold=False, color=ink, align="left"):
                ax.text(x, y, str(value), fontsize=size, fontweight="bold" if bold else "normal",
                        color=color, va="center", ha=align, parse_math=False)

            def band(y, h, color):
                ax.add_patch(Rectangle((32, y), 531, h, color=color, linewidth=0))

            text(34, 40, "DISASTERLENS   /   REVIEW COPY", 10, True, teal)
            text(560, 40, f"{stamp} UTC", 9, align="right")
            text(34, 72, "Response priorities", 23, True)
            text(34, 100, scenario.replace("_"," ").title() + "   /   " + mode, 11)
            text(34, 123, f"{len(rows)} of {total} locations   •   Minimum support {minimum}%   •   "
                 f"{sum(r['conflict'] for r in rows)} conflicts   •   "
                 f"{sum(r['review_required'] for r in rows)} to review", 9, True, teal)
            band(143, 28, ink)
            for x, label in [(39,"#"), (63,"Location / coordinates"), (268,"Priority"),
                             (343,"Score"), (391,"Support"), (451,"Review"), (509,"Conflict")]:
                text(x, 157, label, 8, True, "white")
            for i, r in enumerate(ordered[offset:offset+per_page]):
                y = 171 + 43*i
                if i % 2 == 0:
                    band(y, 43, "#eef4f6")
                text(39, y+15, offset+i+1, 9, True)
                name = r["location"]
                text(63, y+14, name if len(name)<=33 else name[:32]+"…", 9, True)
                text(63, y+30, f"{r['latitude']:.4f}, {r['longitude']:.4f}", 8)
                text(268, y+14, r["priority"], 9, True)
                text(343, y+14, fmt(r["priority_score"]), 9, True)
                text(391, y+14, fmt(r["confidence"])+"%")
                text(451, y+14, "Yes" if r["review_required"] else "—")
                text(509, y+14, "Yes" if r["conflict"] else "—", 9, r["conflict"],
                     "#a63919" if r["conflict"] else ink)
                text(268, y+30, f"Points    Image {fmt(r['image_contribution'])}    Report {fmt(r['text_contribution'])}", 8)
            band(701, 1.5, teal)
            text(34, 723, "Verify before action", 12, True, teal)
            text(34, 745, "Demo / historical screening only. Scores do not establish damage or safety.", 9)
            text(34, 761, "Support is heuristic. A gap of 35+ points flags a conflict. Dashes indicate missing values or no flag.", 8)
            text(34, 777, "Ranks use the visible subset. Filters may omit urgent reports. Check the full evidence before use.", 8)
            text(34, 807, "Team CodeNova   /   DisasterLens AI", 8, True)
            text(560, 807, f"{offset//per_page+1} / {(len(rows)+per_page-1)//per_page}", 8, align="right")
            pdf.savefig(fig)
    return output.getvalue()
