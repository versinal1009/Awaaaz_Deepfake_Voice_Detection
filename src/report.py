"""
report.py  —  builds the downloadable PDF case report.
"""
import io
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ICON = {"pass": "PASS", "warn": "WARNING", "info": "INFO"}


def build_pdf(filename, result, tests, cause, timeline_png, spectrogram_png):
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.8 * cm, bottomMargin=1.8 * cm)
    ss = getSampleStyleSheet()
    body = ss["BodyText"]
    story = [
        Paragraph("Deepfake Voice Analysis — Case Report", ss["Title"]),
        Paragraph(f"File: <b>{filename}</b> &nbsp;&nbsp; Generated: {datetime.now():%Y-%m-%d %H:%M}", body),
        Spacer(1, 10),
        Paragraph(f"<b>Verdict:</b> {result['verdict']} &nbsp;&nbsp; "
                  f"<b>Confidence:</b> {result['confidence']:.0%}", ss["Heading2"]),
        Paragraph(f"<b>Most likely cause:</b> {cause}", body),
    ]
    if result["segments"]:
        segs = ", ".join(f"{a:.1f}–{b:.1f} s" for a, b in result["segments"])
        story.append(Paragraph(f"<b>Suspicious segments:</b> {segs} (±0.5 s)", body))
    story += [Spacer(1, 8), Paragraph("Timeline (fake probability per window)", ss["Heading3"]),
              Image(io.BytesIO(timeline_png), width=16 * cm, height=5 * cm),
              Paragraph("Tests run", ss["Heading3"])]

    rows = [["Test", "Result", "Detail"]]
    for t in tests:
        rows.append([t["name"], ICON[t["status"]], Paragraph(t["detail"], body)])
    tbl = Table(rows, colWidths=[4 * cm, 2.3 * cm, 10.7 * cm])
    style = [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#222222")),
             ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
             ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
             ("VALIGN", (0, 0), (-1, -1), "TOP")]
    for i, t in enumerate(tests, start=1):
        c = {"pass": "#d8f0d8", "warn": "#fde2c4", "info": "#e4e8f0"}[t["status"]]
        style.append(("BACKGROUND", (1, i), (1, i), colors.HexColor(c)))
    tbl.setStyle(TableStyle(style))
    story += [tbl, Spacer(1, 8), Paragraph("Spectrogram", ss["Heading3"]),
              Image(io.BytesIO(spectrogram_png), width=16 * cm, height=5 * cm), Spacer(1, 8),
              Paragraph("<b>Limitations:</b> This is a statistical estimate, not proof. Timestamps are "
                        "accurate to about ±0.5 s. Edits shorter than ~0.5 s, new AI voice generators, "
                        "non-English speech, music and heavy noise can all cause errors. "
                        "The uploaded audio was deleted after analysis.", body)]
    doc.build(story)
    return buf.getvalue()
