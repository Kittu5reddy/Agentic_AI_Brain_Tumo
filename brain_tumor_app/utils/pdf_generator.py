"""
PDF Report Generator — Professional brain tumor analysis reports using ReportLab.
"""
import os
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, mm
from reportlab.lib.colors import HexColor, black, white
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage,
    PageBreak, HRFlowable,
)
from reportlab.lib import colors
import json


def _header_footer(canvas, doc):
    """Add header and footer to every page."""
    canvas.saveState()
    width, height = A4

    # Header bar
    canvas.setFillColor(HexColor("#0a0e1a"))
    canvas.rect(0, height - 60, width, 60, fill=True, stroke=False)

    canvas.setFillColor(HexColor("#06b6d4"))
    canvas.setFont("Helvetica-Bold", 16)
    canvas.drawString(30, height - 40, "Brain Tumor Analysis Report")

    canvas.setFillColor(HexColor("#8b5cf6"))
    canvas.setFont("Helvetica", 9)
    canvas.drawRightString(width - 30, height - 35, "AI-Powered Clinical Decision Support")
    canvas.drawRightString(width - 30, height - 48, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")

    # Footer
    canvas.setFillColor(HexColor("#374151"))
    canvas.rect(0, 0, width, 40, fill=True, stroke=False)

    canvas.setFillColor(HexColor("#9ca3af"))
    canvas.setFont("Helvetica-Oblique", 7)
    canvas.drawCentredString(
        width / 2, 22,
        "AI-Generated Report — All findings are assistive and require physician review. Not for standalone clinical diagnosis.",
    )
    canvas.drawCentredString(width / 2, 12, f"Page {doc.page}")

    canvas.restoreState()


def generate_pdf_report(analysis, patient, doctor, base_path: str, output_dir: str) -> str:
    """
    Generate a professional PDF report for a brain tumor analysis.

    Args:
        analysis: Analysis DB object
        patient: Patient DB object
        doctor: User DB object
        base_path: Base path of the application (for loading images)
        output_dir: Directory to save the PDF

    Returns:
        str: Path to the generated PDF file
    """
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"report_analysis_{analysis.id}_{timestamp}.pdf"
    filepath = os.path.join(output_dir, filename)

    doc = SimpleDocTemplate(
        filepath,
        pagesize=A4,
        topMargin=80,
        bottomMargin=60,
        leftMargin=40,
        rightMargin=40,
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        "CustomTitle",
        parent=styles["Title"],
        fontSize=20,
        textColor=HexColor("#06b6d4"),
        spaceAfter=12,
    )

    heading_style = ParagraphStyle(
        "CustomHeading",
        parent=styles["Heading2"],
        fontSize=14,
        textColor=HexColor("#8b5cf6"),
        spaceBefore=16,
        spaceAfter=8,
    )

    subheading_style = ParagraphStyle(
        "CustomSubheading",
        parent=styles["Heading3"],
        fontSize=11,
        textColor=HexColor("#06b6d4"),
        spaceBefore=10,
        spaceAfter=4,
    )

    body_style = ParagraphStyle(
        "CustomBody",
        parent=styles["Normal"],
        fontSize=10,
        leading=14,
        textColor=HexColor("#1f2937"),
    )

    disclaimer_style = ParagraphStyle(
        "Disclaimer",
        parent=styles["Normal"],
        fontSize=8,
        leading=10,
        textColor=HexColor("#ef4444"),
        alignment=TA_CENTER,
    )

    elements = []

    # ── Title ──────────────────────────────────────────────────────
    elements.append(Spacer(1, 10))
    elements.append(Paragraph("Brain Tumor Analysis Report", title_style))
    elements.append(HRFlowable(width="100%", color=HexColor("#06b6d4"), thickness=2))
    elements.append(Spacer(1, 12))

    # ── Patient Information ────────────────────────────────────────
    elements.append(Paragraph("Patient Information", heading_style))

    patient_data = [
        ["Patient Name:", patient.name if patient else "N/A",
         "Patient ID:", patient.patient_id_code if patient and patient.patient_id_code else "N/A"],
        ["Age:", str(patient.age) if patient and patient.age else "N/A",
         "Gender:", patient.gender if patient and patient.gender else "N/A"],
        ["Doctor:", doctor.username if doctor else "N/A",
         "Analysis Date:", analysis.created_at.strftime("%Y-%m-%d %H:%M") if analysis.created_at else "N/A"],
        ["Analysis ID:", str(analysis.id),
         "Status:", analysis.status.upper() if analysis.status else "N/A"],
    ]

    patient_table = Table(patient_data, colWidths=[90, 150, 90, 150])
    patient_table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("TEXTCOLOR", (0, 0), (0, -1), HexColor("#374151")),
        ("TEXTCOLOR", (2, 0), (2, -1), HexColor("#374151")),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("GRID", (0, 0), (-1, -1), 0.5, HexColor("#e5e7eb")),
        ("BACKGROUND", (0, 0), (-1, -1), HexColor("#f9fafb")),
    ]))
    elements.append(patient_table)
    elements.append(Spacer(1, 16))

    # ── MRI Images ─────────────────────────────────────────────────
    elements.append(Paragraph("MRI Scan Images", heading_style))

    # Try to include original and overlay images
    static_dir = os.path.join(base_path, "static")

    img_data = []
    for img_label, img_path_field in [("Original MRI", analysis.original_image_path),
                                       ("Tumor Overlay", analysis.overlay_image_path)]:
        if img_path_field:
            full_path = os.path.join(static_dir, img_path_field)
            if os.path.exists(full_path):
                try:
                    img = RLImage(full_path, width=200, height=200)
                    img_data.append([img_label, img])
                except Exception:
                    img_data.append([img_label, "Image not available"])
            else:
                img_data.append([img_label, "Image file not found"])

    if img_data:
        if len(img_data) == 2:
            img_table = Table(
                [[img_data[0][1], img_data[1][1]],
                 [img_data[0][0], img_data[1][0]]],
                colWidths=[220, 220],
            )
            img_table.setStyle(TableStyle([
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 1), (-1, 1), 9),
                ("TOPPADDING", (0, 1), (-1, 1), 6),
            ]))
            elements.append(img_table)
        else:
            for label, img in img_data:
                elements.append(Paragraph(label, subheading_style))
                if isinstance(img, str):
                    elements.append(Paragraph(img, body_style))
                else:
                    elements.append(img)

    elements.append(Spacer(1, 16))

    # ── Segmentation Results ───────────────────────────────────────
    elements.append(Paragraph("Segmentation Results", heading_style))

    severity_color = {"Low": "#10b981", "Medium": "#f59e0b", "High": "#ef4444"}.get(
        analysis.severity_level or "", "#6b7280"
    )

    seg_data = [
        ["Metric", "Value"],
        ["Tumor Detected", "YES" if analysis.tumor_detected else "NO"],
        ["Tumor Area (pixels)", str(analysis.tumor_area_pixels or 0)],
        ["Tumor Area (%)", f"{analysis.tumor_area_percent or 0:.2f}%"],
        ["Confidence Score", f"{analysis.confidence_score or 0:.4f}"],
        ["Severity Level", analysis.severity_level or "N/A"],
        ["Urgency Level", analysis.urgency_level or "N/A"],
        ["Processing Time", f"{analysis.processing_time_seconds or 0:.2f}s"],
    ]

    seg_table = Table(seg_data, colWidths=[200, 280])
    seg_table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("BACKGROUND", (0, 0), (-1, 0), HexColor("#1f2937")),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("GRID", (0, 0), (-1, -1), 0.5, HexColor("#d1d5db")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [HexColor("#ffffff"), HexColor("#f3f4f6")]),
        ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
    ]))
    elements.append(seg_table)
    elements.append(Spacer(1, 16))

    # ── Clinical Reasoning ─────────────────────────────────────────
    elements.append(Paragraph("Clinical Interpretation", heading_style))

    if analysis.clinical_reasoning:
        try:
            reasoning = json.loads(analysis.clinical_reasoning)
        except (json.JSONDecodeError, TypeError):
            reasoning = {"clinical_interpretation": analysis.clinical_reasoning}

        if reasoning.get("clinical_interpretation"):
            elements.append(Paragraph(reasoning["clinical_interpretation"], body_style))
            elements.append(Spacer(1, 8))

        if reasoning.get("possible_tumor_types"):
            elements.append(Paragraph("Possible Tumor Types:", subheading_style))
            for tt in reasoning["possible_tumor_types"]:
                elements.append(Paragraph(f"• {tt}", body_style))
            elements.append(Spacer(1, 6))

        if reasoning.get("key_observations"):
            elements.append(Paragraph("Key Observations:", subheading_style))
            for obs in reasoning["key_observations"]:
                elements.append(Paragraph(f"• {obs}", body_style))
            elements.append(Spacer(1, 6))

        if reasoning.get("explainability_notes"):
            elements.append(Paragraph("Model Explainability:", subheading_style))
            elements.append(Paragraph(reasoning["explainability_notes"], body_style))
    else:
        elements.append(Paragraph("Clinical reasoning data not available.", body_style))

    elements.append(Spacer(1, 16))

    # ── Risk Assessment ────────────────────────────────────────────
    elements.append(Paragraph("Risk Assessment", heading_style))

    if analysis.risk_summary:
        elements.append(Paragraph(analysis.risk_summary, body_style))
    elements.append(Spacer(1, 12))

    # ── Referral Recommendations ───────────────────────────────────
    elements.append(Paragraph("Referral & Recommendations", heading_style))

    if analysis.referral_specialist:
        elements.append(Paragraph(f"<b>Recommended Specialist:</b> {analysis.referral_specialist}", body_style))
        elements.append(Spacer(1, 6))

    if analysis.recommended_tests:
        elements.append(Paragraph("Recommended Tests:", subheading_style))
        try:
            tests = json.loads(analysis.recommended_tests)
            for test in tests:
                elements.append(Paragraph(f"• {test}", body_style))
        except (json.JSONDecodeError, TypeError):
            elements.append(Paragraph(analysis.recommended_tests, body_style))
        elements.append(Spacer(1, 6))

    if analysis.treatment_suggestions:
        elements.append(Paragraph("Treatment Suggestions:", subheading_style))
        try:
            treatments = json.loads(analysis.treatment_suggestions)
            for t in treatments:
                elements.append(Paragraph(f"• {t}", body_style))
        except (json.JSONDecodeError, TypeError):
            elements.append(Paragraph(analysis.treatment_suggestions, body_style))

    elements.append(Spacer(1, 20))

    # ── Disclaimer ─────────────────────────────────────────────────
    elements.append(HRFlowable(width="100%", color=HexColor("#ef4444"), thickness=1))
    elements.append(Spacer(1, 8))
    elements.append(Paragraph(
        "⚠ DISCLAIMER: This report has been generated by an AI-powered clinical decision support system. "
        "All findings, interpretations, and recommendations are assistive in nature and MUST be reviewed "
        "and validated by a qualified physician before any clinical decisions are made. "
        "This report is NOT a standalone clinical diagnosis.",
        disclaimer_style,
    ))

    # Build PDF
    doc.build(elements, onFirstPage=_header_footer, onLaterPages=_header_footer)

    return filepath
