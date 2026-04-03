"""
PDF report generator for Retinal A-eye using ReportLab.

Produces a professional medical-style screening report with:
  - Branded header
  - Patient demographics
  - Retinal images (original + Grad-CAM heatmap)
  - AI prediction, confidence, explanation
  - Clinical recommendation & disclaimer
"""

import io
import base64
import logging
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image as RLImage,
    Table,
    TableStyle,
    HRFlowable,
)
from PIL import Image as PILImage

logger = logging.getLogger("retinal-a-eye.report")

# ── Colour palette ───────────────────────────────────────────────────

BRAND_BLUE = colors.HexColor("#00c3ff")
BRAND_DARK = colors.HexColor("#0a0f1a")
DARK_TEXT = colors.HexColor("#2d2d2d")
MUTED_TEXT = colors.HexColor("#666666")
WARNING_BG = colors.HexColor("#fff8e1")
WARNING_BORDER = colors.HexColor("#c8960a")
SUCCESS_GREEN = colors.HexColor("#228b22")
RISK_AMBER = colors.HexColor("#c89600")

PAGE_WIDTH, PAGE_HEIGHT = A4
MARGIN = 20 * mm


def _b64_to_rl_image(data_uri: str, width: float, height: float) -> RLImage | None:
    """Convert a base64 data-URI string to a ReportLab Image flowable."""
    try:
        if "," in data_uri:
            data_uri = data_uri.split(",", 1)[1]
        raw = base64.b64decode(data_uri)
        return RLImage(io.BytesIO(raw), width=width, height=height)
    except Exception as exc:
        logger.warning(f"Could not decode base64 image: {exc}")
        return None


def _bytes_to_rl_image(image_bytes: bytes, width: float, height: float) -> RLImage | None:
    """Convert raw image bytes to a ReportLab Image flowable."""
    try:
        return RLImage(io.BytesIO(image_bytes), width=width, height=height)
    except Exception as exc:
        logger.warning(f"Could not create image from bytes: {exc}")
        return None


# ── Main generator ───────────────────────────────────────────────────

def generate_report_pdf(
    patient_name: str,
    patient_age: str,
    patient_gender: str,
    prediction: str,
    confidence: float,
    description: str,
    features: list[str],
    recommendation: str,
    image_bytes: bytes | None = None,
    heatmap_b64: str | None = None,
    original_b64: str | None = None,
) -> bytes:
    """
    Generate a polished PDF report and return it as bytes.
    """

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=MARGIN,
        rightMargin=MARGIN,
        topMargin=MARGIN,
        bottomMargin=MARGIN,
    )

    styles = getSampleStyleSheet()

    # Custom styles
    styles.add(ParagraphStyle(
        "BrandTitle",
        parent=styles["Title"],
        fontSize=24,
        textColor=BRAND_BLUE,
        spaceAfter=2 * mm,
        alignment=TA_LEFT,
    ))
    styles.add(ParagraphStyle(
        "Subtitle",
        parent=styles["Normal"],
        fontSize=11,
        textColor=MUTED_TEXT,
        spaceAfter=1 * mm,
    ))
    styles.add(ParagraphStyle(
        "SectionHead",
        parent=styles["Heading2"],
        fontSize=14,
        textColor=BRAND_BLUE,
        spaceBefore=6 * mm,
        spaceAfter=3 * mm,
    ))
    styles.add(ParagraphStyle(
        "BodyText2",
        parent=styles["Normal"],
        fontSize=10,
        textColor=DARK_TEXT,
        leading=14,
    ))
    styles.add(ParagraphStyle(
        "DisclaimerText",
        parent=styles["Normal"],
        fontSize=7,
        textColor=colors.HexColor("#96821e"),
        leading=10,
    ))
    styles.add(ParagraphStyle(
        "DisclaimerHead",
        parent=styles["Normal"],
        fontSize=8,
        textColor=colors.HexColor("#96821e"),
        fontName="Helvetica-Bold",
    ))

    story: list = []

    # ── Header ───────────────────────────────────────────────────────

    story.append(Paragraph("Retinal A-eye™", styles["BrandTitle"]))
    story.append(Paragraph("AI Retinal Screening Report", styles["Subtitle"]))
    story.append(Paragraph(
        f"Generated: {datetime.now().strftime('%B %d, %Y at %I:%M %p')}",
        ParagraphStyle("DateLine", parent=styles["Normal"], fontSize=9, textColor=MUTED_TEXT),
    ))
    story.append(Spacer(1, 3 * mm))
    story.append(HRFlowable(
        width="100%", thickness=1, color=BRAND_BLUE, spaceAfter=4 * mm,
    ))

    # ── Patient Details ──────────────────────────────────────────────

    story.append(Paragraph("Patient Details", styles["SectionHead"]))

    patient_data = [
        ["Name:", patient_name],
        ["Age:", str(patient_age)],
        ["Gender:", patient_gender or "—"],
        ["Date:", datetime.now().strftime("%d/%m/%Y")],
    ]

    patient_table = Table(patient_data, colWidths=[30 * mm, 120 * mm])
    patient_table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("TEXTCOLOR", (0, 0), (-1, -1), DARK_TEXT),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(patient_table)

    # ── Retinal Images ───────────────────────────────────────────────

    story.append(Paragraph("Retinal Images", styles["SectionHead"]))

    img_width = 70 * mm
    img_height = 52 * mm
    image_row = []
    label_row = []

    # Original image
    rl_original = None
    if original_b64:
        rl_original = _b64_to_rl_image(original_b64, img_width, img_height)
    elif image_bytes:
        rl_original = _bytes_to_rl_image(image_bytes, img_width, img_height)

    if rl_original:
        image_row.append(rl_original)
        label_row.append(Paragraph("Original Fundus", ParagraphStyle(
            "ImgLabel", parent=styles["Normal"], fontSize=9, textColor=MUTED_TEXT, alignment=TA_CENTER,
        )))
    else:
        image_row.append(Paragraph("[Original image unavailable]", styles["BodyText2"]))
        label_row.append(Paragraph("", styles["BodyText2"]))

    # Heatmap image
    if heatmap_b64:
        rl_heatmap = _b64_to_rl_image(heatmap_b64, img_width, img_height)
        if rl_heatmap:
            image_row.append(rl_heatmap)
            label_row.append(Paragraph("Grad-CAM Heatmap", ParagraphStyle(
                "ImgLabel2", parent=styles["Normal"], fontSize=9, textColor=MUTED_TEXT, alignment=TA_CENTER,
            )))
        else:
            image_row.append(Paragraph("[Heatmap unavailable]", styles["BodyText2"]))
            label_row.append(Paragraph("", styles["BodyText2"]))

    col_count = len(image_row)
    col_width = (PAGE_WIDTH - 2 * MARGIN) / col_count if col_count else PAGE_WIDTH - 2 * MARGIN

    if image_row:
        img_table = Table([image_row, label_row], colWidths=[col_width] * col_count)
        img_table.setStyle(TableStyle([
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
            ("TOPPADDING", (0, 1), (-1, 1), 2),
        ]))
        story.append(img_table)

    # ── AI Analysis Result ───────────────────────────────────────────

    story.append(Paragraph("AI Analysis Result", styles["SectionHead"]))

    is_normal = "normal" in prediction.lower()
    status_text = "Normal" if is_normal else "At Risk"
    status_color = SUCCESS_GREEN if is_normal else RISK_AMBER

    result_data = [
        ["Prediction:", prediction],
        ["Confidence:", f"{confidence:.1f}%"],
        ["Status:", status_text],
    ]

    result_table = Table(result_data, colWidths=[30 * mm, 120 * mm])
    result_styles = [
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 11),
        ("TEXTCOLOR", (0, 0), (-1, -1), DARK_TEXT),
        ("TEXTCOLOR", (1, 2), (1, 2), status_color),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
    ]
    result_table.setStyle(TableStyle(result_styles))
    story.append(result_table)

    # ── AI Explanation ───────────────────────────────────────────────

    story.append(Paragraph("AI Explanation", styles["SectionHead"]))

    explanation = (
        f"AI analysis suggests possible signs of <b>{prediction}</b>. "
        f"{description} {recommendation}"
    )
    story.append(Paragraph(explanation, styles["BodyText2"]))
    story.append(Spacer(1, 3 * mm))

    if features:
        story.append(Paragraph("<b>Key Indicators:</b>", styles["BodyText2"]))
        story.append(Spacer(1, 1 * mm))
        for feat in features:
            story.append(Paragraph(f"  •  {feat}", styles["BodyText2"]))

    # ── Grad-CAM Explanation ─────────────────────────────────────────

    if heatmap_b64:
        story.append(Paragraph("Grad-CAM Analysis", styles["SectionHead"]))
        gradcam_text = (
            "The Grad-CAM (Gradient-weighted Class Activation Mapping) heatmap above "
            "highlights the regions of the retinal image that most influenced the AI model's "
            "prediction. Red/warm areas indicate high activation (strong contribution to the "
            "diagnosis), while blue/cool areas indicate low activation. This provides visual "
            "interpretability of the model's decision-making process and helps clinicians "
            "understand which anatomical features the AI focused on during analysis."
        )
        story.append(Paragraph(gradcam_text, styles["BodyText2"]))

    # ── Disclaimer ───────────────────────────────────────────────────

    story.append(Spacer(1, 10 * mm))
    story.append(HRFlowable(
        width="100%", thickness=0.5, color=WARNING_BORDER, spaceAfter=3 * mm,
    ))
    story.append(Paragraph("DISCLAIMER", styles["DisclaimerHead"]))
    story.append(Spacer(1, 1 * mm))
    disclaimer = (
        "This is an AI-based screening tool and not a medical diagnosis. "
        "Results should be reviewed by a qualified ophthalmologist. "
        "Retinal A-eye is intended for screening purposes only and should not "
        "replace professional medical advice, diagnosis, or treatment."
    )
    story.append(Paragraph(disclaimer, styles["DisclaimerText"]))

    # ── Build PDF ────────────────────────────────────────────────────

    doc.build(story)
    return buf.getvalue()
