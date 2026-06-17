
import os
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm


def create_pdf(summary: str, output_path: str = "data/reports/review_report.pdf") -> str:
    """
    Generate a PDF report from the AI summary string.
    Returns the path of the created file.
    """

    os.makedirs(os.path.dirname(output_path), exist_ok=True)


    pdf = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        rightMargin=2 * cm,
        leftMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
    )

    styles = getSampleStyleSheet()


    formatted_summary = summary.replace("\n", "<br/>")

    content = [
        Paragraph("Review Intelligence Report", styles["Title"]),
        Spacer(1, 24),
        Paragraph(formatted_summary, styles["BodyText"]),
    ]

    pdf.build(content)
    return output_path




