"""
generate_report.py
------------------
Builds EduPredict_Project_Report.pdf using ReportLab.
Includes project description, ML approach, actual model metrics,
setup instructions, actual test results, and captured application
screenshots (only embedded if the PNG files exist).
"""

from __future__ import annotations

import json
import os
from datetime import datetime

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
METRICS_PATH = os.path.join(BASE_DIR, "models", "model_metrics.json")
TEST_RESULTS_PATH = os.path.join(BASE_DIR, "test_results.json")
SCREENSHOTS_DIR = os.path.join(BASE_DIR, "screenshots")
OUTPUT_PDF = os.path.join(BASE_DIR, "EduPredict_Project_Report.pdf")

INDIGO = colors.HexColor("#4f46e5")
INDIGO_DARK = colors.HexColor("#312e81")
INDIGO_LIGHT = colors.HexColor("#eef2ff")
SLATE = colors.HexColor("#334155")
MUTED = colors.HexColor("#64748b")
BORDER = colors.HexColor("#cbd5e1")
GREEN = colors.HexColor("#059669")
RED = colors.HexColor("#dc2626")
BG_ALT = colors.HexColor("#f8fafc")


def fit_image(path: str, max_w: float, max_h: float) -> Image:
    """Create a ReportLab Image scaled cleanly to fit within max_w x max_h."""
    with PILImage.open(path) as img:
        w, h = img.size
    ratio = min(max_w / w, max_h / h)
    return Image(path, width=w * ratio, height=h * ratio)


def build_report() -> str:
    if not os.path.exists(METRICS_PATH):
        raise FileNotFoundError(
            "models/model_metrics.json not found. Run train_model.py first."
        )

    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    test_results = []
    if os.path.exists(TEST_RESULTS_PATH):
        with open(TEST_RESULTS_PATH, "r", encoding="utf-8") as f:
            test_results = json.load(f)

    doc = SimpleDocTemplate(
        OUTPUT_PDF,
        pagesize=A4,
        rightMargin=1.7 * cm,
        leftMargin=1.7 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.6 * cm,
        title="EduPredict — Student Performance Predictor Report",
        author="EduPredict Student Project",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=24,
        leading=30,
        textColor=colors.white,
        alignment=1,
    )
    subtitle_style = ParagraphStyle(
        "DocSub",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=12,
        leading=17,
        textColor=colors.HexColor("#e0e7ff"),
        alignment=1,
    )
    h1_style = ParagraphStyle(
        "H1",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=14,
        leading=19,
        textColor=INDIGO_DARK,
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.8,
        leading=14.2,
        textColor=SLATE,
        spaceAfter=6,
    )
    bullet_style = ParagraphStyle(
        "Bullet",
        parent=body_style,
        leftIndent=14,
        bulletIndent=4,
        spaceAfter=3.5,
    )
    code_style = ParagraphStyle(
        "CodeBlock",
        parent=styles["Normal"],
        fontName="Courier",
        fontSize=8.8,
        leading=13,
        textColor=colors.HexColor("#1e293b"),
        backColor=BG_ALT,
        borderColor=BORDER,
        borderWidth=0.6,
        borderPadding=8,
        spaceBefore=4,
        spaceAfter=8,
    )
    caption_style = ParagraphStyle(
        "Caption",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8.5,
        textColor=MUTED,
        alignment=1,
        spaceBefore=4,
        spaceAfter=10,
    )
    note_style = ParagraphStyle(
        "Disclosure",
        parent=body_style,
        backColor=colors.HexColor("#eff6ff"),
        borderColor=colors.HexColor("#bfdbfe"),
        borderWidth=0.8,
        borderPadding=8,
        textColor=colors.HexColor("#1e3a8a"),
        fontSize=9,
    )

    content = []
    avail_w = A4[0] - 3.4 * cm

    # --- COVER BANNER ---
    banner_data = [
        [Spacer(1, 0.8 * cm)],
        [Paragraph("EduPredict", title_style)],
        [Paragraph("Student Performance Predictor", subtitle_style)],
        [Spacer(1, 0.25 * cm)],
        [
            Paragraph(
                "Full-Stack AI/ML Web Application &bull; B.Tech Project Report",
                subtitle_style,
            )
        ],
        [Spacer(1, 0.8 * cm)],
    ]
    banner = Table(banner_data, colWidths=[avail_w])
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), INDIGO),
                ("ROUNDEDCORNERS", [8, 8, 8, 8]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 16),
                ("RIGHTPADDING", (0, 0), (-1, -1), 16),
            ]
        )
    )
    content.append(Spacer(1, 1.5 * cm))
    content.append(banner)
    content.append(Spacer(1, 1.1 * cm))

    meta_rows = [
        ["Project Title", "EduPredict — Student Performance Predictor"],
        ["Technology Stack", "Python, Flask, HTML, CSS, JavaScript, Pandas, Scikit-learn"],
        ["ML Algorithm", metrics["model_name"]],
        ["Dataset", f"{metrics['total_samples']} synthetic student records (seed=42)"],
        ["Test Evaluation", f"R\u00b2 = {metrics['r2_score']:.4f}  |  MAE = {metrics['mae']:.2f}  |  RMSE = {metrics['rmse']:.2f}"],
        ["Report Generated", datetime.now().strftime("%d %B %Y")],
    ]
    meta_table = Table(meta_rows, colWidths=[4.5 * cm, avail_w - 4.5 * cm])
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), INDIGO_LIGHT),
                ("TEXTCOLOR", (0, 0), (0, -1), INDIGO_DARK),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 9.5),
                ("TEXTCOLOR", (1, 0), (1, -1), SLATE),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    content.append(meta_table)
    content.append(Spacer(1, 0.9 * cm))

    content.append(
        Paragraph(
            "<b>Synthetic Data Disclosure:</b> EduPredict is trained on a reproducible synthetic "
            "dataset created specifically for educational demonstration. All predicted marks are "
            "statistical estimates and must not be interpreted as guaranteed examination outcomes.",
            note_style,
        )
    )
    content.append(Spacer(1, 0.8 * cm))

    content.append(Paragraph("1. Project Overview", h1_style))
    content.append(
        Paragraph(
            "EduPredict is a beginner-friendly, full-stack AI/ML web application that helps students "
            "and educators estimate final examination marks out of 100 from common academic and study "
            "indicators. In addition to predicting a numeric score, the application classifies each "
            "student into one of four performance levels—<i>Needs Improvement</i>, <i>Average</i>, "
            "<i>Good</i>, or <i>Excellent</i>—and offers simple, personalized improvement suggestions.",
            body_style,
        )
    )
    content.append(
        Paragraph(
            "The system supports both single-student form predictions and batch predictions via CSV "
            "and Excel (.xlsx) uploads, complete with input validation, a downloadable sample template, "
            "summary statistics, offline HTML5 Canvas charts, and downloadable result files.",
            body_style,
        )
    )

    content.append(Paragraph("2. Key Features", h1_style))
    features = [
        "<b>Responsive Dashboard:</b> Summary statistics, Performance Level bar chart, Weekly Study Hours vs. Final Marks scatter plot with linear trend line, Model Feature Influence chart, and recent session predictions.",
        "<b>Single Student Form:</b> Accepts name, attendance %, weekly study hours, previous marks, assignment marks, midterm marks, class participation (1–10), sleep hours, tutoring support, and internet access.",
        "<b>Real Trained Regression Model:</b> Saved Scikit-learn Linear Regression pipeline predicting marks (0–100) and mapping them into four performance levels.",
        "<b>Batch CSV / Excel Upload:</b> Validates headers and every row clearly, previews predicted results, plots batch distribution, and exports downloadable CSV and Excel files.",
        "<b>Actionable Results Page:</b> Visual score ring gauge, performance level badge, submitted profile summary, and tailored study tips.",
        "<b>Error Handling &amp; Transparency:</b> Client and server validation, friendly 404/413/500 pages, and clear synthetic-data disclosure across the interface.",
    ]
    for f_text in features:
        content.append(Paragraph(f_text, bullet_style, bulletText="\u2022"))

    content.append(PageBreak())

    # --- SECTION 3: ML APPROACH ---
    content.append(Paragraph("3. Machine Learning Approach &amp; Dataset", h1_style))
    content.append(
        Paragraph(
            "To keep the solution reliable, fast, and easy to explain during a B.Tech viva, EduPredict "
            "uses a single Scikit-learn <b>Linear Regression</b> model wrapped inside a <b>Pipeline</b>. "
            "The synthetic dataset (<code>data/student_performance.csv</code>) contains "
            f"<b>{metrics['total_samples']}</b> rows generated with a fixed random seed (<code>seed=42</code>) "
            "for exact reproducibility. An 80/20 train-test split reserves "
            f"<b>{metrics['train_samples']}</b> rows for training and <b>{metrics['test_samples']}</b> rows for testing.",
            body_style,
        )
    )

    ml_rows = [
        ["Component", "Choice / Value"],
        ["Algorithm", "LinearRegression (Scikit-learn)"],
        ["Numeric Preprocessing", "StandardScaler on 7 numeric features"],
        ["Categorical Preprocessing", "OneHotEncoder(drop='if_binary') on tutoring_support & internet_access"],
        ["Train / Test Split", f"{metrics['train_samples']} train / {metrics['test_samples']} test (random_state=42)"],
        ["Average Final Marks", f"{metrics['avg_marks']} / 100 (Range: {metrics['min_marks']} – {metrics['max_marks']})"],
        ["Test R\u00b2 Score", f"{metrics['r2_score']:.4f}"],
        ["Test MAE", f"{metrics['mae']:.2f} marks"],
        ["Test RMSE", f"{metrics['rmse']:.2f} marks"],
    ]
    ml_table = Table(ml_rows, colWidths=[5.5 * cm, avail_w - 5.5 * cm])
    ml_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), INDIGO_DARK),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BG_ALT]),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 5.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    content.append(ml_table)
    content.append(Spacer(1, 0.35 * cm))

    content.append(Paragraph("3.1 Standardized Feature Influence", h1_style))
    coef_rows = [["Feature", "Standardized Coefficient"]]
    for item in metrics["feature_impacts"]:
        coef_rows.append([item["label"], f"{item['coefficient']:+.3f}"])
    coef_table = Table(coef_rows, colWidths=[avail_w - 5 * cm, 5 * cm])
    coef_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), INDIGO_LIGHT),
                ("TEXTCOLOR", (0, 0), (-1, 0), INDIGO_DARK),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BG_ALT]),
                ("FONTSIZE", (0, 0), (-1, -1), 8.8),
                ("ALIGN", (1, 0), (1, -1), "RIGHT"),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    content.append(coef_table)
    content.append(Spacer(1, 0.35 * cm))

    content.append(Paragraph("3.2 Performance Level Mapping", h1_style))
    dist = metrics["level_distribution"]
    level_rows = [
        ["Performance Level", "Marks Range", "Training Samples"],
        ["Needs Improvement", "0.00 – 49.99", str(dist.get("Needs Improvement", 0))],
        ["Average", "50.00 – 69.99", str(dist.get("Average", 0))],
        ["Good", "70.00 – 84.99", str(dist.get("Good", 0))],
        ["Excellent", "85.00 – 100.00", str(dist.get("Excellent", 0))],
    ]
    lvl_table = Table(level_rows, colWidths=[6 * cm, 5.5 * cm, avail_w - 11.5 * cm])
    lvl_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), INDIGO_LIGHT),
                ("TEXTCOLOR", (0, 0), (-1, 0), INDIGO_DARK),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BG_ALT]),
                ("FONTSIZE", (0, 0), (-1, -1), 8.8),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
            ]
        )
    )
    content.append(lvl_table)

    content.append(Paragraph("4. Setup &amp; Run Instructions", h1_style))
    content.append(
        Paragraph(
            "1. Install dependencies:<br/>"
            "pip install -r requirements.txt<br/><br/>"
            "2. (Optional) Regenerate dataset and retrain the model:<br/>"
            "python train_model.py<br/><br/>"
            "3. Start the Flask application:<br/>"
            "python app.py<br/><br/>"
            "4. Open in your browser:<br/>"
            "http://127.0.0.1:5000",
            code_style,
        )
    )

    if test_results:
        content.append(Paragraph("5. Automated Test Results", h1_style))
        t_rows = [["Test Case", "Status", "Notes"]]
        for tr in test_results:
            t_rows.append([tr["name"], tr["status"], tr["notes"]])
        t_table = Table(t_rows, colWidths=[5.2 * cm, 2.0 * cm, avail_w - 7.2 * cm])
        style_cmds = [
            ("BACKGROUND", (0, 0), (-1, 0), INDIGO_DARK),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BG_ALT]),
            ("FONTSIZE", (0, 0), (-1, -1), 8.3),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("ALIGN", (1, 0), (1, -1), "CENTER"),
            ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
            ("TOPPADDING", (0, 0), (-1, -1), 4.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ]
        for idx, tr in enumerate(test_results, start=1):
            c = GREEN if tr["status"] == "PASS" else RED
            style_cmds.append(("TEXTCOLOR", (1, idx), (1, idx), c))
            style_cmds.append(("FONTNAME", (1, idx), (1, idx), "Helvetica-Bold"))
        t_table.setStyle(TableStyle(style_cmds))
        content.append(t_table)

    # --- SECTION 6: SCREENSHOTS (only if actually captured) ---
    screenshot_specs = [
        ("dashboard.png", "Figure 1: EduPredict Dashboard with summary statistics and Canvas charts."),
        ("predict.png", "Figure 2: Individual Student Prediction input form."),
        ("results.png", "Figure 3: Prediction Results page with score ring and personalized suggestions."),
        ("batch.png", "Figure 4: Batch CSV / Excel Upload page with validation guidance and template download."),
    ]
    existing_shots = [
        (os.path.join(SCREENSHOTS_DIR, fn), cap)
        for fn, cap in screenshot_specs
        if os.path.exists(os.path.join(SCREENSHOTS_DIR, fn))
    ]
    if existing_shots:
        content.append(PageBreak())
        content.append(Paragraph("6. Application Screenshots", h1_style))
        for i, (img_path, cap) in enumerate(existing_shots):
            if i == 2:
                content.append(PageBreak())
            img_flow = fit_image(img_path, max_w=avail_w, max_h=10.5 * cm)
            img_box = Table([[img_flow]], colWidths=[avail_w])
            img_box.setStyle(
                TableStyle(
                    [
                        ("BOX", (0, 0), (-1, -1), 0.75, BORDER),
                        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                        ("TOPPADDING", (0, 0), (-1, -1), 3),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                        ("LEFTPADDING", (0, 0), (-1, -1), 3),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                    ]
                )
            )
            content.append(img_box)
            content.append(Paragraph(cap, caption_style))

    # --- LIMITATIONS & FUTURE SCOPE ---
    sec_num = 7 if existing_shots else 6
    content.append(Paragraph(f"{sec_num}. Limitations &amp; Future Scope", h1_style))
    limitations = [
        "<b>Synthetic Training Data:</b> Real institutional records would improve real-world generalization and fairness.",
        "<b>In-Memory Recent History:</b> Recent single predictions clear when the server restarts; SQLite could add persistence.",
        "<b>Single Regression Model:</b> Future versions can compare Ridge, Random Forest, or Gradient Boosting if real datasets show non-linear patterns.",
        "<b>No User Authentication:</b> Role-based login for faculty and students can be added for classroom deployment.",
    ]
    for lim in limitations:
        content.append(Paragraph(lim, bullet_style, bulletText="\u2022"))

    def add_page_number(canvas, doc_obj):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(MUTED)
        canvas.drawCentredString(
            A4[0] / 2.0,
            0.9 * cm,
            f"EduPredict — Student Performance Predictor  |  Page {doc_obj.page}",
        )
        canvas.restoreState()

    doc.build(content, onFirstPage=add_page_number, onLaterPages=add_page_number)
    print(f"Report generated: {OUTPUT_PDF}")
    return OUTPUT_PDF


if __name__ == "__main__":
    build_report()
