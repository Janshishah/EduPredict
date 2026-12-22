"""
app.py
------
EduPredict — Student Performance Predictor
A beginner-friendly Flask web application powered by a Scikit-learn
Linear Regression pipeline trained on a reproducible synthetic dataset.

Run locally with:
    python app.py

Then open:
    http://127.0.0.1:5000
"""

from __future__ import annotations

import json
import os
import re
import uuid
from datetime import datetime
from typing import Any

import joblib
import numpy as np
import pandas as pd
from flask import (
    Flask,
    abort,
    flash,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)

from train_model import (
    BASE_DIR,
    FEATURE_COLUMNS,
    METRICS_PATH,
    MODEL_PATH,
    SAMPLE_TEMPLATE_PATH,
    build_and_train,
    get_performance_level,
)

OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUTS_DIR, exist_ok=True)

ALLOWED_EXTENSIONS = {".csv", ".xlsx"}
MAX_CONTENT_LENGTH = 5 * 1024 * 1024  # 5 MB upload limit
BATCH_REQUIRED_COLUMNS = ["student_name"] + FEATURE_COLUMNS

LEVEL_ORDER = ["Needs Improvement", "Average", "Good", "Excellent"]
LEVEL_BADGES = {
    "Excellent": "badge-excellent",
    "Good": "badge-good",
    "Average": "badge-average",
    "Needs Improvement": "badge-needs",
}

NUMERIC_RULES = {
    "attendance_pct": ("Attendance Percentage", 0.0, 100.0),
    "study_hours": ("Weekly Study Hours", 0.0, 60.0),
    "previous_marks": ("Previous Marks", 0.0, 100.0),
    "assignment_marks": ("Assignment Marks", 0.0, 100.0),
    "midterm_marks": ("Midterm Marks", 0.0, 100.0),
    "class_participation": ("Class Participation", 1.0, 10.0),
    "sleep_hours": ("Daily Sleep Hours", 3.0, 12.0),
}

YES_VALUES = {"yes", "y", "true", "1"}
NO_VALUES = {"no", "n", "false", "0"}

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get(
    "EDUPREDICT_SECRET_KEY", "edupredict-dev-secret-key"
)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

# In-memory store for recent predictions during this server run
RECENT_PREDICTIONS: list[dict[str, Any]] = []
MAX_RECENT = 8
UUID_HEX_PATTERN = re.compile(r"^[a-f0-9]{12}$")


def ensure_model_artifacts() -> tuple[Any, dict[str, Any]]:
    """Load the trained model and metrics JSON; train automatically if missing."""
    if (
        not os.path.exists(MODEL_PATH)
        or not os.path.exists(METRICS_PATH)
        or not os.path.exists(SAMPLE_TEMPLATE_PATH)
    ):
        build_and_train()
    model = joblib.load(MODEL_PATH)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return model, metrics


MODEL, MODEL_METRICS = ensure_model_artifacts()


def normalize_yes_no(value: Any) -> str | None:
    """Convert common Yes/No representations into 'Yes' or 'No'."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip().lower()
    if text in YES_VALUES:
        return "Yes"
    if text in NO_VALUES:
        return "No"
    return None


def validate_student_record(
    raw: dict[str, Any], row_prefix: str = ""
) -> tuple[dict[str, Any] | None, list[str]]:
    """Validate one student record and return (cleaned_dict, list_of_errors)."""
    errors: list[str] = []
    prefix = f"{row_prefix}: " if row_prefix else ""

    name_raw = raw.get("student_name")
    if name_raw is None or (isinstance(name_raw, float) and np.isnan(name_raw)):
        student_name = ""
    else:
        student_name = str(name_raw).strip()

    if not student_name:
        errors.append(f"{prefix}Student name is required.")
    elif len(student_name) > 100:
        errors.append(f"{prefix}Student name must be 100 characters or fewer.")

    cleaned: dict[str, Any] = {"student_name": student_name}

    for field, (label, min_val, max_val) in NUMERIC_RULES.items():
        val = raw.get(field)
        if val is None or (isinstance(val, float) and np.isnan(val)) or str(val).strip() == "":
            errors.append(f"{prefix}{label} is required.")
            continue
        try:
            num = float(str(val).strip())
        except ValueError:
            errors.append(f"{prefix}{label} must be a valid number (got '{val}').")
            continue
        if not np.isfinite(num):
            errors.append(f"{prefix}{label} must be a finite number.")
            continue
        if num < min_val or num > max_val:
            errors.append(
                f"{prefix}{label} must be between {min_val:g} and {max_val:g} (got {num:g})."
            )
            continue
        cleaned[field] = round(num, 2)

    for field, label in [
        ("tutoring_support", "Tutoring Support"),
        ("internet_access", "Internet Access"),
    ]:
        normalized = normalize_yes_no(raw.get(field))
        if normalized is None:
            errors.append(
                f"{prefix}{label} must be Yes or No (got '{raw.get(field)}')."
            )
        else:
            cleaned[field] = normalized

    if errors:
        return None, errors
    return cleaned, []


def predict_single(record: dict[str, Any]) -> tuple[float, str]:
    """Run the trained pipeline on a single validated student record."""
    df_row = pd.DataFrame([{col: record[col] for col in FEATURE_COLUMNS}])
    raw_pred = float(MODEL.predict(df_row)[0])
    marks = round(float(np.clip(raw_pred, 0.0, 100.0)), 2)
    level = get_performance_level(marks)
    return marks, level


def generate_suggestions(
    record: dict[str, Any], predicted_marks: float, level: str
) -> list[dict[str, str]]:
    """Return simple, actionable improvement suggestions based on inputs."""
    tips: list[dict[str, str]] = []

    if record["attendance_pct"] < 75:
        tips.append(
            {
                "priority": "High",
                "area": "Attendance",
                "text": (
                    f"Attendance is {record['attendance_pct']:g}%. Aim for at least 85% "
                    "to avoid missing key lectures and classroom discussions."
                ),
            }
        )
    elif record["attendance_pct"] < 85:
        tips.append(
            {
                "priority": "Medium",
                "area": "Attendance",
                "text": (
                    "Consistent attendance above 85% helps strengthen concept clarity "
                    "and internal evaluation scores."
                ),
            }
        )

    if record["study_hours"] < 10:
        tips.append(
            {
                "priority": "High",
                "area": "Study Schedule",
                "text": (
                    f"Weekly study time is {record['study_hours']:g} hrs. Build a fixed "
                    "timetable to reach 12-16 focused hours per week."
                ),
            }
        )
    elif record["study_hours"] < 15:
        tips.append(
            {
                "priority": "Medium",
                "area": "Study Schedule",
                "text": (
                    "Adding 3-4 extra hours of active revision and practice problems "
                    "each week can noticeably boost final marks."
                ),
            }
        )

    if record["midterm_marks"] < 65 or record["previous_marks"] < 65:
        tips.append(
            {
                "priority": "High",
                "area": "Exam Preparation",
                "text": (
                    "Review weak chapters from previous and midterm exams. Solve past "
                    "question papers under timed conditions."
                ),
            }
        )

    if record["assignment_marks"] < 75:
        tips.append(
            {
                "priority": "Medium",
                "area": "Assignments",
                "text": (
                    "Submit assignments on time and clarify doubts before deadlines—strong "
                    "internal work builds momentum for finals."
                ),
            }
        )

    if record["class_participation"] < 5:
        tips.append(
            {
                "priority": "Medium",
                "area": "Participation",
                "text": (
                    "Participate more in class discussions, ask at least one question "
                    "per lecture, and take structured notes."
                ),
            }
        )

    if record["sleep_hours"] < 6.5:
        tips.append(
            {
                "priority": "High",
                "area": "Rest & Focus",
                "text": (
                    f"Daily sleep is {record['sleep_hours']:g} hrs. Aim for 7-8 hours "
                    "of sleep to improve memory retention and exam concentration."
                ),
            }
        )
    elif record["sleep_hours"] > 9.5:
        tips.append(
            {
                "priority": "Low",
                "area": "Routine Balance",
                "text": (
                    "Maintaining a balanced 7-8.5 hour sleep routine leaves more "
                    "daytime energy for productive study."
                ),
            }
        )

    if record["tutoring_support"] == "No" and predicted_marks < 75:
        tips.append(
            {
                "priority": "Medium",
                "area": "Guidance & Tutoring",
                "text": (
                    "Consider peer study groups, faculty office hours, or extra tutoring "
                    "for difficult subjects."
                ),
            }
        )

    if record["internet_access"] == "No":
        tips.append(
            {
                "priority": "Low",
                "area": "Learning Resources",
                "text": (
                    "Use college library computers or downloaded study notes to access "
                    "additional practice sets and recorded lectures."
                ),
            }
        )

    if not tips:
        if level == "Excellent":
            tips.append(
                {
                    "priority": "Good",
                    "area": "Keep It Up",
                    "text": (
                        "Strong academic habits across the board! Continue consistent "
                        "revision, mock tests, and balanced rest to maintain top results."
                    ),
                }
            )
        else:
            tips.append(
                {
                    "priority": "Good",
                    "area": "Steady Progress",
                    "text": (
                        "Your study indicators look balanced. Focus on targeted practice "
                        "for high-weightage exam topics to reach the next performance level."
                    ),
                }
            )

    return tips


def add_recent_prediction(
    name: str, marks: float, level: str, attendance: float, study_hours: float
) -> None:
    """Keep a small in-memory history of recent individual predictions."""
    RECENT_PREDICTIONS.insert(
        0,
        {
            "student_name": name,
            "predicted_marks": marks,
            "performance_level": level,
            "badge_class": LEVEL_BADGES[level],
            "attendance_pct": attendance,
            "study_hours": study_hours,
            "timestamp": datetime.now().strftime("%H:%M:%S"),
        },
    )
    del RECENT_PREDICTIONS[MAX_RECENT:]


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Trim whitespace and normalize column headers to lowercase snake_case."""
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    return df


@app.context_processor
def inject_globals() -> dict[str, Any]:
    return {
        "level_badges": LEVEL_BADGES,
        "app_year": datetime.now().year,
    }


@app.route("/")
def dashboard():
    dist = MODEL_METRICS["level_distribution"]
    total = max(MODEL_METRICS["total_samples"], 1)
    good_or_excellent = dist.get("Good", 0) + dist.get("Excellent", 0)
    high_performers_pct = round(good_or_excellent / total * 100, 1)

    return render_template(
        "dashboard.html",
        metrics=MODEL_METRICS,
        high_performers_pct=high_performers_pct,
        recent_predictions=RECENT_PREDICTIONS,
        chart_data_json=json.dumps(
            {
                "distribution": dist,
                "feature_impacts": MODEL_METRICS["feature_impacts"],
                "scatter_sample": MODEL_METRICS["scatter_sample"],
            }
        ),
    )


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return render_template("predict.html", form_data={}, errors=[])

    raw_form = {
        "student_name": request.form.get("student_name", ""),
        "attendance_pct": request.form.get("attendance_pct", ""),
        "study_hours": request.form.get("study_hours", ""),
        "previous_marks": request.form.get("previous_marks", ""),
        "assignment_marks": request.form.get("assignment_marks", ""),
        "midterm_marks": request.form.get("midterm_marks", ""),
        "class_participation": request.form.get("class_participation", ""),
        "sleep_hours": request.form.get("sleep_hours", ""),
        "tutoring_support": request.form.get("tutoring_support", ""),
        "internet_access": request.form.get("internet_access", ""),
    }

    cleaned, errors = validate_student_record(raw_form)
    if errors or cleaned is None:
        return (
            render_template("predict.html", form_data=raw_form, errors=errors),
            400,
        )

    marks, level = predict_single(cleaned)
    suggestions = generate_suggestions(cleaned, marks, level)
    add_recent_prediction(
        cleaned["student_name"],
        marks,
        level,
        cleaned["attendance_pct"],
        cleaned["study_hours"],
    )

    return render_template(
        "results.html",
        student=cleaned,
        predicted_marks=marks,
        performance_level=level,
        badge_class=LEVEL_BADGES[level],
        suggestions=suggestions,
        r2_score=MODEL_METRICS["r2_score"],
        mae=MODEL_METRICS["mae"],
    )


@app.route("/batch", methods=["GET", "POST"])
def batch():
    if request.method == "GET":
        return render_template(
            "batch.html",
            errors=[],
            results=None,
            summary=None,
            result_id=None,
            batch_chart_json="{}",
        )

    uploaded_file = request.files.get("file")
    if not uploaded_file or uploaded_file.filename == "":
        return (
            render_template(
                "batch.html",
                errors=["Please select a CSV (.csv) or Excel (.xlsx) file to upload."],
                results=None,
                summary=None,
                result_id=None,
                batch_chart_json="{}",
            ),
            400,
        )

    filename = uploaded_file.filename or ""
    ext = os.path.splitext(filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        return (
            render_template(
                "batch.html",
                errors=[
                    f"Unsupported file type '{ext or 'unknown'}'. "
                    "Please upload a .csv or .xlsx file."
                ],
                results=None,
                summary=None,
                result_id=None,
                batch_chart_json="{}",
            ),
            400,
        )

    try:
        if ext == ".csv":
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file, engine="openpyxl")
    except Exception as exc:
        return (
            render_template(
                "batch.html",
                errors=[
                    f"Could not read the uploaded file. Please ensure it is a valid {ext} file. "
                    f"Details: {exc}"
                ],
                results=None,
                summary=None,
                result_id=None,
                batch_chart_json="{}",
            ),
            400,
        )

    if df.empty:
        return (
            render_template(
                "batch.html",
                errors=["The uploaded file contains no student rows."],
                results=None,
                summary=None,
                result_id=None,
                batch_chart_json="{}",
            ),
            400,
        )

    if len(df) > 500:
        return (
            render_template(
                "batch.html",
                errors=[
                    f"File has {len(df)} rows. Please upload at most 500 rows at a time."
                ],
                results=None,
                summary=None,
                result_id=None,
                batch_chart_json="{}",
            ),
            400,
        )

    df = clean_columns(df)
    missing_cols = [c for c in BATCH_REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        return (
            render_template(
                "batch.html",
                errors=[
                    "Missing required column(s): " + ", ".join(missing_cols) + ".",
                    "Download the sample CSV template to check the exact column names.",
                ],
                results=None,
                summary=None,
                result_id=None,
                batch_chart_json="{}",
            ),
            400,
        )

    cleaned_rows: list[dict[str, Any]] = []
    validation_errors: list[str] = []

    for idx, row in df.iterrows():
        excel_row_num = int(idx) + 2  # +2 accounts for header row + 0-indexing
        cleaned, row_errors = validate_student_record(
            row.to_dict(), row_prefix=f"Row {excel_row_num}"
        )
        if row_errors:
            validation_errors.extend(row_errors)
        elif cleaned is not None:
            cleaned_rows.append(cleaned)

    if validation_errors:
        display_errors = validation_errors[:20]
        if len(validation_errors) > 20:
            display_errors.append(
                f"...and {len(validation_errors) - 20} more validation error(s). "
                "Please fix the file and re-upload."
            )
        return (
            render_template(
                "batch.html",
                errors=display_errors,
                results=None,
                summary=None,
                result_id=None,
                batch_chart_json="{}",
            ),
            400,
        )

    # Batch predict with the trained pipeline
    features_df = pd.DataFrame(
        [{col: r[col] for col in FEATURE_COLUMNS} for r in cleaned_rows]
    )
    preds = np.round(np.clip(MODEL.predict(features_df), 0.0, 100.0), 2)

    results_records: list[dict[str, Any]] = []
    for rec, pred_val in zip(cleaned_rows, preds):
        marks = float(pred_val)
        level = get_performance_level(marks)
        suggestion_text = generate_suggestions(rec, marks, level)[0]["text"]
        out_row = {
            **rec,
            "predicted_marks": marks,
            "performance_level": level,
            "top_suggestion": suggestion_text,
        }
        results_records.append(out_row)

    results_df = pd.DataFrame(results_records)
    result_id = uuid.uuid4().hex[:12]
    csv_path = os.path.join(OUTPUTS_DIR, f"batch_{result_id}.csv")
    xlsx_path = os.path.join(OUTPUTS_DIR, f"batch_{result_id}.xlsx")
    results_df.to_csv(csv_path, index=False)
    results_df.to_excel(xlsx_path, index=False, engine="openpyxl")

    level_counts = {lvl: 0 for lvl in LEVEL_ORDER}
    for row in results_records:
        level_counts[row["performance_level"]] += 1

    summary = {
        "total_students": len(results_records),
        "avg_predicted": round(float(results_df["predicted_marks"].mean()), 2),
        "highest_predicted": round(float(results_df["predicted_marks"].max()), 2),
        "lowest_predicted": round(float(results_df["predicted_marks"].min()), 2),
        "level_counts": level_counts,
        "source_filename": filename,
    }

    return render_template(
        "batch.html",
        errors=[],
        results=results_records,
        summary=summary,
        result_id=result_id,
        batch_chart_json=json.dumps({"distribution": level_counts}),
    )


@app.route("/download-template")
def download_template():
    if not os.path.exists(SAMPLE_TEMPLATE_PATH):
        build_and_train()
    return send_file(
        SAMPLE_TEMPLATE_PATH,
        as_attachment=True,
        download_name="edupredict_sample_template.csv",
        mimetype="text/csv",
    )


@app.route("/download-results/<result_id>/<fmt>")
def download_results(result_id: str, fmt: str):
    if not UUID_HEX_PATTERN.match(result_id) or fmt not in {"csv", "xlsx"}:
        abort(404)
    file_path = os.path.join(OUTPUTS_DIR, f"batch_{result_id}.{fmt}")
    if not os.path.exists(file_path):
        abort(404)
    mimetype = (
        "text/csv"
        if fmt == "csv"
        else "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
    return send_file(
        file_path,
        as_attachment=True,
        download_name=f"edupredict_batch_results.{fmt}",
        mimetype=mimetype,
    )


@app.route("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": MODEL is not None,
        "total_training_samples": MODEL_METRICS["total_samples"],
        "r2_score": MODEL_METRICS["r2_score"],
    }


@app.errorhandler(404)
def handle_404(_error):
    return (
        render_template(
            "error.html",
            code=404,
            title="Page Not Found",
            message="The page you requested does not exist. Use the navigation menu to return to the dashboard.",
        ),
        404,
    )


@app.errorhandler(413)
def handle_413(_error):
    return (
        render_template(
            "batch.html",
            errors=["Uploaded file is too large. Maximum allowed file size is 5 MB."],
            results=None,
            summary=None,
            result_id=None,
            batch_chart_json="{}",
        ),
        413,
    )


@app.errorhandler(500)
def handle_500(_error):
    return (
        render_template(
            "error.html",
            code=500,
            title="Something Went Wrong",
            message="An unexpected error occurred while processing your request. Please try again.",
        ),
        500,
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
