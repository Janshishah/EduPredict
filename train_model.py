"""
train_model.py
--------------
Generates a reproducible synthetic student performance dataset,
trains a Scikit-learn Linear Regression model inside a Pipeline,
evaluates it on a held-out test set, and saves:
  - data/student_performance.csv
  - data/sample_batch_template.csv
  - models/student_model.pkl
  - models/model_metrics.json

NOTE: This dataset is synthetically generated for educational demonstration.
Predictions produced by this model are estimates, not guaranteed results.
"""

from __future__ import annotations

import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")

DATASET_PATH = os.path.join(DATA_DIR, "student_performance.csv")
SAMPLE_TEMPLATE_PATH = os.path.join(DATA_DIR, "sample_batch_template.csv")
MODEL_PATH = os.path.join(MODELS_DIR, "student_model.pkl")
METRICS_PATH = os.path.join(MODELS_DIR, "model_metrics.json")

NUMERIC_FEATURES = [
    "attendance_pct",
    "study_hours",
    "previous_marks",
    "assignment_marks",
    "midterm_marks",
    "class_participation",
    "sleep_hours",
]
CATEGORICAL_FEATURES = ["tutoring_support", "internet_access"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "final_marks"

FEATURE_LABELS = {
    "attendance_pct": "Attendance (%)",
    "study_hours": "Weekly Study Hours",
    "previous_marks": "Previous Marks",
    "assignment_marks": "Assignment Marks",
    "midterm_marks": "Midterm Marks",
    "class_participation": "Class Participation (1-10)",
    "sleep_hours": "Daily Sleep Hours",
    "tutoring_support": "Tutoring Support",
    "internet_access": "Internet Access",
}


def get_performance_level(marks: float) -> str:
    """Map predicted marks (0-100) into one of four performance levels."""
    if marks >= 85:
        return "Excellent"
    if marks >= 70:
        return "Good"
    if marks >= 50:
        return "Average"
    return "Needs Improvement"


def generate_synthetic_dataset(n_samples: int = 800, seed: int = 42) -> pd.DataFrame:
    """Create a realistic, reproducible synthetic student dataset."""
    rng = np.random.default_rng(seed)

    # Correlated baseline ability so features relate realistically
    base_ability = np.clip(rng.normal(loc=68, scale=15, size=n_samples), 25, 98)

    attendance_pct = np.round(
        np.clip(base_ability * 0.65 + rng.normal(32, 10, n_samples), 35, 100), 1
    )
    study_hours = np.round(
        np.clip(base_ability * 0.22 + rng.normal(0.5, 4.5, n_samples), 1, 35), 1
    )
    previous_marks = np.round(
        np.clip(base_ability + rng.normal(0, 7, n_samples), 20, 100), 1
    )
    assignment_marks = np.round(
        np.clip(base_ability * 0.9 + rng.normal(8, 8, n_samples), 20, 100), 1
    )
    midterm_marks = np.round(
        np.clip(base_ability * 0.95 + rng.normal(2, 8, n_samples), 15, 100), 1
    )
    class_participation = np.clip(
        np.round(base_ability * 0.08 + rng.normal(1.2, 1.5, n_samples)), 1, 10
    ).astype(int)
    sleep_hours = np.round(
        np.clip(rng.normal(7.1, 1.2, n_samples), 3.5, 10.5), 1
    )

    tutoring_prob = np.clip(0.25 + (75 - base_ability) * 0.004, 0.15, 0.55)
    tutoring_support = np.where(rng.random(n_samples) < tutoring_prob, "Yes", "No")

    internet_access = np.where(rng.random(n_samples) < 0.80, "Yes", "No")

    # Weighted linear formula + small Gaussian noise (simulating exam variation)
    tutoring_bonus = np.where(tutoring_support == "Yes", 3.2, 0.0)
    internet_bonus = np.where(internet_access == "Yes", 2.0, 0.0)
    # Mild linear contribution for sleep up to a realistic healthy range
    sleep_effect = np.clip(sleep_hours, 4.0, 8.5) * 0.85

    noise = rng.normal(0, 3.2, n_samples)
    final_marks = (
        0.13 * attendance_pct
        + 0.42 * study_hours
        + 0.24 * previous_marks
        + 0.20 * assignment_marks
        + 0.29 * midterm_marks
        + 0.70 * class_participation
        + sleep_effect
        + tutoring_bonus
        + internet_bonus
        - 16.5
        + noise
    )
    final_marks = np.round(np.clip(final_marks, 0, 100), 2)

    df = pd.DataFrame(
        {
            "student_id": [f"STU{i:04d}" for i in range(1, n_samples + 1)],
            "attendance_pct": attendance_pct,
            "study_hours": study_hours,
            "previous_marks": previous_marks,
            "assignment_marks": assignment_marks,
            "midterm_marks": midterm_marks,
            "class_participation": class_participation,
            "sleep_hours": sleep_hours,
            "tutoring_support": tutoring_support,
            "internet_access": internet_access,
            "final_marks": final_marks,
        }
    )
    df["performance_level"] = df["final_marks"].apply(get_performance_level)
    return df


def save_sample_template() -> None:
    """Save a small sample CSV template for batch predictions."""
    sample_rows = [
        {
            "student_name": "Aarav Sharma",
            "attendance_pct": 92,
            "study_hours": 18,
            "previous_marks": 84,
            "assignment_marks": 88,
            "midterm_marks": 86,
            "class_participation": 8,
            "sleep_hours": 7.5,
            "tutoring_support": "No",
            "internet_access": "Yes",
        },
        {
            "student_name": "Priya Patel",
            "attendance_pct": 78,
            "study_hours": 12,
            "previous_marks": 69,
            "assignment_marks": 74,
            "midterm_marks": 68,
            "class_participation": 6,
            "sleep_hours": 7.0,
            "tutoring_support": "Yes",
            "internet_access": "Yes",
        },
        {
            "student_name": "Rohan Verma",
            "attendance_pct": 58,
            "study_hours": 5,
            "previous_marks": 46,
            "assignment_marks": 52,
            "midterm_marks": 44,
            "class_participation": 4,
            "sleep_hours": 5.5,
            "tutoring_support": "No",
            "internet_access": "No",
        },
        {
            "student_name": "Ananya Nair",
            "attendance_pct": 96,
            "study_hours": 22,
            "previous_marks": 91,
            "assignment_marks": 94,
            "midterm_marks": 90,
            "class_participation": 9,
            "sleep_hours": 8.0,
            "tutoring_support": "Yes",
            "internet_access": "Yes",
        },
        {
            "student_name": "Kabir Mehta",
            "attendance_pct": 81,
            "study_hours": 10,
            "previous_marks": 62,
            "assignment_marks": 65,
            "midterm_marks": 60,
            "class_participation": 5,
            "sleep_hours": 6.5,
            "tutoring_support": "No",
            "internet_access": "Yes",
        },
    ]
    pd.DataFrame(sample_rows).to_csv(SAMPLE_TEMPLATE_PATH, index=False)


def build_and_train() -> dict:
    """Generate dataset, train LinearRegression pipeline, evaluate, and persist."""
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    df = generate_synthetic_dataset(n_samples=800, seed=42)
    df.to_csv(DATASET_PATH, index=False)
    save_sample_template()

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(drop="if_binary", handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )

    pipeline.fit(X_train, y_train)
    y_pred = np.clip(pipeline.predict(X_test), 0, 100)

    r2 = float(r2_score(y_test, y_pred))
    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))

    # Extract standardized coefficients for easy explanation on the dashboard
    reg = pipeline.named_steps["regressor"]
    pre = pipeline.named_steps["preprocessor"]
    encoded_cat_names = list(
        pre.named_transformers_["cat"].get_feature_names_out(CATEGORICAL_FEATURES)
    )
    all_names = NUMERIC_FEATURES + encoded_cat_names
    coefficients = []
    for name, coef in zip(all_names, reg.coef_):
        clean_key = name.replace("_Yes", "")
        coefficients.append(
            {
                "feature": clean_key,
                "label": FEATURE_LABELS.get(clean_key, name),
                "coefficient": round(float(coef), 3),
                "abs_impact": round(abs(float(coef)), 3),
            }
        )
    coefficients.sort(key=lambda item: item["abs_impact"], reverse=True)

    # Performance level distribution from the training dataset
    level_order = ["Needs Improvement", "Average", "Good", "Excellent"]
    level_counts = df["performance_level"].value_counts().to_dict()
    distribution = {level: int(level_counts.get(level, 0)) for level in level_order}

    # Scatter plot sample (140 points keeps the dashboard clean & fast)
    scatter_df = df.sample(n=140, random_state=42)
    study_scatter = [
        {
            "study_hours": float(r["study_hours"]),
            "attendance_pct": float(r["attendance_pct"]),
            "final_marks": float(r["final_marks"]),
            "level": str(r["performance_level"]),
        }
        for _, r in scatter_df.iterrows()
    ]

    metrics = {
        "model_name": "Linear Regression (Scikit-learn Pipeline)",
        "dataset_type": "Synthetic (reproducible, seed=42)",
        "total_samples": int(len(df)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "r2_score": round(r2, 4),
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "avg_marks": round(float(df["final_marks"].mean()), 2),
        "avg_attendance": round(float(df["attendance_pct"].mean()), 1),
        "avg_study_hours": round(float(df["study_hours"].mean()), 1),
        "median_marks": round(float(df["final_marks"].median()), 2),
        "min_marks": round(float(df["final_marks"].min()), 2),
        "max_marks": round(float(df["final_marks"].max()), 2),
        "level_distribution": distribution,
        "feature_impacts": coefficients,
        "scatter_sample": study_scatter,
        "intercept": round(float(reg.intercept_), 3),
    }

    joblib.dump(pipeline, MODEL_PATH)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("Training complete!")
    print(f"Dataset saved : {DATASET_PATH} ({len(df)} rows)")
    print(f"Sample CSV    : {SAMPLE_TEMPLATE_PATH}")
    print(f"Model saved   : {MODEL_PATH}")
    print(f"Metrics saved : {METRICS_PATH}")
    print(f"Test R² Score : {r2:.4f}")
    print(f"Test MAE      : {mae:.2f} marks")
    print(f"Test RMSE     : {rmse:.2f} marks")
    print(f"Distribution  : {distribution}")
    return metrics


if __name__ == "__main__":
    build_and_train()
