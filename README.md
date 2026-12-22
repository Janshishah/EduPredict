# EduPredict — Student Performance Predictor

EduPredict is a beginner-friendly full-stack AI/ML web application built with **Python, Flask, HTML, CSS, JavaScript, Pandas, and Scikit-learn**. It predicts a student's estimated final marks out of 100, classifies performance into four tiers, and provides simple improvement suggestions.

> **Important Disclosure:** This project uses a **reproducible synthetic training dataset** (`data/student_performance.csv`, `seed=42`) created strictly for academic demonstration. Predicted marks are statistical **estimates**, not guaranteed exam outcomes.

## Features

1. **Interactive Dashboard (`/`)** — Summary statistics, Performance Level distribution chart, Weekly Study Hours vs. Final Marks scatter plot with trend line, Model Feature Influence bar chart, and recent session predictions.
2. **Individual Student Prediction (`/predict`)** — Validated input form for student name, attendance %, weekly study hours, previous marks, assignment marks, midterm marks, class participation (1–10), sleep hours, tutoring support, and internet access.
3. **Detailed Results Page** — Visual circular score gauge, performance level badge, profile summary, and personalized improvement suggestions.
4. **Batch CSV / Excel Upload (`/batch`)** — Upload `.csv` or `.xlsx` files (up to 500 rows / 5 MB), receive clear row-level validation errors on invalid input, preview results with a distribution chart, and download predictions as CSV or Excel.
5. **Sample Template Download (`/download-template`)** — Ready-to-use CSV template matching the exact required schema.
6. **Automatic Training** — If the saved model or dataset is missing, `app.py` automatically runs `train_model.py`.

## Performance Levels

| Predicted Marks | Performance Level |
| :--- | :--- |
| `< 50` | Needs Improvement |
| `50 – 69.99` | Average |
| `70 – 84.99` | Good |
| `>= 85` | Excellent |

## Project Structure

```text
EduPredict/
├── app.py                        # Flask routes, validation, predictions, downloads
├── train_model.py                # Synthetic dataset generator + Scikit-learn trainer
├── generate_report.py            # Generates EduPredict_Project_Report.pdf
├── requirements.txt              # Python dependencies
├── README.md                     # Setup & usage documentation
├── EduPredict_Project_Report.pdf # Student project report PDF
├── data/
│   ├── student_performance.csv   # Reproducible synthetic dataset (800 rows)
│   └── sample_batch_template.csv # Sample batch upload CSV
├── models/
│   ├── student_model.pkl         # Saved Scikit-learn Linear Regression pipeline
│   └── model_metrics.json        # Test R², MAE, RMSE, coefficients, chart data
├── static/
│   ├── css/style.css             # Modern responsive styling
│   └── js/
│       ├── charts.js             # Offline HTML5 Canvas charts
│       └── main.js               # Chart initialization & drag-and-drop upload
├── templates/
│   ├── base.html
│   ├── dashboard.html
│   ├── predict.html
│   ├── results.html
│   ├── batch.html
│   └── error.html
├── screenshots/                  # Captured screenshots of the running app
└── outputs/                      # Generated downloadable batch result files
```

## Machine Learning Approach

- **Algorithm:** Scikit-learn `LinearRegression` inside a `Pipeline`
- **Preprocessing:** `ColumnTransformer` with `StandardScaler` (7 numeric features) and `OneHotEncoder(drop="if_binary")` (2 binary categorical features)
- **Split:** 80% training (640 rows) / 20% testing (160 rows), `random_state=42`
- **Post-processing:** Predictions are clipped to `[0, 100]` and rounded to 2 decimal places
- **Metrics Reported:** R² Score, Mean Absolute Error (MAE), Root Mean Squared Error (RMSE)

Using a single Linear Regression pipeline keeps the project transparent, fast, and easy to explain during a B.Tech viva.

## How to Run Locally

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Generate dataset and train the model (optional — `app.py` also does this automatically if missing):**
   ```bash
   python train_model.py
   ```
3. **Start the Flask server:**
   ```bash
   python app.py
   ```
4. **Open in your browser:**
   ```text
   http://127.0.0.1:5000
   ```
