# Task 6 (Advanced) — Netflix Content Success Analytics Engine

An end-to-end, leak-free machine learning and automated business intelligence solution analyzing Netflix catalog patterns (`Dataset.csv`, 8,790 titles) to predict content strategic success, benchmark multiple ML architectures, surface executive insights, and power an interactive Streamlit analytics application.

## Task Workflow

1. **Advanced Feature Engineering (`src/data_prep.py`)**: Excludes `show_id` strictly and derives temporal seasonality (`added_year`, `added_month`, cyclical `month_sin`/`month_cos`, `catalog_lag_years`), format & runtime attributes, metadata attribution & title linguistic markers (`has_director`, `genre_count`, `is_multi_genre`, `is_sequel_or_part`), macro regional hubs (`region_hub`), audience maturity scores (`maturity_score`), 12 strategic genre flags, 5-fold `TargetEncoder`, and `TruncatedSVD` TF-IDF semantic embeddings (`genre_clean`, `title_clean`, `director_clean`).
2. **Dual-Track Multi-Model ML Pipeline (`src/engine.py`)**:
   - **Track A — TV Show Multi-Season Renewal (`seasons >= 2`, n=2,664, base rate 32.8%)**: Strictly excludes `duration` to prevent target leakage.
   - **Track B — Frontline Acquisition Strategy (`catalog_lag_years <= 1`, n=8,790, base rate 55.0%)**: Strictly excludes `release_year` and `date_added` derivatives to evaluate pure content DNA.
   - Benchmarks **5 model families** per track (`Soft-Voting Ensemble`, `HistGradientBoosting` tuned via `RandomizedSearchCV`, `Random Forest`, `Extra Trees`, and `Logistic Regression`).
3. **Model Comparison & Calibration (`src/engine.py`)**: Evaluates 80/20 stratified holdout splits and 5-fold Stratified CV across **ROC-AUC**, **PR-AUC**, **F1-Score**, **Accuracy**, **Brier Score**, **Log Loss**, and permutation feature importance.
4. **Automated Business Insights (`src/insights.py`)**: Programmatically mines regional renewal asymmetries, Kids & Youth franchise longevity, TV-first frontline acquisition velocity, focused-genre positioning lift, and metadata attribution gaps into ranked insights and `reports/business_insights.md`.
5. **Visual Reports & Streamlit App (`app.py`)**: Saves 4 publication-grade visual reports (`reports/*.png`), `evaluation_report.json`, and `success_analytics_artifacts.joblib`, paired with an interactive Streamlit dashboard featuring Light/Dark mode toggle, Pitch Success Simulator, Automated Insights cards, Model Calibration explorer, and CSV/JSON/Markdown exports.

## Folder Structure

```text
Task_6_Content_Success_Analytics/
├── .streamlit/
│   └── config.toml                              # Light-mode default theme config
├── artifacts/
│   └── success_analytics_artifacts.joblib       # Trained pipelines & scored catalog
├── reports/
│   ├── evaluation_report.json                   # Holdout/CV metrics, curves & BI data
│   ├── business_insights.md                     # Auto-generated executive briefing
│   ├── model_comparison.png                     # 5-model ROC-AUC/PR-AUC & ROC curves
│   ├── feature_engineering_drivers.png          # Top permutation feature drivers
│   ├── automated_business_insights.png          # 4-panel executive BI visual report
│   └── calibration_and_score_distribution.png   # Calibration reliability & score histogram
├── src/
│   ├── __init__.py
│   ├── data_prep.py                             # Leak-free feature engineering & schemas
│   ├── engine.py                                # 5-model tuning, CV, scoring & visual reports
│   └── insights.py                              # Automated BI insight miner & Markdown export
├── tests/
│   └── test_engine.py                           # Unit tests + Streamlit AppTest suite
├── app.py                                       # Dedicated Streamlit UI (Light/Dark toggle)
├── Dataset.csv
├── run_pipeline.py                              # End-to-end CLI pipeline entrypoint
└── requirements.txt
```

## Quickstart

From the workspace root:

```powershell
# 1. Run end-to-end pipeline (feature engineering, training, tuning, insights, reports)
.venv\Scripts\python.exe Task_6_Content_Success_Analytics\run_pipeline.py

# 2. Run unit & Streamlit UI tests
.venv\Scripts\python.exe -m pytest Task_6_Content_Success_Analytics\tests -v

# 3. Launch the Streamlit web app
.venv\Scripts\streamlit.exe run Task_6_Content_Success_Analytics\app.py
```
