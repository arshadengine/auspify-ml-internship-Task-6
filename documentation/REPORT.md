# Project Documentation Report: Netflix Content Success Analytics Engine

**Repository:** [https://github.com/arshadengine/auspify-ml-internship-Task-6.git](https://github.com/arshadengine/auspify-ml-internship-Task-6.git)  
**Author:** Arshad Shaikh (`arshadengine`)  
**Internship Program:** Auspify Technologies — Machine Learning Task 6 (Advanced)  

---

## 1. Executive Summary
This project delivers an end-to-end, leak-free **Netflix Content Success Analytics Engine** built on `Dataset.csv` (`8,790` titles: `6,126` Movies and `2,664` TV Shows). It combines **advanced feature engineering** (`55` engineered columns including temporal harmonics, domain taxonomy, metadata attribution, linguistic markers, 5-fold `TargetEncoder`, and `TruncatedSVD` TF-IDF semantic embeddings), **dual-track multi-model ML benchmarking** across `5` model families (`Soft-Voting Ensemble`, `HistGradientBoosting` tuned via `RandomizedSearchCV`, `Random Forest`, `Extra Trees`, and `Logistic Regression`), **probability calibration diagnostics**, **automated business intelligence mining**, **4 publication-grade visual reports**, and a responsive **Streamlit** web application with **Light Mode** and **Dark Mode**.

- **Track A — TV Show Multi-Season Renewal (`seasons >= 2`, n = 2,664, 32.8% positive):** Winning model **`Random Forest`** achieves **ROC-AUC `0.7527`**, **PR-AUC `0.5750`**, **F1 `0.5707`**, **Brier `0.1832`**. **`Soft-Voting Ensemble`** achieves the strongest cross-validation score (**CV ROC-AUC `0.7693`**, **PR-AUC `0.5893`**).
- **Track B — Frontline Acquisition Strategy (`catalog_lag_years <= 1`, n = 8,790, 55.0% positive):** Winning model **`HistGradientBoosting`** achieves **ROC-AUC `0.7792`**, **PR-AUC `0.8039`**, **F1 `0.7642`**, **Brier `0.1905`**. **`Soft-Voting Ensemble`** achieves the strongest cross-validation score (**CV ROC-AUC `0.7841`**, **Brier `0.1894`**).

---

## 2. Dataset Overview & Advanced Feature Engineering (`src/data_prep.py`)
The dataset spans `8,790` Netflix catalog titles (`2008-01-01` to `2021-09-25` date added, `1925–2021` release years) across `42` unique genres and `85` primary production countries (excluding `Not Given`). Identifier column `show_id` is strictly excluded from all models.

| Predictive Track | Target Definition | Samples | Positive Rate | Raw Inputs | Strictly Excluded (Leakage Guard) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Track A: TV Show Multi-Season Renewal** | `duration_seasons >= 2` | 2,664 | 32.77% | 43 | `show_id`, `duration`, `duration_minutes`, `duration_seasons`, `is_multi_season`, `is_movie`, `type` |
| **Track B: Frontline Acquisition Strategy** | `catalog_lag_years <= 1` | 8,790 | 55.03% | 37 | `show_id`, `date_added`, `release_year`, `added_year`, `added_month`, `added_quarter`, `is_q4_release`, `is_summer_peak`, `month_sin`, `month_cos`, `catalog_lag_years`, `log_catalog_lag`, `is_frontline_fresh` |

**Engineered Feature Groups:**
- **Temporal & Cyclical Seasonality:** `added_year`, `added_month`, `added_quarter`, `is_q4_release`, `is_summer_peak`, `month_sin`, `month_cos`, `catalog_lag_years`, `log_catalog_lag`.
- **Structural & Metadata Attribution:** `is_movie`, `duration_minutes`, `duration_seasons`, `has_director`, `has_country`, `director_count`, `country_count`, `genre_count`, `is_multi_genre`.
- **Title Linguistic & Franchise Signals:** `title_char_len`, `title_word_count`, `has_subtitle_colon`, `has_title_number`, `is_sequel_or_part`, `is_non_ascii_title`.
- **Domain Taxonomy & Genre Indicators:** `region_hub`, `maturity_tier`, `maturity_score` (`1–4`), and `12` binary strategic genre flags (`international`, `drama`, `comedy`, `documentary`, `kids_family`, `crime_thriller`, `action`, `scifi_fantasy`, `anime`, `reality`, `romantic`, `independent`).
- **Semantic Embeddings & Encoding:** 5-fold stratified `TargetEncoder` + `OneHotEncoder(min_frequency=12)` + `TfidfVectorizer` & `TruncatedSVD` on `genre_clean` (12D), `title_clean` (10D), and `director_clean` (6D).

---

## 3. Multi-Model Benchmark & Hyperparameter Tuning (`src/engine.py`)

### Track A — TV Show Multi-Season Renewal (`n_train = 2,131`, `n_test = 533`)
*`HistGradientBoosting` tuned via 3-fold `RandomizedSearchCV` (`n_iter=8`, best CV ROC-AUC `0.7601`): `max_iter=120, max_depth=4, learning_rate=0.03, min_samples_leaf=15, l2_regularization=0.5`.*

| Model | ROC-AUC | PR-AUC | F1 | Accuracy | Precision | Recall | Brier | Threshold | CV ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** *(Best Holdout)* | **0.7527** | 0.5750 | 0.5707 | 0.7036 | 0.5440 | 0.6000 | 0.1832 | 0.41 | 0.7603 ± 0.0138 |
| **Soft-Voting Ensemble** | 0.7518 | **0.5893** | 0.5827 | 0.7017 | 0.5388 | 0.6343 | **0.1828** | 0.39 | **0.7693 ± 0.0127** |
| **HistGradientBoosting** | 0.7459 | 0.5715 | 0.5770 | 0.6754 | 0.5043 | 0.6743 | 0.1851 | 0.36 | 0.7584 ± 0.0161 |
| **Extra Trees** | 0.7441 | 0.5682 | 0.5738 | **0.7073** | **0.5497** | 0.6000 | 0.1859 | 0.42 | 0.7646 ± 0.0169 |
| **Logistic Regression** | 0.7295 | 0.5723 | **0.5831** | 0.6567 | 0.4848 | **0.7314** | 0.1906 | 0.29 | 0.7640 ± 0.0134 |

**Top Permutation Drivers:** Genre Semantic Profile (`+0.0552`), Macro Regional Hub (`+0.0235`), Primary Production Country (`+0.0124`), Title Semantic Profile (`+0.0113`), Audience Rating (`+0.0085`).

### Track B — Frontline Acquisition Strategy (`n_train = 7,032`, `n_test = 1,758`)
*`HistGradientBoosting` tuned via 3-fold `RandomizedSearchCV` (`n_iter=8`, best CV ROC-AUC `0.7719`): `max_iter=240, max_depth=6, learning_rate=0.03, min_samples_leaf=15, l2_regularization=0.5`.*

| Model | ROC-AUC | PR-AUC | F1 | Accuracy | Precision | Recall | Brier | Threshold | CV ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HistGradientBoosting** *(Best Holdout)* | **0.7792** | **0.8039** | 0.7642 | 0.7110 | 0.6933 | 0.8511 | 0.1905 | 0.44 | 0.7781 ± 0.0113 |
| **Soft-Voting Ensemble** | 0.7791 | 0.8000 | **0.7684** | 0.7150 | 0.6948 | 0.8594 | **0.1894** | 0.43 | **0.7841 ± 0.0107** |
| **Extra Trees** | 0.7753 | 0.7975 | 0.7470 | 0.7122 | **0.7231** | 0.7725 | 0.1913 | 0.53 | 0.7817 ± 0.0088 |
| **Random Forest** | 0.7750 | 0.7936 | 0.7620 | **0.7190** | 0.7133 | 0.8180 | 0.1911 | 0.49 | 0.7836 ± 0.0109 |
| **Logistic Regression** | 0.7554 | 0.7746 | 0.7578 | 0.6934 | 0.6701 | **0.8718** | 0.1978 | 0.37 | 0.7616 ± 0.0072 |

**Top Permutation Drivers:** Audience Rating (`+0.1508`), Primary Production Country (`+0.0631`), Genre Semantic Profile (`+0.0448`), Movie Runtime (`+0.0089`), Title Semantic Profile (`+0.0068`).

---

## 4. Automated Business Insights (`src/insights.py`)
Seven programmatically generated insights are exported to [reports/business_insights.md](../reports/business_insights.md):

1. **[High Impact | +54.4 pp spread]** **Canada** TV series renew at `66.7%` (n=84) vs **`12.3%`** for **India** (n=81) — structure multi-year franchise budgets for North American/UK serials and limited-series ROI for East/South Asian slates.
2. **[High Impact | AUC 0.753 / 0.779]** Leak-free ML models outperform base rates across both tracks (Track A PR-AUC `0.575` vs `0.328` base rate; Track B PR-AUC `0.804` vs `0.550` base rate).
3. **[Strategic Opportunity | +17.9 pp TV lead]** TV Shows lead frontline acquisition at **`67.5%`** vs **`49.6%`** for Movies, expanding TV share of additions from `31.7%` (2015) to `33.7%` (2021).
4. **[High Impact | 48.1% Kids renewal]** Kids TV programming (`TV-Y`, `TV-Y7`, `TV-G`, n=464) achieves **`48.1%`** multi-season renewal (**`1.79x`** Teens TV at `26.8%`).
5. **[Strategic Opportunity | +7.6 pp renewal lift]** Focused single-genre titles (`2,012` entries) achieve **`38.8%`** TV renewal and **`62.0%`** frontline freshness vs multi-genre crossovers (`31.2%` / `53.0%`).
6. **[Strategic Opportunity | 50.7% renewal rate]** `Kids' TV` (`448` series) outperforms the `32.8%` TV catalog average by **`+17.9 pp`** with `60.7%` frontline freshness.
7. **[Operational Risk | 90.7% TV missing director]** `2,415` of `2,664` TV series lack director credits (vs `2.8%` of Movies), highlighting a metadata onboarding opportunity for showrunner attribution.

---

## 5. Interactive Web Application & Automated Tests
- **Streamlit Web App (`app.py`):** Matches the Light/Dark theme toggle, Netflix `#E50914` hero banner, KPI pills, and sidebar controls of Tasks 1–5 across four interactive tabs: **Pitch Success Simulator & Catalog**, **Automated Business Insights**, **Model Comparison & Calibration**, and **Feature Engineering & Drivers**.
- **Automated Tests (`tests/test_engine.py`):** `3 passed` covering leak-free feature engineering & `show_id` exclusion, end-to-end pipeline training/tuning/persistence/insight validation (no `NaN`s), pitch scoring, and headless Streamlit `AppTest` UI interaction.
- **Live Server Check:** Verified via Streamlit's headless Agent API (`/_stcore/agent/interact`) with `0` exceptions and `0` console warnings.

---

## 6. Submission Artifacts
- **Source Code:** [src/data_prep.py](../src/data_prep.py), [src/engine.py](../src/engine.py), [src/insights.py](../src/insights.py), [app.py](../app.py), [run_pipeline.py](../run_pipeline.py)
- **Unit & UI Tests:** [tests/test_engine.py](../tests/test_engine.py)
- **Evaluation & BI Reports:** [reports/evaluation_report.json](../reports/evaluation_report.json), [reports/business_insights.md](../reports/business_insights.md)
- **Visual Reports:** [reports/model_comparison.png](../reports/model_comparison.png), [reports/feature_engineering_drivers.png](../reports/feature_engineering_drivers.png), [reports/automated_business_insights.png](../reports/automated_business_insights.png), [reports/calibration_and_score_distribution.png](../reports/calibration_and_score_distribution.png)
- **Documentation PDF:** [Task_6_Documentation_Report.pdf](Task_6_Documentation_Report.pdf)
