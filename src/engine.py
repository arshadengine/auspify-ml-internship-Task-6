"""End-to-end ML training, tuning, comparison, scoring, and visual reporting for Task 6."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data_prep import (
    FEATURE_DISPLAY_NAMES,
    TASK_DIR,
    TRACK_FRONTLINE,
    TRACK_RENEWAL,
    TRACKS,
    TrackFeatureSpec,
    build_single_record_frame,
    engineer_advanced_features,
    get_track_spec,
    load_raw_dataset,
    prepare_track_dataset,
)
from src.insights import generate_automated_insights, render_insights_markdown

ARTIFACTS_DIR = TASK_DIR / "artifacts"
REPORTS_DIR = TASK_DIR / "reports"
ARTIFACT_FILENAME = "success_analytics_artifacts.joblib"
REPORT_FILENAME = "evaluation_report.json"
INSIGHTS_MD_FILENAME = "business_insights.md"

MODEL_COLORS: dict[str, str] = {
    "Soft-Voting Ensemble": "#E50914",
    "HistGradientBoosting": "#2563EB",
    "Random Forest": "#10B981",
    "Extra Trees": "#F59E0B",
    "Logistic Regression": "#8B5CF6",
}

TRACK_COLORS: dict[str, str] = {
    TRACK_RENEWAL: "#E50914",
    TRACK_FRONTLINE: "#2563EB",
}


def build_track_preprocessor(
    spec: TrackFeatureSpec,
    random_state: int = 42,
) -> ColumnTransformer:
    """Build a picklable, zero-leakage ColumnTransformer for a predictive track."""
    te_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), spec.numeric_features),
            (
                "te",
                TargetEncoder(smooth="auto", cv=te_cv),
                spec.categorical_features,
            ),
            (
                "ohe",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=12,
                    sparse_output=False,
                ),
                spec.categorical_features,
            ),
            (
                "genre_svd",
                Pipeline(
                    [
                        ("tfidf", TfidfVectorizer(token_pattern=r"[^,]+", lowercase=True)),
                        ("svd", TruncatedSVD(n_components=12, random_state=random_state)),
                    ]
                ),
                "genre_clean",
            ),
            (
                "title_svd",
                Pipeline(
                    [
                        (
                            "tfidf",
                            TfidfVectorizer(
                                max_features=300,
                                ngram_range=(1, 2),
                                stop_words="english",
                                sublinear_tf=True,
                            ),
                        ),
                        ("svd", TruncatedSVD(n_components=10, random_state=random_state)),
                    ]
                ),
                "title_clean",
            ),
            (
                "director_svd",
                Pipeline(
                    [
                        (
                            "tfidf",
                            TfidfVectorizer(
                                max_features=120,
                                token_pattern=r"[^,]+",
                                lowercase=True,
                            ),
                        ),
                        ("svd", TruncatedSVD(n_components=6, random_state=random_state)),
                    ]
                ),
                "director_clean",
            ),
        ],
        remainder="drop",
    )


def _find_optimal_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Find the probability threshold in [0.25, 0.75] maximizing F1 score."""
    best_thresh = 0.50
    best_f1 = -1.0
    for thresh in np.linspace(0.25, 0.75, 51):
        preds = (y_prob >= thresh).astype(int)
        score = float(f1_score(y_true, preds, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_thresh = float(thresh)
    return round(best_thresh, 2)


def _compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, float]:
    """Compute discrimination, thresholded accuracy, and probability calibration metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    roc_auc = float(roc_auc_score(y_true, y_prob))
    pr_auc = float(average_precision_score(y_true, y_prob))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    brier = float(brier_score_loss(y_true, y_prob))
    ll = float(log_loss(y_true, np.clip(y_prob, 1e-6, 1.0 - 1e-6)))
    return {
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "f1": round(f1, 4),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "brier_score": round(brier, 4),
        "log_loss": round(ll, 4),
    }


def _tune_hgb_hyperparameters(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    spec: TrackFeatureSpec,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run RandomizedSearchCV over HistGradientBoosting hyperparameters on training fold."""
    base_pipe = Pipeline(
        [
            ("prep", build_track_preprocessor(spec, random_state=random_state)),
            ("clf", HistGradientBoostingClassifier(random_state=random_state)),
        ]
    )
    param_dist = {
        "clf__max_iter": [120, 180, 240],
        "clf__max_depth": [4, 5, 6, 8],
        "clf__learning_rate": [0.03, 0.05, 0.08],
        "clf__min_samples_leaf": [15, 25, 40],
        "clf__l2_regularization": [0.0, 0.5, 2.0],
    }
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)
    search = RandomizedSearchCV(
        estimator=base_pipe,
        param_distributions=param_dist,
        n_iter=8,
        scoring="roc_auc",
        cv=cv,
        random_state=random_state,
        n_jobs=1,
    )
    search.fit(X_train, y_train)
    best_params = {
        k.replace("clf__", ""): v for k, v in search.best_params_.items()
    }
    return {
        "best_params": best_params,
        "best_cv_roc_auc": round(float(search.best_score_), 4),
        "n_candidates_evaluated": 8,
    }


def _build_model_estimators(
    hgb_params: dict[str, Any],
    random_state: int = 42,
) -> list[tuple[str, Any]]:
    """Create the 5 benchmark estimator families using tuned GBDT settings."""
    lr = LogisticRegression(max_iter=1200, C=0.5, random_state=random_state)
    rf = RandomForestClassifier(
        n_estimators=220,
        max_depth=14,
        min_samples_leaf=3,
        random_state=random_state,
        n_jobs=-1,
    )
    et = ExtraTreesClassifier(
        n_estimators=220,
        max_depth=16,
        min_samples_leaf=3,
        random_state=random_state,
        n_jobs=-1,
    )
    hgb = HistGradientBoostingClassifier(random_state=random_state, **hgb_params)
    ensemble = VotingClassifier(
        estimators=[
            ("lr", LogisticRegression(max_iter=1200, C=0.5, random_state=random_state)),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=14,
                    min_samples_leaf=3,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
            ("hgb", HistGradientBoostingClassifier(random_state=random_state, **hgb_params)),
        ],
        voting="soft",
        weights=[1, 2, 2],
    )
    return [
        ("Soft-Voting Ensemble", ensemble),
        ("HistGradientBoosting", hgb),
        ("Random Forest", rf),
        ("Extra Trees", et),
        ("Logistic Regression", lr),
    ]


def _downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 60) -> tuple[list[float], list[float]]:
    if len(x) <= max_points:
        return [round(float(v), 4) for v in x], [round(float(v), 4) for v in y]
    idx = np.linspace(0, len(x) - 1, max_points, dtype=int)
    return [round(float(x[i]), 4) for i in idx], [round(float(y[i]), 4) for i in idx]


@dataclass
class ContentSuccessEngine:
    """
    Production-ready Netflix Content Success Analytics Engine.

    Encapsulates fitted pipelines for both Track A (TV Multi-Season Renewal) and
    Track B (Frontline Acquisition Strategy), calibration thresholds, catalog score
    distributions, and feature importance summaries.
    """

    models_by_track: dict[str, dict[str, Pipeline]]
    best_model_by_track: dict[str, str]
    optimal_thresholds: dict[str, dict[str, float]]
    track_specs: dict[str, TrackFeatureSpec]
    feature_importances: dict[str, list[dict[str, Any]]]
    catalog_scored: pd.DataFrame
    report: dict[str, Any]

    def score_pitch(
        self,
        record: dict[str, Any],
        model_choice: str | None = None,
    ) -> dict[str, Any]:
        """
        Score an existing or hypothetical Netflix content pitch across predictive tracks.

        Computes Frontline Acquisition probability (all titles), TV Show Multi-Season
        Renewal probability (for TV Shows, plus counterfactual estimate if pitched as TV),
        composite Strategic Success Index (0-100), catalog percentile, and peer titles.
        """
        row_eng = build_single_record_frame(record)
        content_type = str(row_eng["type"].iloc[0])

        fr_spec = self.track_specs[TRACK_FRONTLINE]
        fr_models = self.models_by_track[TRACK_FRONTLINE]
        fr_model_name = (
            model_choice
            if model_choice and model_choice in fr_models
            else self.best_model_by_track[TRACK_FRONTLINE]
        )
        fr_pipe = fr_models[fr_model_name]
        fr_prob = float(fr_pipe.predict_proba(row_eng[fr_spec.all_input_columns])[0, 1])

        ren_spec = self.track_specs[TRACK_RENEWAL]
        ren_models = self.models_by_track[TRACK_RENEWAL]
        ren_model_name = (
            model_choice
            if model_choice and model_choice in ren_models
            else self.best_model_by_track[TRACK_RENEWAL]
        )
        ren_pipe = ren_models[ren_model_name]
        ren_prob = float(ren_pipe.predict_proba(row_eng[ren_spec.all_input_columns])[0, 1])

        # Composite Strategic Content Index (0-100)
        # Combines predictive ML probabilities with structural positioning & metadata signals
        focused_bonus = 3.0 if int(row_eng["is_multi_genre"].iloc[0]) == 0 else 0.0
        kids_bonus = 2.5 if str(row_eng["maturity_tier"].iloc[0]) == "Kids" else 0.0
        attr_bonus = 2.0 if int(row_eng["has_director"].iloc[0]) == 1 else 0.0

        if content_type == "TV Show":
            base_score = (0.55 * ren_prob + 0.45 * fr_prob) * 92.0
        else:
            base_score = fr_prob * 92.0

        composite_score = float(np.clip(base_score + focused_bonus + kids_bonus + attr_bonus, 1.0, 99.5))

        ref_scores = self.catalog_scored["composite_success_score"].to_numpy(dtype=float)
        percentile = float(np.mean(ref_scores <= composite_score) * 100.0)

        if composite_score >= 70.0:
            tier = "High-Priority Franchise Tier"
            tier_color = "#10B981"
        elif composite_score >= 50.0:
            tier = "Core Catalog Performer"
            tier_color = "#2563EB"
        else:
            tier = "Niche / Selective Licensing Tier"
            tier_color = "#F59E0B"

        # What-if optimization levers
        levers: list[str] = []
        if int(row_eng["is_multi_genre"].iloc[0]) == 1:
            levers.append(
                "Focused single-genre positioning historically achieves higher frontline freshness (+9 pp) and TV renewal (+7.6 pp) than multi-tag crossovers."
            )
        if int(row_eng["has_director"].iloc[0]) == 0 and content_type == "Movie":
            levers.append(
                "Attributing a lead director improves Movie metadata completeness and frontline catalog discoverability."
            )
        if str(row_eng["region_hub"].iloc[0]) in {"East Asia", "South Asia"} and content_type == "TV Show":
            levers.append(
                "Series from East/South Asia frequently run as single-season limited formats — structure economics for 1-season ROI."
            )
        if content_type == "Movie" and ren_prob >= 0.40:
            levers.append(
                f"This profile scores {ren_prob * 100:.1f}% on TV multi-season viability — consider serialized adaptation."
            )
        if not levers:
            levers.append("Strong baseline profile: focused positioning, well-aligned hub, and high frontline viability.")

        # Closest matching catalog peers by type + primary country/hub + composite score proximity
        peers = self.catalog_scored[self.catalog_scored["type"] == content_type].copy()
        peers["score_gap"] = np.abs(peers["composite_success_score"] - composite_score)
        same_hub = peers[peers["region_hub"] == row_eng["region_hub"].iloc[0]]
        peer_pool = same_hub if len(same_hub) >= 5 else peers
        top_peers = peer_pool.nsmallest(5, "score_gap")[
            [
                "title",
                "type",
                "primary_country",
                "rating",
                "duration",
                "listed_in",
                "frontline_prob",
                "renewal_prob",
                "composite_success_score",
            ]
        ].to_dict(orient="records")

        return {
            "title": str(row_eng["title"].iloc[0]),
            "type": content_type,
            "region_hub": str(row_eng["region_hub"].iloc[0]),
            "maturity_tier": str(row_eng["maturity_tier"].iloc[0]),
            "frontline_probability": round(fr_prob, 4),
            "frontline_model": fr_model_name,
            "renewal_probability": round(ren_prob, 4),
            "renewal_model": ren_model_name,
            "composite_success_score": round(composite_score, 1),
            "catalog_percentile": round(percentile, 1),
            "strategic_tier": tier,
            "tier_color": tier_color,
            "optimization_levers": levers,
            "similar_catalog_peers": top_peers,
            "engineered_snapshot": {
                "catalog_lag_years": int(row_eng["catalog_lag_years"].iloc[0]),
                "region_hub": str(row_eng["region_hub"].iloc[0]),
                "maturity_tier": str(row_eng["maturity_tier"].iloc[0]),
                "maturity_score": int(row_eng["maturity_score"].iloc[0]),
                "genre_count": int(row_eng["genre_count"].iloc[0]),
                "country_count": int(row_eng["country_count"].iloc[0]),
                "is_co_production": int(row_eng["is_co_production"].iloc[0]),
                "has_director": int(row_eng["has_director"].iloc[0]),
                "title_word_count": int(row_eng["title_word_count"].iloc[0]),
                "is_sequel_or_part": int(row_eng["is_sequel_or_part"].iloc[0]),
            },
        }

    def save(self, artifacts_dir: Path | str = ARTIFACTS_DIR) -> Path:
        out_dir = Path(artifacts_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / ARTIFACT_FILENAME
        joblib.dump(self, path, compress=3)
        return path

    @classmethod
    def load(cls, artifacts_dir: Path | str = ARTIFACTS_DIR) -> "ContentSuccessEngine":
        path = Path(artifacts_dir) / ARTIFACT_FILENAME
        if not path.exists():
            raise FileNotFoundError(f"Artifacts not found at {path}")
        return joblib.load(path)


def _evaluate_track(
    engineered: pd.DataFrame,
    track_name: str,
    random_state: int = 42,
    verbose: bool = False,
) -> dict[str, Any]:
    """Train, tune, cross-validate, and evaluate 5 model families on one track."""
    X, y, spec, subset = prepare_track_dataset(engineered, track_name)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=random_state
    )

    if verbose:
        print(f"[{track_name}] Tuning HistGradientBoosting (n_train={len(X_train)}, pos_rate={y.mean():.3f})...")
    tuning_info = _tune_hgb_hyperparameters(X_train, y_train, spec, random_state=random_state)
    estimators = _build_model_estimators(tuning_info["best_params"], random_state=random_state)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    leaderboard: list[dict[str, Any]] = []
    roc_curves: dict[str, dict[str, list[float]]] = {}
    pr_curves: dict[str, dict[str, list[float]]] = {}
    calibration_curves: dict[str, dict[str, list[float]]] = {}
    test_probs_by_model: dict[str, np.ndarray] = {}
    fitted_models: dict[str, Pipeline] = {}
    thresholds: dict[str, float] = {}

    for model_name, clf in estimators:
        t0 = time.perf_counter()
        pipe = Pipeline(
            [
                ("prep", build_track_preprocessor(spec, random_state=random_state)),
                ("clf", clf),
            ]
        )
        cv_res = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision", "f1": "f1"},
            n_jobs=1,
        )
        pipe.fit(X_train, y_train)
        fit_sec = round(time.perf_counter() - t0, 2)

        y_prob_test = pipe.predict_proba(X_test)[:, 1]
        y_prob_train = pipe.predict_proba(X_train)[:, 1]
        opt_thresh = _find_optimal_f1_threshold(y_train, y_prob_train)
        metrics_test = _compute_classification_metrics(y_test, y_prob_test, threshold=opt_thresh)

        row = {
            "model_name": model_name,
            **metrics_test,
            "optimal_threshold": opt_thresh,
            "cv_roc_auc_mean": round(float(np.mean(cv_res["test_roc_auc"])), 4),
            "cv_roc_auc_std": round(float(np.std(cv_res["test_roc_auc"])), 4),
            "cv_pr_auc_mean": round(float(np.mean(cv_res["test_pr_auc"])), 4),
            "cv_f1_mean": round(float(np.mean(cv_res["test_f1"])), 4),
            "fit_seconds": fit_sec,
        }
        leaderboard.append(row)
        test_probs_by_model[model_name] = y_prob_test
        thresholds[model_name] = opt_thresh

        fpr, tpr, _ = roc_curve(y_test, y_prob_test)
        fpr_ds, tpr_ds = _downsample_curve(fpr, tpr, max_points=55)
        roc_curves[model_name] = {"fpr": fpr_ds, "tpr": tpr_ds}

        prec_arr, rec_arr, _ = precision_recall_curve(y_test, y_prob_test)
        rec_ds, prec_ds = _downsample_curve(rec_arr[::-1], prec_arr[::-1], max_points=55)
        pr_curves[model_name] = {"recall": rec_ds, "precision": prec_ds}

        prob_true, prob_pred = calibration_curve(y_test, y_prob_test, n_bins=8, strategy="quantile")
        calibration_curves[model_name] = {
            "prob_pred": [round(float(v), 4) for v in prob_pred],
            "prob_true": [round(float(v), 4) for v in prob_true],
        }

        # Refit final production pipeline on 100% of track data
        prod_pipe = Pipeline(
            [
                ("prep", build_track_preprocessor(spec, random_state=random_state)),
                ("clf", clf),
            ]
        )
        prod_pipe.fit(X, y)
        fitted_models[model_name] = prod_pipe

        if verbose:
            print(
                f"  {model_name:22s} | ROC-AUC={row['roc_auc']:.4f} | "
                f"PR-AUC={row['pr_auc']:.4f} | F1={row['f1']:.4f} | Brier={row['brier_score']:.4f}"
            )

    leaderboard.sort(key=lambda r: (r["roc_auc"], r["pr_auc"], -r["brier_score"]), reverse=True)
    best_model_name = leaderboard[0]["model_name"]

    # Holdout pipeline for leak-free permutation importance on unseen test rows
    best_clf_factory = dict(_build_model_estimators(tuning_info["best_params"], random_state=random_state))[
        best_model_name
    ]
    eval_best_pipe = Pipeline(
        [
            ("prep", build_track_preprocessor(spec, random_state=random_state)),
            ("clf", best_clf_factory),
        ]
    )
    eval_best_pipe.fit(X_train, y_train)
    perm = permutation_importance(
        eval_best_pipe,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=5,
        random_state=random_state,
        n_jobs=1,
    )
    imp_rows: list[dict[str, Any]] = []
    for col, mean_val, std_val in zip(X_test.columns, perm.importances_mean, perm.importances_std):
        imp_rows.append(
            {
                "feature": col,
                "display_name": FEATURE_DISPLAY_NAMES.get(col, col),
                "importance_mean": round(float(mean_val), 5),
                "importance_std": round(float(std_val), 5),
            }
        )
    imp_rows.sort(key=lambda r: r["importance_mean"], reverse=True)

    best_probs = test_probs_by_model[best_model_name]
    score_hist = {
        "positive_probs": [round(float(v), 4) for v in best_probs[y_test == 1]],
        "negative_probs": [round(float(v), 4) for v in best_probs[y_test == 0]],
    }

    return {
        "track_name": track_name,
        "spec": spec,
        "n_samples": int(len(X)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "positive_rate": round(float(y.mean()), 4),
        "positive_label": spec.positive_label,
        "negative_label": spec.negative_label,
        "feature_count_raw": int(len(spec.all_input_columns)),
        "excluded_leaky_columns": list(spec.excluded_leaky_columns),
        "tuning_summary": tuning_info,
        "best_model_name": best_model_name,
        "best_model_metrics": leaderboard[0],
        "leaderboard": leaderboard,
        "roc_curves": roc_curves,
        "pr_curves": pr_curves,
        "calibration_curves": calibration_curves,
        "score_hist": score_hist,
        "feature_importances": imp_rows,
        "fitted_models": fitted_models,
        "thresholds": thresholds,
    }


def _save_visual_reports(
    engineered: pd.DataFrame,
    report: dict[str, Any],
    catalog_scored: pd.DataFrame,
    reports_dir: Path,
) -> None:
    """Generate the 4 publication-grade PNG visual reports in reports/."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#CBD5E1",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 10,
        }
    )

    # 1. model_comparison.png (2x2: Track A bar + ROC, Track B bar + ROC)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=160)
    for row_idx, track_name in enumerate(TRACKS):
        tr = report["tracks"][track_name]
        lb = tr["leaderboard"]
        names = [r["model_name"] for r in lb][::-1]
        aucs = [r["roc_auc"] for r in lb][::-1]
        prs = [r["pr_auc"] for r in lb][::-1]
        colors = [MODEL_COLORS.get(n, "#64748B") for n in names]

        ax_bar = axes[row_idx, 0]
        y_pos = np.arange(len(names))
        ax_bar.barh(y_pos + 0.16, aucs, height=0.30, color=colors, label="ROC-AUC")
        ax_bar.barh(y_pos - 0.16, prs, height=0.30, color=colors, alpha=0.45, label="PR-AUC")
        ax_bar.set_yticks(y_pos)
        ax_bar.set_yticklabels(names, fontweight="bold")
        ax_bar.set_xlim(0.4, 0.99)
        ax_bar.set_title(f"{track_name}\nHoldout ROC-AUC vs PR-AUC", fontweight="bold")
        ax_bar.set_xlabel("Score (Higher is Better)")
        for i, (a, p) in enumerate(zip(aucs, prs)):
            ax_bar.text(a + 0.008, i + 0.16, f"{a:.3f}", va="center", fontsize=8.5, fontweight="bold")
            ax_bar.text(p + 0.008, i - 0.16, f"{p:.3f}", va="center", fontsize=8)
        legend_handles = [
            matplotlib.patches.Patch(facecolor="#334155", label="ROC-AUC (solid)"),
            matplotlib.patches.Patch(facecolor="#334155", alpha=0.45, label="PR-AUC (light)"),
        ]
        ax_bar.legend(handles=legend_handles, loc="lower right", frameon=True, fontsize=8)

        ax_roc = axes[row_idx, 1]
        for r in lb:
            m_name = r["model_name"]
            c = tr["roc_curves"][m_name]
            ax_roc.plot(
                c["fpr"],
                c["tpr"],
                lw=2.2 if m_name == tr["best_model_name"] else 1.5,
                color=MODEL_COLORS.get(m_name, "#64748B"),
                label=f"{m_name} ({r['roc_auc']:.3f})",
            )
        ax_roc.plot([0, 1], [0, 1], linestyle="--", color="#94A3B8", lw=1.2, label="Random (0.500)")
        ax_roc.set_title(f"{track_name}\nHoldout ROC Curves", fontweight="bold")
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.legend(loc="lower right", frameon=True, fontsize=8)

    fig.suptitle(
        "Task 6: Multi-Model Performance Comparison Across Predictive Tracks",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(reports_dir / "model_comparison.png")
    plt.close(fig)

    # 2. feature_engineering_drivers.png
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=160)
    for idx, track_name in enumerate(TRACKS):
        tr = report["tracks"][track_name]
        top_imp = tr["feature_importances"][:12][::-1]
        labels = [r["display_name"] for r in top_imp]
        vals = [max(0.0, r["importance_mean"]) for r in top_imp]
        errs = [r["importance_std"] for r in top_imp]
        ax = axes[idx]
        ax.barh(
            labels,
            vals,
            xerr=errs,
            color=TRACK_COLORS[track_name],
            alpha=0.88,
            ecolor="#475569",
            capsize=3,
        )
        ax.set_title(
            f"{track_name}\nPermutation Drivers ({tr['best_model_name']})",
            fontweight="bold",
            fontsize=11,
        )
        ax.set_xlabel("Holdout ROC-AUC Drop on Permutation")
    fig.suptitle(
        "Task 6: Leak-Free Engineered Feature Importance Drivers",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(reports_dir / "feature_engineering_drivers.png")
    plt.close(fig)

    # 3. automated_business_insights.png (2x2 executive dashboard)
    bi = report["business_intelligence"]
    bd = bi["breakdowns"]
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2), dpi=160)

    # Panel A: Country TV Renewal Rates
    c_tv = [r for r in bd["by_country_top"] if r["tv_renewal_rate_pct"] is not None and r["tv_titles"] >= 35]
    c_tv.sort(key=lambda r: r["tv_renewal_rate_pct"])
    c_tv = c_tv[-10:]
    axes[0, 0].barh(
        [f"{r['country']} (n={r['tv_titles']})" for r in c_tv],
        [r["tv_renewal_rate_pct"] for r in c_tv],
        color="#E50914",
        alpha=0.88,
    )
    axes[0, 0].axvline(
        bi["executive_kpis"]["tv_renewal_rate_pct"],
        color="#0F172A",
        linestyle="--",
        lw=1.3,
        label=f"TV Avg ({bi['executive_kpis']['tv_renewal_rate_pct']:.1f}%)",
    )
    axes[0, 0].set_title("TV Show Multi-Season Renewal Rate by Country", fontweight="bold")
    axes[0, 0].set_xlabel("Multi-Season Renewal Rate (%)")
    axes[0, 0].legend(loc="lower right", fontsize=8.5)

    # Panel B: Maturity Tier Renewal vs Frontline
    mat = bd["by_maturity_tier"]
    x_m = np.arange(len(mat))
    axes[0, 1].bar(x_m - 0.18, [r["tv_renewal_rate_pct"] for r in mat], width=0.35, color="#E50914", label="TV Renewal %")
    axes[0, 1].bar(x_m + 0.18, [r["frontline_rate_pct"] for r in mat], width=0.35, color="#2563EB", label="Frontline <=1Yr %")
    axes[0, 1].set_xticks(x_m)
    axes[0, 1].set_xticklabels([r["maturity_tier"] for r in mat], fontweight="bold")
    axes[0, 1].set_title("Success & Freshness Rates by Audience Maturity Tier", fontweight="bold")
    axes[0, 1].set_ylabel("Percentage (%)")
    axes[0, 1].legend(fontsize=8.5)

    # Panel C: Genre Strategic Scatter (Volume vs Frontline Rate)
    genres = bd["by_genre"][:16]
    axes[1, 0].scatter(
        [g["titles"] for g in genres],
        [g["frontline_rate_pct"] for g in genres],
        s=[max(65, min(280, g["titles"] * 0.12)) for g in genres],
        color="#10B981",
        alpha=0.78,
        edgecolors="#0F172A",
    )
    for g in genres[:10]:
        axes[1, 0].annotate(
            g["genre"],
            (g["titles"], g["frontline_rate_pct"]),
            xytext=(5, 3),
            textcoords="offset points",
            fontsize=7.5,
        )
    axes[1, 0].set_title("Genre Volume vs Frontline Acquisition Share", fontweight="bold")
    axes[1, 0].set_xlabel("Catalog Title Count")
    axes[1, 0].set_ylabel("Frontline <=1Yr Share (%)")

    # Panel D: Annual Frontline Acquisition Shift
    ann = bd["by_added_year"]
    yrs = [r["year"] for r in ann]
    axes[1, 1].plot(yrs, [r["frontline_tv_pct"] for r in ann], marker="o", lw=2.3, color="#E50914", label="TV Show Frontline %")
    axes[1, 1].plot(yrs, [r["frontline_movie_pct"] for r in ann], marker="s", lw=2.3, color="#2563EB", label="Movie Frontline %")
    axes[1, 1].plot(yrs, [r["tv_share_pct"] for r in ann], marker="^", lw=2.0, linestyle="--", color="#10B981", label="TV Share of Additions %")
    axes[1, 1].set_title("Annual Frontline Acquisition & Format Mix (2015-2021)", fontweight="bold")
    axes[1, 1].set_xlabel("Year Added")
    axes[1, 1].set_ylabel("Percentage (%)")
    axes[1, 1].legend(fontsize=8.5)

    fig.suptitle(
        "Task 6: Automated Business Intelligence & Strategic Catalog Insights",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(reports_dir / "automated_business_insights.png")
    plt.close(fig)

    # 4. calibration_and_score_distribution.png
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=160)
    ax_cal = axes[0]
    for track_name in TRACKS:
        tr = report["tracks"][track_name]
        best_m = tr["best_model_name"]
        cal = tr["calibration_curves"][best_m]
        ax_cal.plot(
            cal["prob_pred"],
            cal["prob_true"],
            marker="o",
            lw=2.2,
            color=TRACK_COLORS[track_name],
            label=f"{track_name} ({best_m}, Brier={tr['best_model_metrics']['brier_score']:.3f})",
        )
    ax_cal.plot([0, 1], [0, 1], linestyle="--", color="#64748B", lw=1.3, label="Perfect Calibration")
    ax_cal.set_title("Probability Calibration Reliability Curve", fontweight="bold")
    ax_cal.set_xlabel("Mean Predicted Probability")
    ax_cal.set_ylabel("Observed Empirical Rate")
    ax_cal.legend(loc="upper left", fontsize=8)

    ax_dist = axes[1]
    tv_scored = catalog_scored[catalog_scored["type"] == "TV Show"]
    mv_scored = catalog_scored[catalog_scored["type"] == "Movie"]
    ax_dist.hist(
        mv_scored["composite_success_score"],
        bins=24,
        alpha=0.55,
        color="#2563EB",
        label=f"Movies (mean={mv_scored['composite_success_score'].mean():.1f})",
    )
    ax_dist.hist(
        tv_scored["composite_success_score"],
        bins=24,
        alpha=0.60,
        color="#E50914",
        label=f"TV Shows (mean={tv_scored['composite_success_score'].mean():.1f})",
    )
    ax_dist.set_title("Catalog Composite Strategic Score Distribution (0-100)", fontweight="bold")
    ax_dist.set_xlabel("Composite Strategic Success Score")
    ax_dist.set_ylabel("Number of Titles")
    ax_dist.legend(fontsize=8.5)

    fig.suptitle(
        "Task 6: Model Probability Calibration & Catalog Strategic Score Separation",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(reports_dir / "calibration_and_score_distribution.png")
    plt.close(fig)


def fit_engine(
    dataset_path: Path | str | None = None,
    random_state: int = 42,
    verbose: bool = False,
) -> ContentSuccessEngine:
    """Train the end-to-end Task 6 engine across both tracks and generate insights."""
    raw_df = load_raw_dataset(dataset_path)
    engineered = engineer_advanced_features(raw_df)

    track_evals: dict[str, dict[str, Any]] = {}
    models_by_track: dict[str, dict[str, Pipeline]] = {}
    best_model_by_track: dict[str, str] = {}
    optimal_thresholds: dict[str, dict[str, float]] = {}
    track_specs: dict[str, TrackFeatureSpec] = {}
    feature_importances: dict[str, list[dict[str, Any]]] = {}

    for track_name in TRACKS:
        res = _evaluate_track(
            engineered,
            track_name=track_name,
            random_state=random_state,
            verbose=verbose,
        )
        models_by_track[track_name] = res.pop("fitted_models")
        optimal_thresholds[track_name] = res.pop("thresholds")
        track_specs[track_name] = res.pop("spec")
        best_model_by_track[track_name] = res["best_model_name"]
        feature_importances[track_name] = res["feature_importances"]
        track_evals[track_name] = res

    # Score full catalog using fitted production pipelines
    fr_spec = track_specs[TRACK_FRONTLINE]
    ren_spec = track_specs[TRACK_RENEWAL]
    fr_best_pipe = models_by_track[TRACK_FRONTLINE][best_model_by_track[TRACK_FRONTLINE]]
    ren_best_pipe = models_by_track[TRACK_RENEWAL][best_model_by_track[TRACK_RENEWAL]]

    fr_probs = fr_best_pipe.predict_proba(engineered[fr_spec.all_input_columns])[:, 1]
    ren_probs = ren_best_pipe.predict_proba(engineered[ren_spec.all_input_columns])[:, 1]

    focused_bonus = (1.0 - engineered["is_multi_genre"].to_numpy(dtype=float)) * 3.0
    kids_bonus = (engineered["maturity_tier"] == "Kids").to_numpy(dtype=float) * 2.5
    dir_bonus = engineered["has_director"].to_numpy(dtype=float) * 2.0
    is_tv = (engineered["type"] == "TV Show").to_numpy()
    raw_comp = np.where(is_tv, (0.55 * ren_probs + 0.45 * fr_probs) * 92.0, fr_probs * 92.0)
    composite_scores = np.clip(raw_comp + focused_bonus + kids_bonus + dir_bonus, 1.0, 99.5)

    catalog_scored = engineered[
        [
            "title",
            "type",
            "primary_country",
            "region_hub",
            "rating",
            "maturity_tier",
            "release_year",
            "added_year",
            "catalog_lag_years",
            "duration",
            "listed_in",
            "is_co_production",
            "has_director",
            "is_multi_season",
            "is_frontline_fresh",
        ]
    ].copy()
    catalog_scored["frontline_prob"] = np.round(fr_probs, 4)
    catalog_scored["renewal_prob"] = np.round(ren_probs, 4)
    catalog_scored["composite_success_score"] = np.round(composite_scores, 1)

    bi_bundle = generate_automated_insights(engineered, track_evals)

    report = {
        "task": "Task 6 (Advanced) - Netflix Content Success Analytics Engine",
        "dataset_summary": {
            "total_rows": int(len(raw_df)),
            "tv_rows": int((engineered["type"] == "TV Show").sum()),
            "movie_rows": int((engineered["type"] == "Movie").sum()),
            "excluded_id_columns": ["show_id"],
            "engineered_columns_count": int(engineered.shape[1]),
        },
        "best_model_by_track": best_model_by_track,
        "tracks": track_evals,
        "business_intelligence": bi_bundle,
    }

    return ContentSuccessEngine(
        models_by_track=models_by_track,
        best_model_by_track=best_model_by_track,
        optimal_thresholds=optimal_thresholds,
        track_specs=track_specs,
        feature_importances=feature_importances,
        catalog_scored=catalog_scored,
        report=report,
    )


def run_pipeline(
    dataset_path: Path | str | None = None,
    artifacts_dir: Path | str = ARTIFACTS_DIR,
    reports_dir: Path | str = REPORTS_DIR,
    random_state: int = 42,
    verbose: bool = False,
) -> dict[str, Any]:
    """Execute full Task 6 pipeline, save joblib artifacts, JSON/MD reports, and PNG plots."""
    engine = fit_engine(
        dataset_path=dataset_path,
        random_state=random_state,
        verbose=verbose,
    )
    engine.save(artifacts_dir)

    rep_dir = Path(reports_dir)
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / REPORT_FILENAME).write_text(
        json.dumps(engine.report, indent=2),
        encoding="utf-8",
    )
    (rep_dir / INSIGHTS_MD_FILENAME).write_text(
        render_insights_markdown(engine.report),
        encoding="utf-8",
    )
    engineered = engineer_advanced_features(load_raw_dataset(dataset_path))
    _save_visual_reports(engineered, engine.report, engine.catalog_scored, rep_dir)
    return engine.report


def train_engine_for_app(force_retrain: bool = False) -> ContentSuccessEngine:
    """Load pre-computed artifacts or run pipeline if missing/forced."""
    artifact_file = ARTIFACTS_DIR / ARTIFACT_FILENAME
    if not force_retrain and artifact_file.exists():
        return ContentSuccessEngine.load(ARTIFACTS_DIR)
    run_pipeline(verbose=False)
    return ContentSuccessEngine.load(ARTIFACTS_DIR)
