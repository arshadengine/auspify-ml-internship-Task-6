"""Unit and Streamlit UI tests for Task 6: Netflix Content Success Analytics Engine."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

TASK_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TASK_DIR))

from src.data_prep import (
    ID_COLUMNS,
    TRACK_FRONTLINE,
    TRACK_RENEWAL,
    TRACKS,
    build_single_record_frame,
    engineer_advanced_features,
    get_track_spec,
    load_raw_dataset,
    prepare_track_dataset,
)
from src.engine import (
    ARTIFACT_FILENAME,
    INSIGHTS_MD_FILENAME,
    REPORT_FILENAME,
    ContentSuccessEngine,
    run_pipeline,
    train_engine_for_app,
)


def test_feature_engineering_and_zero_leakage() -> None:
    raw = load_raw_dataset()
    eng = engineer_advanced_features(raw)

    assert len(eng) == len(raw)
    for col in ID_COLUMNS:
        assert col not in eng.columns

    expected_cols = {
        "added_year",
        "added_month",
        "catalog_lag_years",
        "region_hub",
        "maturity_tier",
        "maturity_score",
        "genre_count",
        "is_multi_genre",
        "is_multi_season",
        "is_frontline_fresh",
    }
    assert expected_cols.issubset(eng.columns)

    # Track A (TV Renewal): strictly excludes duration & movie flags
    X_ren, y_ren, spec_ren, _ = prepare_track_dataset(eng, TRACK_RENEWAL)
    assert len(X_ren) == int((raw["type"] == "TV Show").sum())
    assert set(y_ren).issubset({0, 1})
    for leaky in spec_ren.excluded_leaky_columns:
        assert leaky not in X_ren.columns

    # Track B (Frontline Strategy): strictly excludes release_year & date_added derivatives
    X_fr, y_fr, spec_fr, _ = prepare_track_dataset(eng, TRACK_FRONTLINE)
    assert len(X_fr) == len(raw)
    assert set(y_fr).issubset({0, 1})
    for leaky in spec_fr.excluded_leaky_columns:
        assert leaky not in X_fr.columns

    single = build_single_record_frame(
        {
            "title": "Test Franchise: Part 2",
            "type": "TV Show",
            "duration": "1 Season",
            "rating": "TV-Y7",
            "country": "Canada",
            "listed_in": "Kids' TV",
        }
    )
    assert len(single) == 1
    assert single["region_hub"].iloc[0] == "North America"
    assert single["maturity_tier"].iloc[0] == "Kids"
    assert single["is_sequel_or_part"].iloc[0] == 1


def test_end_to_end_pipeline_artifacts_insights_and_scoring(tmp_path: Path) -> None:
    artifacts_dir = tmp_path / "artifacts"
    reports_dir = tmp_path / "reports"

    report = run_pipeline(
        artifacts_dir=artifacts_dir,
        reports_dir=reports_dir,
        random_state=42,
    )

    assert (artifacts_dir / ARTIFACT_FILENAME).exists()
    assert (reports_dir / REPORT_FILENAME).exists()
    assert (reports_dir / INSIGHTS_MD_FILENAME).exists()
    assert (reports_dir / "model_comparison.png").exists()
    assert (reports_dir / "feature_engineering_drivers.png").exists()
    assert (reports_dir / "automated_business_insights.png").exists()
    assert (reports_dir / "calibration_and_score_distribution.png").exists()

    parsed = json.loads((reports_dir / REPORT_FILENAME).read_text(encoding="utf-8"))
    assert set(parsed["best_model_by_track"].keys()) == set(TRACKS)

    for track_name in TRACKS:
        tr = parsed["tracks"][track_name]
        lb = tr["leaderboard"]
        assert len(lb) == 5
        aucs = [r["roc_auc"] for r in lb]
        assert aucs == sorted(aucs, reverse=True)
        # Winning model meaningfully beats random 0.50 baseline
        assert lb[0]["roc_auc"] > 0.72
        assert lb[0]["pr_auc"] > tr["positive_rate"]

    insights = parsed["business_intelligence"]["insights"]
    assert len(insights) >= 6
    for item in insights:
        assert "nan" not in item["headline"].lower()
        assert "nan" not in item["evidence"].lower()

    engine = ContentSuccessEngine.load(artifacts_dir)
    scored = engine.score_pitch(
        {
            "title": "Galactic Guardians",
            "type": "TV Show",
            "duration": "1 Season",
            "rating": "TV-Y7",
            "country": "Canada",
            "director": "Not Given",
            "release_year": 2021,
            "listed_in": "Kids' TV",
        }
    )
    assert 0.0 <= scored["frontline_probability"] <= 1.0
    assert 0.0 <= scored["renewal_probability"] <= 1.0
    assert 1.0 <= scored["composite_success_score"] <= 99.5
    assert len(scored["similar_catalog_peers"]) == 5
    assert len(scored["optimization_levers"]) >= 1

    with pytest.raises(ValueError, match="Unknown track"):
        get_track_spec("Invalid Track")

    app_engine = train_engine_for_app(force_retrain=False)
    assert set(app_engine.best_model_by_track.keys()) == set(TRACKS)


def test_streamlit_app_renders_and_interacts() -> None:
    app_path = TASK_DIR / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=25).run()
    assert not at.exception
    assert at.session_state["theme_mode"] == "light"

    # Toggle Dark Mode
    at.button(key="theme_toggle_btn").click().run()
    assert not at.exception
    assert at.session_state["theme_mode"] == "dark"

    # Switch track and model in sidebar
    at.selectbox(key="sidebar_track").select(TRACK_FRONTLINE).run()
    at.selectbox(key="sidebar_model").select("Soft-Voting Ensemble").run()
    assert not at.exception

    # Load preset title metadata and re-score
    at.button(key="load_preset_btn").click().run()
    assert not at.exception
