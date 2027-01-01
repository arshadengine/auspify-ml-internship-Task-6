"""Advanced feature engineering and leak-free dataset preparation for Task 6."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

TASK_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_DIR = TASK_DIR.parent
DEFAULT_DATASET_PATH = (
    TASK_DIR / "Dataset.csv"
    if (TASK_DIR / "Dataset.csv").exists()
    else WORKSPACE_DIR / "Dataset.csv"
)

ID_COLUMNS: tuple[str, ...] = ("show_id",)

TRACK_RENEWAL = "TV Show Multi-Season Renewal"
TRACK_FRONTLINE = "Frontline Acquisition Strategy"
TRACKS: tuple[str, ...] = (TRACK_RENEWAL, TRACK_FRONTLINE)

RATING_MATURITY_MAP: dict[str, str] = {
    "TV-Y": "Kids",
    "TV-Y7": "Kids",
    "TV-Y7-FV": "Kids",
    "G": "Kids",
    "TV-G": "Kids",
    "PG": "Family (PG)",
    "TV-PG": "Family (PG)",
    "PG-13": "Teens (13+)",
    "TV-14": "Teens (13+)",
    "R": "Adults (17+)",
    "TV-MA": "Adults (17+)",
    "NC-17": "Adults (17+)",
    "NR": "Adults (17+)",
    "UR": "Adults (17+)",
}

MATURITY_SCORE_MAP: dict[str, int] = {
    "Kids": 1,
    "Family (PG)": 2,
    "Teens (13+)": 3,
    "Adults (17+)": 4,
}

REGION_HUB_MAP: dict[str, str] = {
    "United States": "North America",
    "Canada": "North America",
    "Mexico": "Latin America",
    "Brazil": "Latin America",
    "Argentina": "Latin America",
    "Colombia": "Latin America",
    "Chile": "Latin America",
    "Peru": "Latin America",
    "United Kingdom": "Europe",
    "France": "Europe",
    "Spain": "Europe",
    "Germany": "Europe",
    "Italy": "Europe",
    "Poland": "Europe",
    "Turkey": "Europe",
    "Netherlands": "Europe",
    "Belgium": "Europe",
    "Sweden": "Europe",
    "Denmark": "Europe",
    "Norway": "Europe",
    "Ireland": "Europe",
    "India": "South Asia",
    "Pakistan": "South Asia",
    "Bangladesh": "South Asia",
    "Japan": "East Asia",
    "South Korea": "East Asia",
    "China": "East Asia",
    "Taiwan": "East Asia",
    "Hong Kong": "East Asia",
    "Thailand": "Southeast Asia",
    "Indonesia": "Southeast Asia",
    "Philippines": "Southeast Asia",
    "Malaysia": "Southeast Asia",
    "Singapore": "Southeast Asia",
    "Vietnam": "Southeast Asia",
    "Australia": "Oceania",
    "New Zealand": "Oceania",
    "Egypt": "MENA & Africa",
    "Nigeria": "MENA & Africa",
    "South Africa": "MENA & Africa",
    "Lebanon": "MENA & Africa",
    "Saudi Arabia": "MENA & Africa",
    "United Arab Emirates": "MENA & Africa",
    "Israel": "MENA & Africa",
    "Not Given": "Unattributed",
}

STRATEGIC_GENRE_PATTERNS: dict[str, tuple[str, ...]] = {
    "genre_flag_international": ("international movies", "international tv shows"),
    "genre_flag_drama": ("dramas", "tv dramas"),
    "genre_flag_comedy": ("comedies", "tv comedies", "stand-up comedy"),
    "genre_flag_documentary": ("documentaries", "docuseries"),
    "genre_flag_kids_family": ("children & family movies", "kids' tv"),
    "genre_flag_crime_thriller": ("crime tv shows", "thrillers", "tv thrillers", "tv mysteries"),
    "genre_flag_action": ("action & adventure", "tv action & adventure"),
    "genre_flag_scifi_fantasy": ("sci-fi & fantasy", "tv sci-fi & fantasy"),
    "genre_flag_anime": ("anime series", "anime features"),
    "genre_flag_reality": ("reality tv",),
    "genre_flag_romantic": ("romantic movies", "romantic tv shows"),
    "genre_flag_independent": ("independent movies",),
}

FEATURE_DISPLAY_NAMES: dict[str, str] = {
    "release_year": "Release Year",
    "added_year": "Catalog Year Added",
    "added_month": "Calendar Month Added",
    "added_quarter": "Quarter Added",
    "is_q4_release": "Q4 Holiday Window Flag",
    "is_summer_peak": "Mid-Year Surge Flag (Jun-Jul)",
    "month_sin": "Seasonal Month (Sin)",
    "month_cos": "Seasonal Month (Cos)",
    "catalog_lag_years": "Catalog Acquisition Lag (Yrs)",
    "log_catalog_lag": "Log Acquisition Lag",
    "is_movie": "Movie Format Flag",
    "duration_minutes": "Movie Runtime (Minutes)",
    "duration_seasons": "TV Show Seasons",
    "has_director": "Director Attribution Flag",
    "has_country": "Country Attribution Flag",
    "director_count": "Number of Credited Directors",
    "country_count": "Number of Production Countries",
    "is_co_production": "International Co-Production Flag",
    "genre_count": "Genre Tag Richness",
    "is_multi_genre": "Multi-Genre Crossover Flag",
    "title_char_len": "Title Character Length",
    "title_word_count": "Title Word Count",
    "has_subtitle_colon": "Franchise Subtitle Marker (: / -)",
    "has_title_number": "Numeric Sequel/Edition Marker",
    "is_sequel_or_part": "Sequel / Part Keyword Signal",
    "is_non_ascii_title": "Localized Non-ASCII Title Flag",
    "maturity_score": "Audience Maturity Score (1-4)",
    "type": "Content Format (Movie / TV Show)",
    "rating": "Audience Rating",
    "primary_country": "Primary Production Country",
    "region_hub": "Macro Regional Hub",
    "maturity_tier": "Audience Maturity Tier",
    "genre_clean": "Genre Semantic Profile (TF-IDF + SVD)",
    "title_clean": "Title Semantic Profile (TF-IDF + SVD)",
    "director_clean": "Director Semantic Profile (TF-IDF + SVD)",
    "genre_flag_international": "Genre: International",
    "genre_flag_drama": "Genre: Drama",
    "genre_flag_comedy": "Genre: Comedy / Stand-Up",
    "genre_flag_documentary": "Genre: Documentary / Docuseries",
    "genre_flag_kids_family": "Genre: Kids & Family",
    "genre_flag_crime_thriller": "Genre: Crime / Thriller / Mystery",
    "genre_flag_action": "Genre: Action & Adventure",
    "genre_flag_scifi_fantasy": "Genre: Sci-Fi & Fantasy",
    "genre_flag_anime": "Genre: Anime",
    "genre_flag_reality": "Genre: Reality TV",
    "genre_flag_romantic": "Genre: Romance",
    "genre_flag_independent": "Genre: Independent",
}

COMMON_NUMERIC_ENGINEERED: list[str] = [
    "has_director",
    "has_country",
    "director_count",
    "country_count",
    "is_co_production",
    "genre_count",
    "is_multi_genre",
    "title_char_len",
    "title_word_count",
    "has_subtitle_colon",
    "has_title_number",
    "is_sequel_or_part",
    "is_non_ascii_title",
    "maturity_score",
] + list(STRATEGIC_GENRE_PATTERNS.keys())

RENEWAL_NUMERIC_FEATURES: list[str] = [
    "release_year",
    "added_year",
    "added_month",
    "added_quarter",
    "is_q4_release",
    "is_summer_peak",
    "month_sin",
    "month_cos",
    "catalog_lag_years",
    "log_catalog_lag",
] + COMMON_NUMERIC_ENGINEERED

RENEWAL_CATEGORICAL_FEATURES: list[str] = [
    "rating",
    "primary_country",
    "region_hub",
    "maturity_tier",
]

FRONTLINE_NUMERIC_FEATURES: list[str] = [
    "is_movie",
    "duration_minutes",
    "duration_seasons",
] + COMMON_NUMERIC_ENGINEERED

FRONTLINE_CATEGORICAL_FEATURES: list[str] = [
    "type",
    "rating",
    "primary_country",
    "region_hub",
    "maturity_tier",
]

TEXT_FEATURE_COLUMNS: list[str] = [
    "genre_clean",
    "title_clean",
    "director_clean",
]


@dataclass(frozen=True)
class TrackFeatureSpec:
    """Explicit, leak-free feature schema for a predictive analytics track."""

    track_name: str
    target_column: str
    positive_label: str
    negative_label: str
    numeric_features: list[str]
    categorical_features: list[str]
    text_features: list[str]
    excluded_leaky_columns: tuple[str, ...]

    @property
    def all_input_columns(self) -> list[str]:
        return self.numeric_features + self.categorical_features + self.text_features


def load_raw_dataset(dataset_path: Path | str | None = None) -> pd.DataFrame:
    """Load Dataset.csv and verify required Netflix catalog schema."""
    path = Path(dataset_path) if dataset_path is not None else DEFAULT_DATASET_PATH
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")
    df = pd.read_csv(path)
    required = {
        "type",
        "title",
        "director",
        "country",
        "date_added",
        "release_year",
        "rating",
        "duration",
        "listed_in",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    return df


def _parse_duration_numeric(series: pd.Series) -> pd.Series:
    extracted = series.astype(str).str.extract(r"(\d+)")[0]
    return pd.to_numeric(extracted, errors="coerce").fillna(0.0)


def _map_region_hub(country: str) -> str:
    if not country or country == "Not Given":
        return "Unattributed"
    return REGION_HUB_MAP.get(country, "Other International")


def engineer_advanced_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Construct domain-engineered temporal, structural, linguistic, and taxonomy features.

    Strictly removes identifier columns (`show_id`) and derives both predictive
    target columns (`is_multi_season`, `is_frontline_fresh`) alongside non-leaky inputs.
    """
    feat = df.copy()
    for col in ID_COLUMNS:
        if col in feat.columns:
            feat = feat.drop(columns=[col])

    feat["type"] = feat["type"].fillna("Movie").astype(str).str.strip()
    feat["title"] = feat["title"].fillna("").astype(str).str.strip()
    feat["director"] = feat["director"].fillna("Not Given").astype(str).str.strip()
    feat["country"] = feat["country"].fillna("Not Given").astype(str).str.strip()
    feat["rating"] = feat["rating"].fillna("TV-MA").astype(str).str.strip()
    feat["listed_in"] = feat["listed_in"].fillna("Dramas").astype(str).str.strip()
    feat["release_year"] = pd.to_numeric(feat["release_year"], errors="coerce").fillna(2019).astype(int)

    dt = pd.to_datetime(feat["date_added"], errors="coerce")
    fallback_dt = pd.Timestamp("2020-01-01")
    dt = dt.fillna(fallback_dt)

    feat["added_year"] = dt.dt.year.astype(int)
    feat["added_month"] = dt.dt.month.astype(int)
    feat["added_quarter"] = dt.dt.quarter.astype(int)
    feat["is_q4_release"] = feat["added_month"].isin([10, 11, 12]).astype(int)
    feat["is_summer_peak"] = feat["added_month"].isin([6, 7]).astype(int)
    feat["month_sin"] = np.sin(2.0 * np.pi * feat["added_month"] / 12.0)
    feat["month_cos"] = np.cos(2.0 * np.pi * feat["added_month"] / 12.0)

    feat["catalog_lag_years"] = (feat["added_year"] - feat["release_year"]).clip(lower=0).astype(int)
    feat["log_catalog_lag"] = np.log1p(feat["catalog_lag_years"])

    dur_num = _parse_duration_numeric(feat["duration"])
    feat["is_movie"] = (feat["type"] == "Movie").astype(int)
    feat["duration_minutes"] = np.where(feat["is_movie"] == 1, dur_num, 0.0)
    feat["duration_seasons"] = np.where(feat["is_movie"] == 0, dur_num, 0.0)

    feat["has_director"] = (feat["director"].str.lower() != "not given").astype(int)
    feat["has_country"] = (feat["country"].str.lower() != "not given").astype(int)

    feat["director_count"] = np.where(
        feat["has_director"] == 1,
        feat["director"].str.split(",").str.len(),
        0,
    )
    feat["country_count"] = np.where(
        feat["has_country"] == 1,
        feat["country"].str.split(",").str.len(),
        0,
    )
    feat["is_co_production"] = (feat["country_count"] >= 2).astype(int)

    feat["genre_count"] = feat["listed_in"].apply(
        lambda s: len([x for x in str(s).split(",") if x.strip()])
    )
    feat["is_multi_genre"] = (feat["genre_count"] >= 2).astype(int)

    feat["title_char_len"] = feat["title"].str.len().astype(int)
    feat["title_word_count"] = feat["title"].str.split().str.len().astype(int)
    feat["has_subtitle_colon"] = feat["title"].str.contains(r"[:\-–]", regex=True).astype(int)
    feat["has_title_number"] = feat["title"].str.contains(r"\d", regex=True).astype(int)
    feat["is_sequel_or_part"] = (
        feat["title"]
        .str.contains(r"\b(?:part|season|vol|volume|chapter|ii|iii|iv|2|3|4)\b", case=False, regex=True)
        .astype(int)
    )
    feat["is_non_ascii_title"] = feat["title"].apply(lambda s: int(any(ord(ch) > 127 for ch in s)))

    feat["primary_country"] = (
        feat["country"].str.split(",").str[0].str.strip().replace("", "Not Given")
    )
    feat["region_hub"] = feat["primary_country"].apply(_map_region_hub)
    feat["maturity_tier"] = feat["rating"].map(RATING_MATURITY_MAP).fillna("Adults (17+)")
    feat["maturity_score"] = feat["maturity_tier"].map(MATURITY_SCORE_MAP).fillna(4).astype(int)

    feat["genre_clean"] = feat["listed_in"].str.lower().str.strip()
    feat["title_clean"] = feat["title"].str.lower().str.strip()
    feat["director_clean"] = np.where(
        feat["has_director"] == 1,
        feat["director"].str.lower().str.strip(),
        "unknown_director",
    )

    lower_genres = feat["genre_clean"]
    for flag_col, tokens in STRATEGIC_GENRE_PATTERNS.items():
        feat[flag_col] = lower_genres.apply(
            lambda txt, toks=tokens: int(any(tok in [p.strip() for p in txt.split(",")] for tok in toks))
        )

    # Observable predictive targets
    feat["is_multi_season"] = ((feat["is_movie"] == 0) & (feat["duration_seasons"] >= 2)).astype(int)
    feat["is_frontline_fresh"] = (feat["catalog_lag_years"] <= 1).astype(int)
    return feat


def get_track_spec(track_name: str) -> TrackFeatureSpec:
    """Return the explicit leak-free feature contract for the chosen track."""
    if track_name == TRACK_RENEWAL:
        return TrackFeatureSpec(
            track_name=TRACK_RENEWAL,
            target_column="is_multi_season",
            positive_label="Multi-Season Renewed (2+)",
            negative_label="Single-Season / Limited (1)",
            numeric_features=RENEWAL_NUMERIC_FEATURES,
            categorical_features=RENEWAL_CATEGORICAL_FEATURES,
            text_features=TEXT_FEATURE_COLUMNS,
            excluded_leaky_columns=(
                "show_id",
                "duration",
                "duration_minutes",
                "duration_seasons",
                "is_multi_season",
                "is_movie",
                "type",
            ),
        )
    if track_name == TRACK_FRONTLINE:
        return TrackFeatureSpec(
            track_name=TRACK_FRONTLINE,
            target_column="is_frontline_fresh",
            positive_label="Frontline / Fresh (<=1 Yr Lag)",
            negative_label="Back-Catalog Licensing (>1 Yr)",
            numeric_features=FRONTLINE_NUMERIC_FEATURES,
            categorical_features=FRONTLINE_CATEGORICAL_FEATURES,
            text_features=TEXT_FEATURE_COLUMNS,
            excluded_leaky_columns=(
                "show_id",
                "date_added",
                "release_year",
                "added_year",
                "added_month",
                "added_quarter",
                "is_q4_release",
                "is_summer_peak",
                "month_sin",
                "month_cos",
                "catalog_lag_years",
                "log_catalog_lag",
                "is_frontline_fresh",
            ),
        )
    raise ValueError(f"Unknown track '{track_name}'. Expected one of {TRACKS}.")


def prepare_track_dataset(
    df_or_engineered: pd.DataFrame,
    track_name: str,
) -> tuple[pd.DataFrame, np.ndarray, TrackFeatureSpec, pd.DataFrame]:
    """
    Slice and sanitize the engineered dataframe for a predictive track.

    Ensures zero target leakage by restricting `X` strictly to `spec.all_input_columns`.
    """
    engineered = (
        df_or_engineered
        if {"is_multi_season", "is_frontline_fresh", "region_hub"}.issubset(df_or_engineered.columns)
        else engineer_advanced_features(df_or_engineered)
    )
    spec = get_track_spec(track_name)

    if track_name == TRACK_RENEWAL:
        subset = engineered[engineered["type"] == "TV Show"].reset_index(drop=True)
    else:
        subset = engineered.reset_index(drop=True)

    X = subset[spec.all_input_columns].copy()
    y = subset[spec.target_column].to_numpy(dtype=int)
    return X, y, spec, subset


def build_single_record_frame(record: dict[str, Any]) -> pd.DataFrame:
    """Build a 1-row engineered dataframe from interactive pitch/title inputs."""
    raw_row = pd.DataFrame(
        [
            {
                "show_id": "interactive_pitch",
                "type": str(record.get("type", "TV Show")).strip() or "TV Show",
                "title": str(record.get("title", "Untitled Original")).strip() or "Untitled Original",
                "director": str(record.get("director", "Not Given")).strip() or "Not Given",
                "country": str(record.get("country", "United States")).strip() or "United States",
                "date_added": str(record.get("date_added", "9/15/2021")).strip() or "9/15/2021",
                "release_year": int(record.get("release_year", 2021)),
                "rating": str(record.get("rating", "TV-MA")).strip() or "TV-MA",
                "duration": str(record.get("duration", "1 Season")).strip() or "1 Season",
                "listed_in": str(record.get("listed_in", "TV Dramas, International TV Shows")).strip()
                or "TV Dramas",
            }
        ]
    )
    return engineer_advanced_features(raw_row)
