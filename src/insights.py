"""Automated business intelligence & strategic insight generator for Task 6."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.data_prep import TRACK_FRONTLINE, TRACK_RENEWAL


def compute_strategic_breakdowns(engineered: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    """Compute catalog-wide and segment-level KPI tables for BI dashboards and insights."""
    tv_df = engineered[engineered["type"] == "TV Show"]

    # 1. Country breakdown (top countries by total volume, with TV renewal metrics)
    country_rows: list[dict[str, Any]] = []
    for country, grp in engineered.groupby("primary_country"):
        if len(grp) < 40 or country == "Not Given":
            continue
        tv_sub = grp[grp["type"] == "TV Show"]
        country_rows.append(
            {
                "country": str(country),
                "total_titles": int(len(grp)),
                "tv_titles": int(len(tv_sub)),
                "movie_titles": int((grp["type"] == "Movie").sum()),
                "frontline_rate_pct": round(float(grp["is_frontline_fresh"].mean() * 100.0), 1),
                "tv_renewal_rate_pct": (
                    round(float(tv_sub["is_multi_season"].mean() * 100.0), 1)
                    if len(tv_sub) >= 15
                    else None
                ),
            }
        )
    country_rows.sort(key=lambda r: r["total_titles"], reverse=True)

    # 2. Macro region hub breakdown
    region_rows: list[dict[str, Any]] = []
    for hub, grp in engineered.groupby("region_hub"):
        tv_sub = grp[grp["type"] == "TV Show"]
        region_rows.append(
            {
                "region_hub": str(hub),
                "total_titles": int(len(grp)),
                "share_pct": round(float(len(grp) / len(engineered) * 100.0), 1),
                "frontline_rate_pct": round(float(grp["is_frontline_fresh"].mean() * 100.0), 1),
                "tv_titles": int(len(tv_sub)),
                "tv_renewal_rate_pct": (
                    round(float(tv_sub["is_multi_season"].mean() * 100.0), 1)
                    if len(tv_sub) > 0
                    else 0.0
                ),
            }
        )
    region_rows.sort(key=lambda r: r["total_titles"], reverse=True)

    # 3. Audience maturity tier breakdown
    tier_order = ["Kids", "Family (PG)", "Teens (13+)", "Adults (17+)"]
    maturity_rows: list[dict[str, Any]] = []
    for tier in tier_order:
        grp = engineered[engineered["maturity_tier"] == tier]
        if grp.empty:
            continue
        tv_sub = grp[grp["type"] == "TV Show"]
        maturity_rows.append(
            {
                "maturity_tier": tier,
                "total_titles": int(len(grp)),
                "share_pct": round(float(len(grp) / len(engineered) * 100.0), 1),
                "frontline_rate_pct": round(float(grp["is_frontline_fresh"].mean() * 100.0), 1),
                "tv_titles": int(len(tv_sub)),
                "tv_renewal_rate_pct": round(
                    float(tv_sub["is_multi_season"].mean() * 100.0) if len(tv_sub) else 0.0, 1
                ),
            }
        )

    # 4. Individual Genre performance matrix (explode comma-separated genres)
    exploded = engineered[
        ["type", "is_frontline_fresh", "is_multi_season", "listed_in"]
    ].copy()
    exploded["genre"] = exploded["listed_in"].str.split(",")
    exploded = exploded.explode("genre")
    exploded["genre"] = exploded["genre"].astype(str).str.strip()

    genre_rows: list[dict[str, Any]] = []
    for genre, grp in exploded.groupby("genre"):
        if len(grp) < 40:
            continue
        tv_sub = grp[grp["type"] == "TV Show"]
        genre_rows.append(
            {
                "genre": str(genre),
                "titles": int(len(grp)),
                "frontline_rate_pct": round(float(grp["is_frontline_fresh"].mean() * 100.0), 1),
                "tv_titles": int(len(tv_sub)),
                "tv_renewal_rate_pct": (
                    round(float(tv_sub["is_multi_season"].mean() * 100.0), 1)
                    if len(tv_sub) >= 30
                    else None
                ),
            }
        )
    genre_rows.sort(key=lambda r: r["titles"], reverse=True)

    # 5. Annual frontline acquisition shift (2015-2021)
    annual_rows: list[dict[str, Any]] = []
    for yr in range(2015, 2022):
        grp = engineered[engineered["added_year"] == yr]
        if grp.empty:
            continue
        mv = grp[grp["type"] == "Movie"]
        tv = grp[grp["type"] == "TV Show"]
        annual_rows.append(
            {
                "year": int(yr),
                "total_added": int(len(grp)),
                "frontline_all_pct": round(float(grp["is_frontline_fresh"].mean() * 100.0), 1),
                "frontline_movie_pct": round(float(mv["is_frontline_fresh"].mean() * 100.0) if len(mv) else 0.0, 1),
                "frontline_tv_pct": round(float(tv["is_frontline_fresh"].mean() * 100.0) if len(tv) else 0.0, 1),
                "tv_share_pct": round(float(len(tv) / len(grp) * 100.0), 1),
                "tv_renewal_cohort_pct": round(float(tv["is_multi_season"].mean() * 100.0) if len(tv) else 0.0, 1),
            }
        )

    # 6. Genre positioning & director attribution cohorts
    single_genre = engineered[engineered["is_multi_genre"] == 0]
    multi_genre = engineered[engineered["is_multi_genre"] == 1]
    tv_single_g = tv_df[tv_df["is_multi_genre"] == 0]
    tv_multi_g = tv_df[tv_df["is_multi_genre"] == 1]

    cohort_comparison = [
        {
            "cohort": "Focused Single-Genre Positioning",
            "titles": int(len(single_genre)),
            "frontline_rate_pct": round(float(single_genre["is_frontline_fresh"].mean() * 100.0), 1),
            "tv_renewal_rate_pct": round(float(tv_single_g["is_multi_season"].mean() * 100.0), 1),
        },
        {
            "cohort": "Multi-Genre Crossover Positioning",
            "titles": int(len(multi_genre)),
            "frontline_rate_pct": round(float(multi_genre["is_frontline_fresh"].mean() * 100.0), 1),
            "tv_renewal_rate_pct": round(float(tv_multi_g["is_multi_season"].mean() * 100.0), 1),
        },
    ]

    return {
        "by_country_top": country_rows[:18],
        "by_region_hub": region_rows,
        "by_maturity_tier": maturity_rows,
        "by_genre": genre_rows[:24],
        "by_added_year": annual_rows,
        "cohort_comparison": cohort_comparison,
    }


def generate_automated_insights(
    engineered: pd.DataFrame,
    track_summaries: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """
    Programmatically mine statistical & ML-driven business insights from catalog features
    and model benchmarks.
    """
    breakdowns = compute_strategic_breakdowns(engineered)
    tv_df = engineered[engineered["type"] == "TV Show"]
    mv_df = engineered[engineered["type"] == "Movie"]

    overall_tv_renewal = float(tv_df["is_multi_season"].mean() * 100.0)
    overall_frontline = float(engineered["is_frontline_fresh"].mean() * 100.0)
    tv_frontline = float(tv_df["is_frontline_fresh"].mean() * 100.0)
    mv_frontline = float(mv_df["is_frontline_fresh"].mean() * 100.0)

    insights: list[dict[str, Any]] = []

    # Insight 1: Regional Renewal Asymmetry
    tv_countries = [r for r in breakdowns["by_country_top"] if r["tv_renewal_rate_pct"] is not None and r["tv_titles"] >= 50]
    if len(tv_countries) >= 2:
        top_c = max(tv_countries, key=lambda r: float(r["tv_renewal_rate_pct"]))
        low_c = min(tv_countries, key=lambda r: float(r["tv_renewal_rate_pct"]))
        gap_pts = float(top_c["tv_renewal_rate_pct"]) - float(low_c["tv_renewal_rate_pct"])
        insights.append(
            {
                "id": "regional_renewal_asymmetry",
                "priority": "High Impact",
                "category": "Renewal Economics",
                "headline": f"{top_c['country']} TV series renew at {top_c['tv_renewal_rate_pct']:.1f}% vs {low_c['tv_renewal_rate_pct']:.1f}% for {low_c['country']}",
                "metric_badge": f"+{gap_pts:.1f} pp spread",
                "impact_score": round(min(99.0, 60.0 + gap_pts * 0.6), 1),
                "evidence": (
                    f"Across markets with >=50 series, {top_c['country']} ({top_c['tv_titles']} shows) achieves "
                    f"{top_c['tv_renewal_rate_pct']:.1f}% multi-season renewal vs the {overall_tv_renewal:.1f}% TV catalog average, "
                    f"while {low_c['country']} ({low_c['tv_titles']} shows) sits at {low_c['tv_renewal_rate_pct']:.1f}% "
                    "due to single-season limited-run commissioning formats."
                ),
                "recommendation": (
                    f"Budget multi-year franchise reserves toward {top_c['country']} & North American/UK serials, "
                    f"while structuring {low_c['country']} & East Asian acquisitions as high-velocity limited-series slates."
                ),
            }
        )

    # Insight 2: Kids & Youth Maturity Longevity Advantage
    tiers = {r["maturity_tier"]: r for r in breakdowns["by_maturity_tier"]}
    if "Kids" in tiers and "Teens (13+)" in tiers:
        kids_rate = float(tiers["Kids"]["tv_renewal_rate_pct"])
        teens_rate = float(tiers["Teens (13+)"]["tv_renewal_rate_pct"])
        lift_ratio = kids_rate / max(teens_rate, 1.0)
        insights.append(
            {
                "id": "kids_franchise_longevity",
                "priority": "High Impact",
                "category": "Genre & Maturity Mix",
                "headline": f"Kids TV programming achieves {kids_rate:.1f}% multi-season renewal ({lift_ratio:.2f}x Teens TV)",
                "metric_badge": f"{kids_rate:.1f}% Kids renewal",
                "impact_score": round(min(97.0, 65.0 + (kids_rate - teens_rate)), 1),
                "evidence": (
                    f"Kids-rated series ({tiers['Kids']['tv_titles']} shows across TV-Y/TV-Y7/TV-G) renew at "
                    f"{kids_rate:.1f}%, substantially outperforming Teens (13+) at {teens_rate:.1f}% and "
                    f"Adults (17+) at {tiers.get('Adults (17+)', {}).get('tv_renewal_rate_pct', 0.0):.1f}%."
                ),
                "recommendation": (
                    "Prioritize animated & family IP with multi-season episode pipelines to anchor household retention "
                    "and lower subscriber churn."
                ),
            }
        )

    # Insight 3: TV-First Frontline Acquisition Strategy
    frontline_gap = tv_frontline - mv_frontline
    annual = breakdowns["by_added_year"]
    if len(annual) >= 2:
        early = annual[0]
        latest = annual[-1]
        insights.append(
            {
                "id": "tv_frontline_velocity",
                "priority": "Strategic Opportunity",
                "category": "Acquisition Velocity",
                "headline": f"TV Shows lead frontline acquisition at {tv_frontline:.1f}% vs {mv_frontline:.1f}% for Movies",
                "metric_badge": f"+{frontline_gap:.1f} pp TV lead",
                "impact_score": 88.5,
                "evidence": (
                    f"Catalog-wide, {overall_frontline:.1f}% of titles arrive within 1 year of release, led by TV Shows "
                    f"({tv_frontline:.1f}%). Between {early['year']} and {latest['year']}, TV Show share of annual additions "
                    f"expanded from {early['tv_share_pct']:.1f}% to {latest['tv_share_pct']:.1f}%."
                ),
                "recommendation": (
                    "Continue shifting day-and-date original/exclusive commissioning capital toward serialized TV, "
                    "while using Movies selectively for lower-cost back-catalog library depth."
                ),
            }
        )

    # Insight 4: Focused Single-Genre vs Multi-Genre Positioning
    co_rows = {r["cohort"]: r for r in breakdowns["cohort_comparison"]}
    if (
        "Focused Single-Genre Positioning" in co_rows
        and "Multi-Genre Crossover Positioning" in co_rows
    ):
        sg = co_rows["Focused Single-Genre Positioning"]
        mg = co_rows["Multi-Genre Crossover Positioning"]
        sg_ren_diff = float(sg["tv_renewal_rate_pct"]) - float(mg["tv_renewal_rate_pct"])
        sg_fr_diff = float(sg["frontline_rate_pct"]) - float(mg["frontline_rate_pct"])
        insights.append(
            {
                "id": "focused_genre_positioning",
                "priority": "Strategic Opportunity",
                "category": "Regional Strategy",
                "headline": (
                    f"Focused single-genre titles convert at {sg['tv_renewal_rate_pct']:.1f}% TV renewal "
                    f"({sg_ren_diff:+.1f} pp vs multi-genre crossovers)"
                ),
                "metric_badge": f"{sg_ren_diff:+.1f} pp renewal lift",
                "impact_score": 84.0,
                "evidence": (
                    f"Focused single-genre titles ({sg['titles']:,} entries such as pure Stand-Up, Documentaries, "
                    f"and Kids' TV) achieve {sg['tv_renewal_rate_pct']:.1f}% TV renewal and {sg['frontline_rate_pct']:.1f}% "
                    f"frontline freshness ({sg_fr_diff:+.1f} pp over multi-genre library titles at {mg['frontline_rate_pct']:.1f}%)."
                ),
                "recommendation": (
                    "Avoid diluting flagship original series positioning with excessive secondary genre tags; "
                    "anchor marketing around clear single-category identity."
                ),
            }
        )

    # Insight 5: Underserved High-Yield Genre Whitespace
    tv_genres = [g for g in breakdowns["by_genre"] if g["tv_renewal_rate_pct"] is not None]
    if tv_genres:
        med_vol = float(np.median([g["tv_titles"] for g in tv_genres]))
        whitespace = [
            g
            for g in tv_genres
            if g["tv_titles"] <= med_vol and float(g["tv_renewal_rate_pct"]) > overall_tv_renewal + 8.0
        ]
        if whitespace:
            top_ws = max(whitespace, key=lambda g: float(g["tv_renewal_rate_pct"]))
        else:
            top_ws = max(tv_genres, key=lambda g: float(g["tv_renewal_rate_pct"]))
        insights.append(
            {
                "id": "genre_whitespace",
                "priority": "Strategic Opportunity",
                "category": "Genre & Maturity Mix",
                "headline": f"'{top_ws['genre']}' delivers {top_ws['tv_renewal_rate_pct']:.1f}% TV renewal despite moderate volume ({top_ws['tv_titles']} series)",
                "metric_badge": f"{top_ws['tv_renewal_rate_pct']:.1f}% renewal rate",
                "impact_score": 82.0,
                "evidence": (
                    f"Compared against the {overall_tv_renewal:.1f}% TV benchmark, '{top_ws['genre']}' achieves "
                    f"{top_ws['tv_renewal_rate_pct']:.1f}% multi-season renewal and {top_ws['frontline_rate_pct']:.1f}% "
                    f"frontline freshness across {top_ws['titles']:,} catalog entries."
                ),
                "recommendation": (
                    f"Increase greenlight allocation for '{top_ws['genre']}' slate projects where audience "
                    "retention significantly outperforms catalog averages."
                ),
            }
        )

    # Insight 6: Metadata Attribution Gap (Operational Risk)
    missing_dir_tv = float((tv_df["has_director"] == 0).mean() * 100.0)
    missing_dir_mv = float((mv_df["has_director"] == 0).mean() * 100.0)
    missing_country = float((engineered["has_country"] == 0).mean() * 100.0)
    insights.append(
        {
            "id": "metadata_attribution_gap",
            "priority": "Operational Risk",
            "category": "Catalog Operations",
            "headline": f"{missing_dir_tv:.1f}% of TV Shows lack director credits (vs {missing_dir_mv:.1f}% of Movies)",
            "metric_badge": f"{missing_dir_tv:.1f}% TV missing director",
            "impact_score": 76.5,
            "evidence": (
                f"Director metadata is absent on {int((tv_df['has_director'] == 0).sum()):,} of {len(tv_df):,} TV series "
                f"and {int((mv_df['has_director'] == 0).sum()):,} of {len(mv_df):,} Movies, alongside "
                f"{missing_country:.1f}% unattributed primary country records."
            ),
            "recommendation": (
                "Enforce showrunner/creator ingestion schemas at contract onboarding so talent-graph recommendation "
                "and predictive scoring pipelines capture full creative lineage."
            ),
        }
    )

    # Insight 7: ML Model Predictive Lift Summary
    ren_best = track_summaries[TRACK_RENEWAL]["best_model_metrics"]
    fr_best = track_summaries[TRACK_FRONTLINE]["best_model_metrics"]
    insights.append(
        {
            "id": "ml_predictive_intelligence",
            "priority": "High Impact",
            "category": "ML Model Intelligence",
            "headline": (
                f"Leak-free ML models reach {ren_best['roc_auc']:.3f} ROC-AUC on TV Renewal & "
                f"{fr_best['roc_auc']:.3f} on Frontline Strategy"
            ),
            "metric_badge": f"AUC {ren_best['roc_auc']:.3f} / {fr_best['roc_auc']:.3f}",
            "impact_score": 91.0,
            "evidence": (
                f"{ren_best['model_name']} leads Track A ({TRACK_RENEWAL}) with PR-AUC {ren_best['pr_auc']:.3f} "
                f"(vs {track_summaries[TRACK_RENEWAL]['positive_rate']:.3f} base rate), while {fr_best['model_name']} "
                f"leads Track B ({TRACK_FRONTLINE}) with PR-AUC {fr_best['pr_auc']:.3f}."
            ),
            "recommendation": (
                "Integrate pre-greenlight scoring into acquisition committee reviews to prioritize high-probability "
                "multi-season series and calibrate licensing terms for back-catalog titles."
            ),
        }
    )

    insights.sort(key=lambda r: r["impact_score"], reverse=True)

    kpis = {
        "total_titles": int(len(engineered)),
        "movie_count": int(len(mv_df)),
        "tv_count": int(len(tv_df)),
        "tv_renewal_rate_pct": round(overall_tv_renewal, 1),
        "frontline_rate_pct": round(overall_frontline, 1),
        "tv_frontline_rate_pct": round(tv_frontline, 1),
        "movie_frontline_rate_pct": round(mv_frontline, 1),
        "focused_genre_pct": round(float((engineered["is_multi_genre"] == 0).mean() * 100.0), 1),
        "missing_director_pct": round(float((engineered["has_director"] == 0).mean() * 100.0), 1),
        "unique_countries": int(engineered.loc[engineered["has_country"] == 1, "primary_country"].nunique()),
    }

    return {
        "executive_kpis": kpis,
        "insights": insights,
        "breakdowns": breakdowns,
    }


def render_insights_markdown(report: dict[str, Any]) -> str:
    """Render an executive Markdown intelligence briefing from the evaluation report."""
    bi = report["business_intelligence"]
    kpis = bi["executive_kpis"]
    ren_lb = report["tracks"][TRACK_RENEWAL]["leaderboard"][0]
    fr_lb = report["tracks"][TRACK_FRONTLINE]["leaderboard"][0]

    lines = [
        "# Netflix Content Success Analytics Engine — Executive Intelligence Briefing",
        "",
        "## 1. Executive Catalog Snapshot",
        f"- **Catalog Size:** {kpis['total_titles']:,} titles ({kpis['movie_count']:,} Movies, {kpis['tv_count']:,} TV Shows)",
        f"- **TV Show Multi-Season Renewal Rate:** {kpis['tv_renewal_rate_pct']:.1f}%",
        f"- **Frontline Acquisition Rate (<=1 Yr Lag):** {kpis['frontline_rate_pct']:.1f}% "
        f"(TV: {kpis['tv_frontline_rate_pct']:.1f}% vs Movies: {kpis['movie_frontline_rate_pct']:.1f}%)",
        f"- **Focused Single-Genre Titles:** {kpis['focused_genre_pct']:.1f}% across {kpis['unique_countries']} primary markets",
        "",
        "## 2. Winning ML Models (Leak-Free Holdout Evaluation)",
        f"- **{TRACK_RENEWAL}:** `{ren_lb['model_name']}` — ROC-AUC `{ren_lb['roc_auc']:.4f}`, "
        f"PR-AUC `{ren_lb['pr_auc']:.4f}`, F1 `{ren_lb['f1']:.4f}`, Brier `{ren_lb['brier_score']:.4f}`",
        f"- **{TRACK_FRONTLINE}:** `{fr_lb['model_name']}` — ROC-AUC `{fr_lb['roc_auc']:.4f}`, "
        f"PR-AUC `{fr_lb['pr_auc']:.4f}`, F1 `{fr_lb['f1']:.4f}`, Brier `{fr_lb['brier_score']:.4f}`",
        "",
        "## 3. Automated Business Insights & Strategic Recommendations",
        "",
    ]
    for idx, item in enumerate(bi["insights"], start=1):
        lines.extend(
            [
                f"### {idx}. [{item['priority']}] {item['headline']}",
                f"- **Domain:** {item['category']} | **Key Metric:** `{item['metric_badge']}` | **Impact Score:** `{item['impact_score']}/100`",
                f"- **Evidence:** {item['evidence']}",
                f"- **Recommendation:** {item['recommendation']}",
                "",
            ]
        )
    return "\n".join(lines)
