"""Dedicated Streamlit web app: Task 6 - Netflix Content Success Analytics Engine."""

from __future__ import annotations

import html
import json
from pathlib import Path
import sys

import altair as alt
import pandas as pd
import streamlit as st

TASK_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TASK_DIR))

from src.data_prep import (
    DEFAULT_DATASET_PATH,
    RATING_MATURITY_MAP,
    TRACK_FRONTLINE,
    TRACK_RENEWAL,
    TRACKS,
    engineer_advanced_features,
    load_raw_dataset,
)
from src.engine import (
    ARTIFACT_FILENAME,
    ARTIFACTS_DIR,
    INSIGHTS_MD_FILENAME,
    MODEL_COLORS,
    REPORT_FILENAME,
    REPORTS_DIR,
    ContentSuccessEngine,
    run_pipeline,
    train_engine_for_app,
)
from src.insights import render_insights_markdown

st.set_page_config(
    page_title="Netflix Content Success Analytics Engine",
    page_icon="N",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "theme_mode" not in st.session_state:
    st.session_state.theme_mode = "light"


def get_theme_css(mode: str) -> str:
    is_dark = mode == "dark"
    bg = (
        "radial-gradient(circle at 90% 4%, rgba(229, 9, 20, 0.14), transparent 38%), #0A0C12"
        if is_dark
        else "radial-gradient(circle at 90% 4%, rgba(229, 9, 20, 0.08), transparent 38%), #F8FAFC"
    )
    sidebar_bg = "#0F131D" if is_dark else "#FFFFFF"
    card_bg = "#131722" if is_dark else "#FFFFFF"
    hero_bg = (
        "linear-gradient(135deg, rgba(229, 9, 20, 0.16) 0%, rgba(18, 22, 34, 0.96) 58%)"
        if is_dark
        else "linear-gradient(135deg, rgba(229, 9, 20, 0.10) 0%, rgba(255, 255, 255, 0.98) 58%)"
    )
    text_main = "#F3F4F6" if is_dark else "#0F172A"
    text_muted = "#9CA3AF" if is_dark else "#475569"
    border_col = "rgba(255, 255, 255, 0.09)" if is_dark else "rgba(15, 23, 42, 0.10)"
    pill_bg = "rgba(255, 255, 255, 0.06)" if is_dark else "rgba(15, 23, 42, 0.05)"
    shared_bg = "rgba(16, 185, 129, 0.14)" if is_dark else "rgba(16, 185, 129, 0.12)"
    shared_text = "#6EE7B7" if is_dark else "#047857"
    info_bg = "rgba(37, 99, 235, 0.14)" if is_dark else "rgba(37, 99, 235, 0.09)"
    info_text = "#93C5FD" if is_dark else "#1D4ED8"

    button_bg = "#1C2233" if is_dark else "#FFFFFF"
    button_text = "#F3F4F6" if is_dark else "#0F172A"
    input_bg = "#161B28" if is_dark else "#FFFFFF"
    expander_bg = "#131722" if is_dark else "#FFFFFF"

    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');

html, body, [class*="css"] {{
  font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}}

.stApp {{
  background: {bg};
  color: {text_main};
}}

header[data-testid="stHeader"] {{
  background: transparent !important;
  color: {text_main} !important;
}}
header[data-testid="stHeader"] button, header[data-testid="stHeader"] svg,
header[data-testid="stHeader"] span, [data-testid="stIconMaterial"],
[data-testid="stExpandSidebarButton"] span, [data-testid="stExpandSidebarButton"] svg {{
  color: {text_main} !important;
  fill: {text_main} !important;
}}

[data-testid="stSidebar"] {{
  background: {sidebar_bg};
  border-right: 1px solid {border_col};
}}

[data-testid="stSidebar"] *, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp label {{
  color: {text_main};
}}
[data-testid="stSidebar"] code, .stApp code {{
  background-color: {pill_bg} !important;
  color: {text_main} !important;
  padding: 0.12rem 0.38rem !important;
  border-radius: 5px !important;
}}

.stButton > button, .stDownloadButton > button {{
  background-color: {button_bg} !important;
  color: {button_text} !important;
  border: 1px solid {border_col} !important;
  font-weight: 600 !important;
  border-radius: 10px !important;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
  border-color: #E50914 !important;
  color: #E50914 !important;
}}

[data-testid="stTabs"] [role="tab"],
[data-testid="stTabs"] [role="tab"] *,
[data-testid="stTab"],
[data-testid="stTab"] * {{
  color: {text_muted} !important;
  font-weight: 600 !important;
}}
[data-testid="stTabs"] [role="tab"][aria-selected="true"],
[data-testid="stTabs"] [role="tab"][aria-selected="true"] *,
[data-testid="stTab"][aria-selected="true"],
[data-testid="stTab"][aria-selected="true"] * {{
  color: #E50914 !important;
}}

[data-testid="stSelectbox"] [role="group"],
[data-testid="stMultiSelect"] [role="group"],
[data-testid="stSelectbox"] input[role="combobox"],
[data-testid="stMultiSelect"] input[role="combobox"],
[data-baseweb="select"] > div,
[data-baseweb="select"] > div > div,
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input {{
  background-color: {input_bg} !important;
  color: {text_main} !important;
}}
[data-testid="stSelectbox"] [role="group"],
[data-testid="stMultiSelect"] [role="group"],
[data-testid="stTextInput"] > div > div,
[data-testid="stNumberInput"] > div > div {{
  border: 1px solid {border_col} !important;
  border-radius: 10px !important;
}}
[data-testid="stSelectbox"] [role="group"] *,
[data-testid="stMultiSelect"] [role="group"] * {{
  color: {text_main} !important;
}}
[data-testid="stSelectbox"] svg,
[data-testid="stMultiSelect"] svg {{
  fill: {text_muted} !important;
  color: {text_muted} !important;
}}

[data-testid="stExpander"] {{
  background-color: {expander_bg} !important;
  border: 1px solid {border_col} !important;
  border-radius: 12px !important;
}}
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * {{
  color: {text_main} !important;
}}

.hero-banner {{
  background: {hero_bg};
  border: 1px solid {border_col};
  border-radius: 16px;
  padding: 1.25rem 1.5rem;
  margin-bottom: 1.15rem;
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 1rem;
}}
.hero-left {{ display: flex; align-items: center; gap: 1rem; }}
.hero-icon {{
  width: 44px; height: 44px; border-radius: 12px;
  background: linear-gradient(135deg, #E50914, #9B060D);
  display: flex; align-items: center; justify-content: center;
  box-shadow: 0 8px 24px rgba(229, 9, 20, 0.35);
  flex-shrink: 0;
}}
.hero-title {{ font-size: 1.45rem; font-weight: 800; letter-spacing: -0.02em; margin: 0; color: {text_main}; }}
.hero-sub {{ font-size: 0.86rem; color: {text_muted}; margin: 0.15rem 0 0 0; }}
.hero-pills {{ display: flex; flex-wrap: wrap; gap: 0.5rem; }}
.hero-pill {{
  background: {pill_bg};
  border: 1px solid {border_col};
  border-radius: 999px;
  padding: 0.32rem 0.78rem;
  font-size: 0.76rem;
  font-weight: 600;
  color: {text_main};
  font-family: 'JetBrains Mono', monospace;
}}
.hero-pill-safe {{
  background: {shared_bg};
  border-color: rgba(16, 185, 129, 0.38);
  color: {shared_text};
}}

.eval-kpi-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
  gap: 0.9rem;
  margin-bottom: 1.25rem;
}}
.eval-kpi {{
  background: {card_bg};
  border: 1px solid {border_col};
  border-radius: 12px;
  padding: 1rem 1.15rem;
}}
.eval-kpi-label {{ font-size: 0.74rem; color: {text_muted}; text-transform: uppercase; letter-spacing: 0.05em; }}
.eval-kpi-val {{ font-family: 'JetBrains Mono', monospace; font-size: 1.42rem; font-weight: 700; color: {text_main}; margin-top: 0.25rem; }}
.eval-kpi-note {{ font-size: 0.75rem; color: {shared_text}; margin-top: 0.22rem; }}

.pred-card {{
  background: {card_bg};
  border: 1px solid {border_col};
  border-radius: 16px;
  padding: 1.3rem 1.5rem;
  margin-bottom: 1rem;
}}
.pred-badge {{
  display: inline-block;
  padding: 0.25rem 0.75rem;
  border-radius: 999px;
  font-size: 0.75rem;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  font-family: 'JetBrains Mono', monospace;
}}
.pred-main {{
  font-size: 1.75rem;
  font-weight: 800;
  color: {text_main};
  margin: 0.45rem 0 0.2rem 0;
  letter-spacing: -0.02em;
}}
.pred-sub {{
  font-size: 0.88rem;
  color: {text_muted};
  margin-bottom: 0.85rem;
}}

.prob-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
  gap: 0.75rem;
  margin-top: 0.5rem;
}}
.prob-tile {{
  background: {pill_bg};
  border: 1px solid {border_col};
  border-radius: 10px;
  padding: 0.7rem 0.85rem;
}}
.prob-tile-label {{ font-size: 0.75rem; font-weight: 700; color: {text_muted}; }}
.prob-tile-val {{ font-family: 'JetBrains Mono', monospace; font-size: 1.15rem; font-weight: 700; color: {text_main}; margin-top: 0.2rem; }}
.prob-bar-bg {{
  background: {border_col};
  height: 7px;
  border-radius: 999px;
  overflow: hidden;
  margin-top: 0.45rem;
}}

.insight-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
  gap: 0.95rem;
  margin-bottom: 1.25rem;
}}
.insight-card {{
  background: {card_bg};
  border: 1px solid {border_col};
  border-radius: 14px;
  padding: 1.05rem 1.2rem;
}}
.insight-head {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 0.5rem;
  margin-bottom: 0.45rem;
}}
.insight-tag {{
  font-size: 0.71rem;
  font-weight: 700;
  padding: 0.2rem 0.6rem;
  border-radius: 999px;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  font-family: 'JetBrains Mono', monospace;
}}
.insight-metric {{
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.75rem;
  font-weight: 700;
  color: {text_main};
  background: {pill_bg};
  padding: 0.2rem 0.55rem;
  border-radius: 999px;
}}
.insight-title {{ font-size: 0.98rem; font-weight: 800; color: {text_main}; margin-bottom: 0.4rem; line-height: 1.35; }}
.insight-body {{ font-size: 0.82rem; color: {text_muted}; line-height: 1.48; margin-bottom: 0.5rem; }}
.insight-rec {{ font-size: 0.81rem; color: {text_main}; line-height: 1.45; border-left: 3px solid #E50914; padding-left: 0.6rem; }}

.info-banner {{
  background: {info_bg};
  border: 1px solid rgba(37, 99, 235, 0.32);
  border-radius: 12px;
  padding: 0.9rem 1.1rem;
  color: {info_text};
  font-size: 0.86rem;
  margin-bottom: 1rem;
}}
</style>
"""


@st.cache_resource
def get_engine() -> ContentSuccessEngine:
    artifact_file = ARTIFACTS_DIR / ARTIFACT_FILENAME
    if artifact_file.exists():
        try:
            return ContentSuccessEngine.load(ARTIFACTS_DIR)
        except Exception:
            pass
    return train_engine_for_app()


@st.cache_data
def get_report() -> dict:
    report_file = REPORTS_DIR / REPORT_FILENAME
    if not report_file.exists():
        return run_pipeline()
    return json.loads(report_file.read_text(encoding="utf-8"))


@st.cache_data
def get_dataset() -> pd.DataFrame:
    return load_raw_dataset(DEFAULT_DATASET_PATH)


engine = get_engine()
report = get_report()
raw_df = get_dataset()

summary = report["dataset_summary"]
bi = report["business_intelligence"]
kpis = bi["executive_kpis"]
ren_best_row = report["tracks"][TRACK_RENEWAL]["leaderboard"][0]
fr_best_row = report["tracks"][TRACK_FRONTLINE]["leaderboard"][0]

st.markdown(get_theme_css(st.session_state.theme_mode), unsafe_allow_html=True)

_, theme_col = st.columns([8, 1.4])
with theme_col:
    next_label = "Light Mode" if st.session_state.theme_mode == "dark" else "Dark Mode"
    if st.button(next_label, width="stretch", key="theme_toggle_btn"):
        st.session_state.theme_mode = "light" if st.session_state.theme_mode == "dark" else "dark"
        st.rerun()

st.html(
    f'<div class="hero-banner">'
    f'<div class="hero-left">'
    f'<div class="hero-icon" aria-hidden="true">'
    f'<span style="color:#FFFFFF;font-weight:900;font-size:1.15rem;">N</span></div>'
    f'<div><h1 class="hero-title">Netflix Content Success Analytics Engine</h1>'
    f'<p class="hero-sub">Advanced Feature Engineering &middot; Multi-Model Benchmarking &middot; Automated Business Intelligence</p></div></div>'
    f'<div class="hero-pills">'
    f'<span class="hero-pill">Titles: {summary["total_rows"]:,}</span>'
    f'<span class="hero-pill">Renewal AUC: {ren_best_row["roc_auc"]:.3f}</span>'
    f'<span class="hero-pill">Frontline AUC: {fr_best_row["roc_auc"]:.3f}</span>'
    f'<span class="hero-pill">Insights: {len(bi["insights"])}</span>'
    f'<span class="hero-pill hero-pill-safe">End-to-End MLOps</span>'
    f'</div></div>'
)

with st.sidebar:
    st.markdown("### Engine Controls")
    selected_track = st.selectbox(
        "Analytics Evaluation Track",
        options=list(TRACKS),
        index=0,
        key="sidebar_track",
        help="Switch between TV Show Multi-Season Renewal and Catalog-Wide Frontline Acquisition Strategy.",
    )
    track_report = report["tracks"][selected_track]
    track_lb = track_report["leaderboard"]
    track_model_names = [r["model_name"] for r in track_lb]

    selected_model_choice = st.selectbox(
        "Predictive Model",
        options=["Auto (Best Holdout Model)"] + track_model_names,
        index=0,
        key="sidebar_model",
        help="Use the top-ranked holdout model or compare another benchmarked model.",
    )
    active_model_name = (
        track_report["best_model_name"]
        if selected_model_choice == "Auto (Best Holdout Model)"
        else selected_model_choice
    )
    active_model_row = next(r for r in track_lb if r["model_name"] == active_model_name)

    st.divider()
    st.markdown("### Catalog Slice Filters")
    catalog_type_filter = st.selectbox(
        "Content Format Filter",
        options=["All", "Movie", "TV Show"],
        index=0,
        key="sidebar_type_filter",
    )
    hub_options = ["All Hubs"] + sorted(engine.catalog_scored["region_hub"].unique().tolist())
    catalog_hub_filter = st.selectbox(
        "Macro Regional Hub",
        options=hub_options,
        index=0,
        key="sidebar_hub_filter",
    )

    st.divider()
    st.markdown("### Active Track Summary")
    st.markdown(
        f"- **Track:** `{selected_track}`\n"
        f"- **Samples:** `{track_report['n_samples']:,}` (pos `{track_report['positive_rate'] * 100:.1f}%`)\n"
        f"- **Active Model:** `{active_model_name}`\n"
        f"- **Holdout ROC-AUC:** `{active_model_row['roc_auc']:.4f}`\n"
        f"- **Holdout PR-AUC:** `{active_model_row['pr_auc']:.4f}`\n"
        f"- **5-Fold CV ROC-AUC:** `{active_model_row['cv_roc_auc_mean']:.4f}`"
    )

is_dark = st.session_state.theme_mode == "dark"
chart_text = "#E5E7EB" if is_dark else "#1E293B"
grid_col = "rgba(255,255,255,0.08)" if is_dark else "rgba(15,23,42,0.08)"

tab_sim, tab_insights, tab_models, tab_features = st.tabs(
    [
        "Pitch Success Simulator & Catalog",
        "Automated Business Insights",
        "Model Comparison & Calibration",
        "Feature Engineering & Drivers",
    ]
)

with tab_sim:
    st.subheader("Interactive Content Pitch & Acquisition Scorer")
    st.caption(
        "Load a real Netflix title or configure a hypothetical greenlight pitch to predict "
        "Frontline Acquisition viability, TV Multi-Season Renewal probability, and Composite Strategic Score (0–100)."
    )

    sample_titles = sorted(raw_df["title"].unique().tolist())
    preset_col, btn_col = st.columns([3.2, 1.0], gap="medium", vertical_alignment="bottom")
    with preset_col:
        default_title = "Stranger Things" if "Stranger Things" in sample_titles else sample_titles[0]
        chosen_preset = st.selectbox(
            "Load attributes from an existing Dataset.csv title",
            options=sample_titles,
            index=sample_titles.index(default_title),
            key="pitch_preset_select",
        )
    with btn_col:
        if st.button("Load Title Metadata", width="stretch", key="load_preset_btn"):
            row = raw_df[raw_df["title"] == chosen_preset].iloc[0]
            st.session_state["t6_title"] = str(row["title"])
            st.session_state["t6_type"] = str(row["type"])
            st.session_state["t6_duration"] = str(row["duration"])
            st.session_state["t6_rating"] = str(row["rating"])
            st.session_state["t6_country"] = str(row["country"])
            st.session_state["t6_director"] = str(row["director"])
            st.session_state["t6_release_year"] = int(row["release_year"])
            st.session_state["t6_listed_in"] = str(row["listed_in"])

    c1, c2, c3, c4 = st.columns(4, gap="medium")
    with c1:
        in_title = st.text_input(
            "Content Title",
            value=st.session_state.get("t6_title", "Stranger Things"),
            key="in_title",
        )
        type_opts = ["Movie", "TV Show"]
        cur_type = st.session_state.get("t6_type", "TV Show")
        in_type = st.selectbox(
            "Content Type",
            options=type_opts,
            index=type_opts.index(cur_type) if cur_type in type_opts else 1,
            key="in_type",
        )
    with c2:
        in_duration = st.text_input(
            "Duration (e.g. '105 min' or '1 Season')",
            value=st.session_state.get("t6_duration", "4 Seasons"),
            key="in_duration",
        )
        rating_opts = sorted(RATING_MATURITY_MAP.keys())
        cur_rating = st.session_state.get("t6_rating", "TV-14")
        in_rating = st.selectbox(
            "Audience Rating",
            options=rating_opts,
            index=rating_opts.index(cur_rating) if cur_rating in rating_opts else 0,
            key="in_rating",
        )
    with c3:
        in_country = st.text_input(
            "Primary Production Country",
            value=st.session_state.get("t6_country", "United States"),
            key="in_country",
        )
        in_director = st.text_input(
            "Director / Creator",
            value=st.session_state.get("t6_director", "Not Given"),
            key="in_director",
        )
    with c4:
        in_release_year = st.number_input(
            "Release Year",
            min_value=1925,
            max_value=2025,
            value=int(st.session_state.get("t6_release_year", 2019)),
            step=1,
            key="in_release_year",
        )
        in_listed_in = st.text_input(
            "Genres / Categories (comma-separated)",
            value=st.session_state.get("t6_listed_in", "TV Horror, TV Mysteries, TV Sci-Fi & Fantasy"),
            key="in_listed_in",
        )

    pitch_record = {
        "title": in_title,
        "type": in_type,
        "duration": in_duration,
        "rating": in_rating,
        "country": in_country,
        "director": in_director,
        "release_year": in_release_year,
        "listed_in": in_listed_in,
    }
    scored = engine.score_pitch(pitch_record)

    t_color = scored["tier_color"]
    fr_pct = scored["frontline_probability"] * 100.0
    ren_pct = scored["renewal_probability"] * 100.0
    comp_score = scored["composite_success_score"]
    ren_label = (
        "TV Multi-Season Renewal Probability"
        if in_type == "TV Show"
        else "Counterfactual Series Renewal Viability (if TV)"
    )

    levers_html = "".join(
        f"<li style='margin-bottom:0.25rem;'>{html.escape(lv)}</li>"
        for lv in scored["optimization_levers"]
    )
    st.html(
        f'<div class="pred-card">'
        f'<span class="pred-badge" style="color:{t_color};background:{t_color}22;border:1px solid {t_color}55;">'
        f'{html.escape(scored["strategic_tier"])} &middot; {html.escape(scored["region_hub"])}</span>'
        f'<div class="pred-main">Strategic Success Score: {comp_score:.1f} / 100 '
        f'<span style="font-size:1rem;font-weight:600;opacity:0.75;">({scored["catalog_percentile"]:.0f}th percentile)</span></div>'
        f'<div class="pred-sub">Scored for <strong>{html.escape(scored["title"])}</strong> '
        f'({html.escape(scored["type"])} &middot; {html.escape(scored["maturity_tier"])})</div>'
        f'<div class="prob-grid">'
        f'<div class="prob-tile"><div class="prob-tile-label">Frontline Acquisition Prob ({html.escape(scored["frontline_model"])})</div>'
        f'<div class="prob-tile-val">{fr_pct:.1f}%</div>'
        f'<div class="prob-bar-bg"><div style="width:{fr_pct:.1f}%;background:#2563EB;height:100%;"></div></div></div>'
        f'<div class="prob-tile"><div class="prob-tile-label">{ren_label} ({html.escape(scored["renewal_model"])})</div>'
        f'<div class="prob-tile-val">{ren_pct:.1f}%</div>'
        f'<div class="prob-bar-bg"><div style="width:{ren_pct:.1f}%;background:#E50914;height:100%;"></div></div></div>'
        f'<div class="prob-tile"><div class="prob-tile-label">Catalog Percentile Rank</div>'
        f'<div class="prob-tile-val">Top {max(1.0, 100.0 - scored["catalog_percentile"]):.1f}%</div>'
        f'<div class="prob-bar-bg"><div style="width:{scored["catalog_percentile"]:.1f}%;background:{t_color};height:100%;"></div></div></div>'
        f'</div>'
        f'<div style="margin-top:0.85rem;font-size:0.83rem;"><strong>Automated Pitch Optimization Levers:</strong>'
        f'<ul style="margin:0.3rem 0 0 1.1rem;padding:0;">{levers_html}</ul></div>'
        f'</div>'
    )

    p_col1, p_col2 = st.columns([1.4, 1.0], gap="large")
    with p_col1:
        with st.expander("Closest Strategic Peers in Catalog", expanded=True):
            peers_df = pd.DataFrame(scored["similar_catalog_peers"])
            st.dataframe(
                peers_df,
                width="stretch",
                hide_index=True,
                alt=f"Top 5 catalog peers matching {scored['title']} by score and regional hub",
            )
    with p_col2:
        with st.expander("Engineered Feature Snapshot (show_id Excluded)", expanded=False):
            st.json(scored["engineered_snapshot"])

    st.divider()
    st.subheader("Scored Catalog Explorer (All 8,790 Titles)")
    cat_df = engine.catalog_scored.copy()
    if catalog_type_filter != "All":
        cat_df = cat_df[cat_df["type"] == catalog_type_filter]
    if catalog_hub_filter != "All Hubs":
        cat_df = cat_df[cat_df["region_hub"] == catalog_hub_filter]

    search_q = st.text_input(
        "Filter catalog by title, country, or genre",
        value="",
        key="catalog_search_input",
    ).strip()
    if search_q:
        mask = (
            cat_df["title"].str.contains(search_q, case=False, na=False)
            | cat_df["primary_country"].str.contains(search_q, case=False, na=False)
            | cat_df["listed_in"].str.contains(search_q, case=False, na=False)
        )
        cat_df = cat_df[mask]

    cat_df = cat_df.sort_values("composite_success_score", ascending=False)
    st.caption(f"Displaying top 250 of **{len(cat_df):,}** matching titles sorted by Composite Strategic Score.")
    display_cols = [
        "title",
        "type",
        "primary_country",
        "region_hub",
        "maturity_tier",
        "duration",
        "listed_in",
        "frontline_prob",
        "renewal_prob",
        "composite_success_score",
    ]
    st.dataframe(
        cat_df[display_cols].head(250),
        width="stretch",
        hide_index=True,
        alt="Catalog explorer ranked by ML predicted Composite Strategic Success Score",
    )
    st.download_button(
        label="Download Scored Catalog Slice (CSV)",
        data=cat_df[display_cols].to_csv(index=False),
        file_name="task6_scored_catalog.csv",
        mime="text/csv",
        key="download_catalog_csv",
    )

with tab_insights:
    st.html(
        f'<div class="eval-kpi-grid">'
        f'<div class="eval-kpi"><div class="eval-kpi-label">Catalog Evaluated</div>'
        f'<div class="eval-kpi-val">{kpis["total_titles"]:,}</div>'
        f'<div class="eval-kpi-note">{kpis["movie_count"]:,} Movies &middot; {kpis["tv_count"]:,} TV Shows</div></div>'
        f'<div class="eval-kpi"><div class="eval-kpi-label">TV Multi-Season Renewal</div>'
        f'<div class="eval-kpi-val">{kpis["tv_renewal_rate_pct"]:.1f}%</div>'
        f'<div class="eval-kpi-note">Series reaching 2+ seasons</div></div>'
        f'<div class="eval-kpi"><div class="eval-kpi-label">Frontline Acquisition (&le;1 Yr)</div>'
        f'<div class="eval-kpi-val">{kpis["frontline_rate_pct"]:.1f}%</div>'
        f'<div class="eval-kpi-note">TV {kpis["tv_frontline_rate_pct"]:.1f}% vs Movies {kpis["movie_frontline_rate_pct"]:.1f}%</div></div>'
        f'<div class="eval-kpi"><div class="eval-kpi-label">Focused Single-Genre Share</div>'
        f'<div class="eval-kpi-val">{kpis["focused_genre_pct"]:.1f}%</div>'
        f'<div class="eval-kpi-note">Across {kpis["unique_countries"]} primary countries</div></div>'
        f'</div>'
    )

    st.subheader("Step 4: Automated Business Intelligence & Strategic Recommendations")
    st.caption("Programmatically generated from catalog patterns, regional/maturity asymmetries, and out-of-sample ML models.")

    prio_colors = {
        "High Impact": ("#E50914", "rgba(229, 9, 20, 0.14)"),
        "Strategic Opportunity": ("#10B981", "rgba(16, 185, 129, 0.14)"),
        "Operational Risk": ("#F59E0B", "rgba(245, 158, 11, 0.15)"),
    }
    cards_html = []
    for item in bi["insights"]:
        fg, bg_p = prio_colors.get(item["priority"], ("#2563EB", "rgba(37, 99, 235, 0.14)"))
        cards_html.append(
            f'<div class="insight-card">'
            f'<div class="insight-head">'
            f'<span class="insight-tag" style="color:{fg};background:{bg_p};">{html.escape(item["priority"])} &middot; {html.escape(item["category"])}</span>'
            f'<span class="insight-metric">{html.escape(item["metric_badge"])}</span>'
            f'</div>'
            f'<div class="insight-title">{html.escape(item["headline"])}</div>'
            f'<div class="insight-body">{html.escape(item["evidence"])}</div>'
            f'<div class="insight-rec"><strong>Action:</strong> {html.escape(item["recommendation"])}</div>'
            f'</div>'
        )
    st.html(f'<div class="insight-grid">{"".join(cards_html)}</div>')

    bd = bi["breakdowns"]
    b1, b2 = st.columns(2, gap="large")
    with b1:
        st.markdown("**TV Multi-Season Renewal Rate by Major Country**")
        c_tv_df = pd.DataFrame(
            [r for r in bd["by_country_top"] if r["tv_renewal_rate_pct"] is not None and r["tv_titles"] >= 35]
        )
        c_chart = (
            alt.Chart(c_tv_df)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color="#E50914")
            .encode(
                y=alt.Y("country:N", sort="-x", title=""),
                x=alt.X("tv_renewal_rate_pct:Q", title="TV Multi-Season Renewal Rate (%)"),
                tooltip=["country", "tv_titles", "tv_renewal_rate_pct", "frontline_rate_pct"],
            )
            .properties(height=320)
            .configure(background="transparent")
            .configure_axis(labelColor=chart_text, titleColor=chart_text, gridColor=grid_col)
        )
        st.altair_chart(
            c_chart,
            width="stretch",
            alt="TV Show multi-season renewal rate by production country, highest in Canada and United States",
        )

    with b2:
        st.markdown("**Success & Frontline Velocity by Audience Maturity Tier**")
        mat_df = pd.DataFrame(bd["by_maturity_tier"]).melt(
            id_vars=["maturity_tier", "total_titles"],
            value_vars=["tv_renewal_rate_pct", "frontline_rate_pct"],
            var_name="Metric",
            value_name="Rate (%)",
        )
        mat_df["Metric"] = mat_df["Metric"].replace(
            {"tv_renewal_rate_pct": "TV Renewal Rate (%)", "frontline_rate_pct": "Frontline <=1Yr (%)"}
        )
        mat_chart = (
            alt.Chart(mat_df)
            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("maturity_tier:N", sort=["Kids", "Family (PG)", "Teens (13+)", "Adults (17+)"], title="Maturity Tier"),
                y=alt.Y("Rate (%):Q", title="Percentage (%)"),
                xOffset="Metric:N",
                color=alt.Color(
                    "Metric:N",
                    scale=alt.Scale(
                        domain=["TV Renewal Rate (%)", "Frontline <=1Yr (%)"],
                        range=["#E50914", "#2563EB"],
                    ),
                ),
                tooltip=["maturity_tier", "Metric", "Rate (%)", "total_titles"],
            )
            .properties(height=320)
            .configure(background="transparent")
            .configure_axis(labelColor=chart_text, titleColor=chart_text, gridColor=grid_col)
            .configure_legend(labelColor=chart_text, titleColor=chart_text)
        )
        st.altair_chart(
            mat_chart,
            width="stretch",
            alt="TV renewal and frontline acquisition rates across Kids, Family, Teens, and Adults maturity tiers",
        )

    b3, b4 = st.columns(2, gap="large")
    with b3:
        st.markdown("**Annual Frontline Acquisition Shift (2015–2021)**")
        ann_df = pd.DataFrame(bd["by_added_year"]).melt(
            id_vars=["year"],
            value_vars=["frontline_tv_pct", "frontline_movie_pct", "tv_share_pct"],
            var_name="Series",
            value_name="Percentage",
        )
        ann_df["Series"] = ann_df["Series"].replace(
            {
                "frontline_tv_pct": "TV Show Frontline %",
                "frontline_movie_pct": "Movie Frontline %",
                "tv_share_pct": "TV Share of Additions %",
            }
        )
        ann_chart = (
            alt.Chart(ann_df)
            .mark_line(point=True, strokeWidth=2.5)
            .encode(
                x=alt.X("year:O", title="Year Added"),
                y=alt.Y("Percentage:Q", title="Percentage (%)"),
                color=alt.Color(
                    "Series:N",
                    scale=alt.Scale(
                        domain=["TV Show Frontline %", "Movie Frontline %", "TV Share of Additions %"],
                        range=["#E50914", "#2563EB", "#10B981"],
                    ),
                ),
                tooltip=["year:O", "Series:N", "Percentage:Q"],
            )
            .properties(height=290)
            .configure(background="transparent")
            .configure_axis(labelColor=chart_text, titleColor=chart_text, gridColor=grid_col)
            .configure_legend(labelColor=chart_text, titleColor=chart_text)
        )
        st.altair_chart(
            ann_chart,
            width="stretch",
            alt="Annual frontline acquisition percentages for TV Shows and Movies from 2015 to 2021",
        )

    with b4:
        st.markdown("**Top Genre Opportunity Matrix (Volume vs Frontline Share)**")
        gen_df = pd.DataFrame(bd["by_genre"][:16])
        gen_chart = (
            alt.Chart(gen_df)
            .mark_circle(size=110, opacity=0.82)
            .encode(
                x=alt.X("titles:Q", title="Catalog Title Count"),
                y=alt.Y("frontline_rate_pct:Q", title="Frontline <=1Yr Share (%)"),
                color=alt.Color("frontline_rate_pct:Q", scale=alt.Scale(scheme="redblue"), legend=None),
                tooltip=["genre", "titles", "frontline_rate_pct", "tv_titles", "tv_renewal_rate_pct"],
            )
            .properties(height=290)
            .interactive()
            .configure(background="transparent")
            .configure_axis(labelColor=chart_text, titleColor=chart_text, gridColor=grid_col)
        )
        st.altair_chart(
            gen_chart,
            width="stretch",
            alt="Scatter plot of genre catalog volume versus frontline acquisition percentage",
        )

    st.download_button(
        label="Download Executive Intelligence Briefing (Markdown)",
        data=render_insights_markdown(report),
        file_name=INSIGHTS_MD_FILENAME,
        mime="text/markdown",
        key="download_insights_md",
    )

    bi_png = REPORTS_DIR / "automated_business_insights.png"
    if bi_png.exists():
        st.image(
            str(bi_png),
            caption="Saved Automated Business Intelligence Visual Report",
            width="stretch",
            alt="Four-panel business intelligence visual summary covering country renewals, maturity tiers, genres, and annual trends",
        )

with tab_models:
    st.html(
        f'<div class="eval-kpi-grid">'
        f'<div class="eval-kpi"><div class="eval-kpi-label">Winning Model ({html.escape(selected_track)})</div>'
        f'<div class="eval-kpi-val" style="font-size:1.15rem;">{html.escape(track_report["best_model_name"])}</div>'
        f'<div class="eval-kpi-note">Tuned &amp; ranked by Holdout ROC-AUC</div></div>'
        f'<div class="eval-kpi"><div class="eval-kpi-label">Holdout ROC-AUC / PR-AUC</div>'
        f'<div class="eval-kpi-val">{active_model_row["roc_auc"]:.3f} / {active_model_row["pr_auc"]:.3f}</div>'
        f'<div class="eval-kpi-note">Base positive rate: {track_report["positive_rate"] * 100:.1f}%</div></div>'
        f'<div class="eval-kpi"><div class="eval-kpi-label">Holdout F1 / Accuracy</div>'
        f'<div class="eval-kpi-val">{active_model_row["f1"]:.3f} / {active_model_row["accuracy"]:.3f}</div>'
        f'<div class="eval-kpi-note">Optimal threshold: {active_model_row["optimal_threshold"]:.2f}</div></div>'
        f'<div class="eval-kpi"><div class="eval-kpi-label">Brier Score / 5-Fold CV AUC</div>'
        f'<div class="eval-kpi-val">{active_model_row["brier_score"]:.3f} / {active_model_row["cv_roc_auc_mean"]:.3f}</div>'
        f'<div class="eval-kpi-note">Lower Brier = better probability calibration</div></div>'
        f'</div>'
    )

    st.subheader(f"Step 3: 5-Model Performance Benchmark — {selected_track}")
    lb_df = pd.DataFrame(track_lb)
    m1, m2 = st.columns(2, gap="large")
    with m1:
        lb_long = lb_df.melt(
            id_vars=["model_name"],
            value_vars=["roc_auc", "pr_auc", "f1"],
            var_name="Metric",
            value_name="Score",
        )
        lb_long["Metric"] = lb_long["Metric"].replace(
            {"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "f1": "F1-Score"}
        )
        comp_chart = (
            alt.Chart(lb_long)
            .mark_bar(cornerRadiusTopRight=3, cornerRadiusBottomRight=3)
            .encode(
                y=alt.Y("model_name:N", sort=track_model_names, title=""),
                x=alt.X("Score:Q", scale=alt.Scale(domain=[0.4, 0.9]), title="Holdout Score"),
                yOffset="Metric:N",
                color=alt.Color(
                    "Metric:N",
                    scale=alt.Scale(
                        domain=["ROC-AUC", "PR-AUC", "F1-Score"],
                        range=["#E50914", "#2563EB", "#10B981"],
                    ),
                ),
                tooltip=["model_name", "Metric", alt.Tooltip("Score:Q", format=".4f")],
            )
            .properties(height=320)
            .configure(background="transparent")
            .configure_axis(labelColor=chart_text, titleColor=chart_text, gridColor=grid_col)
            .configure_legend(labelColor=chart_text, titleColor=chart_text)
        )
        st.altair_chart(
            comp_chart,
            width="stretch",
            alt=f"Holdout ROC-AUC, PR-AUC, and F1 comparison across 5 models for {selected_track}",
        )

    with m2:
        roc_rows = []
        for m_name in track_model_names:
            c = track_report["roc_curves"][m_name]
            for fpr_v, tpr_v in zip(c["fpr"], c["tpr"]):
                roc_rows.append({"Model": m_name, "FPR": fpr_v, "TPR": tpr_v})
        roc_df = pd.DataFrame(roc_rows)
        roc_chart = (
            alt.Chart(roc_df)
            .mark_line(strokeWidth=2.3)
            .encode(
                x=alt.X("FPR:Q", title="False Positive Rate"),
                y=alt.Y("TPR:Q", title="True Positive Rate"),
                color=alt.Color(
                    "Model:N",
                    scale=alt.Scale(
                        domain=track_model_names,
                        range=[MODEL_COLORS.get(m, "#64748B") for m in track_model_names],
                    ),
                ),
                tooltip=["Model", alt.Tooltip("FPR:Q", format=".3f"), alt.Tooltip("TPR:Q", format=".3f")],
            )
            .properties(height=320)
            .configure(background="transparent")
            .configure_axis(labelColor=chart_text, titleColor=chart_text, gridColor=grid_col)
            .configure_legend(labelColor=chart_text, titleColor=chart_text)
        )
        st.altair_chart(
            roc_chart,
            width="stretch",
            alt=f"Holdout ROC curves comparing all 5 models for {selected_track}",
        )

    st.dataframe(
        lb_df,
        width="stretch",
        hide_index=True,
        alt=f"Complete holdout and 5-fold cross-validation metrics table for {selected_track}",
    )

    tuning = track_report["tuning_summary"]
    with st.expander("HistGradientBoosting Hyperparameter Tuning Results (RandomizedSearchCV)", expanded=False):
        st.json(tuning)

    st.divider()
    st.subheader("Saved Model Comparison & Calibration Reports")
    r1, r2 = st.columns(2, gap="medium")
    with r1:
        mc_png = REPORTS_DIR / "model_comparison.png"
        if mc_png.exists():
            st.image(
                str(mc_png),
                caption="Holdout ROC-AUC vs PR-AUC & ROC Curves Across Both Tracks",
                width="stretch",
                alt="Benchmark bar charts and ROC curves across both predictive tracks",
            )
    with r2:
        cal_png = REPORTS_DIR / "calibration_and_score_distribution.png"
        if cal_png.exists():
            st.image(
                str(cal_png),
                caption="Probability Calibration Reliability & Strategic Score Distribution",
                width="stretch",
                alt="Calibration reliability curve and Movie versus TV Show strategic score histogram",
            )

    st.download_button(
        label="Download Complete Evaluation Report (JSON)",
        data=json.dumps(report, indent=2),
        file_name="task6_evaluation_report.json",
        mime="application/json",
        key="download_eval_json",
    )

with tab_features:
    excluded_str = ", ".join(f"`{c}`" for c in track_report["excluded_leaky_columns"])
    st.html(
        '<div class="info-banner">'
        f'<strong>Step 1 — Leak-Free Advanced Feature Engineering ({html.escape(selected_track)}):</strong> '
        f'Uses <strong>{track_report["feature_count_raw"]}</strong> engineered temporal, structural, linguistic, '
        'taxonomy, and semantic TF-IDF+SVD features alongside 5-fold <code>TargetEncoder</code> and '
        '<code>OneHotEncoder</code> inside scikit-learn pipelines. Strictly excludes leaky/ID columns: '
        f'{html.escape(", ".join(track_report["excluded_leaky_columns"]))}.'
        '</div>'
    )

    st.subheader(f"Top Permutation Feature Importance Drivers — {selected_track}")
    imp_df = pd.DataFrame(track_report["feature_importances"]).head(15)
    imp_chart = (
        alt.Chart(imp_df)
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color="#E50914")
        .encode(
            y=alt.Y("display_name:N", sort="-x", title="Engineered Feature"),
            x=alt.X("importance_mean:Q", title="Holdout ROC-AUC Drop When Permuted"),
            tooltip=[
                "feature",
                "display_name",
                alt.Tooltip("importance_mean:Q", format=".5f"),
                alt.Tooltip("importance_std:Q", format=".5f"),
            ],
        )
        .properties(height=400)
        .configure(background="transparent")
        .configure_axis(labelColor=chart_text, titleColor=chart_text, gridColor=grid_col)
    )
    st.altair_chart(
        imp_chart,
        width="stretch",
        alt=f"Top 15 permutation feature importance drivers for {selected_track}",
    )

    with st.expander("Preview Engineered Feature Matrix (Sample 25 Catalog Titles)", expanded=False):
        eng_preview = engineer_advanced_features(raw_df.head(25))
        preview_cols = [
            "title",
            "type",
            "region_hub",
            "maturity_tier",
            "catalog_lag_years",
            "genre_count",
            "has_director",
            "title_word_count",
            "is_multi_season",
            "is_frontline_fresh",
        ]
        st.dataframe(
            eng_preview[preview_cols],
            width="stretch",
            hide_index=True,
            alt="Sample of 25 catalog records showing engineered temporal, structural, and taxonomy features",
        )

    fe_png = REPORTS_DIR / "feature_engineering_drivers.png"
    if fe_png.exists():
        st.image(
            str(fe_png),
            caption="Saved Permutation Feature Drivers Report Across Both Tracks",
            width="stretch",
            alt="Side-by-side permutation feature importance plots for TV Show Renewal and Frontline Acquisition",
        )
