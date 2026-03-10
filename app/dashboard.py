from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Wearable health analytics",
    page_icon=":material/monitor_heart:",
    layout="wide",
)

# Enlarge KPI metric values — config.toml cannot control st.metric font sizes
st.html("""<style>
[data-testid="stMetricValue"] { font-size: 2.75rem !important; font-weight: 700 !important; }
[data-testid="stMetricLabel"] { font-size: 0.95rem !important; font-weight: 600 !important; color: #475569 !important; }
[data-testid="stMetric"] { min-height: 220px; }
</style>""")

# =============================================================================
# Constants
# =============================================================================

# Semantic color palette — consistent across all charts
SEGMENT_COLORS = {
    "Well Recovered": "#16A34A",
    "Low Engagement": "#D97706",
    "Active but Recovering": "#2563EB",
    "Unknown": "#64748B",
}

RISK_COLORS = {
    "Low Risk": "#16A34A",
    "Medium Risk": "#D97706",
    "High Risk": "#DC2626",
    "Unknown": "#64748B",
}

ROOT = Path(__file__).resolve().parents[1]
DATA_PROCESSED = ROOT / "data" / "processed"

VIEWS = ["Overview", "Recovery", "Engagement", "Segments", "Insights"]

METRIC_COLS = [
    "recovery_score_avg",
    "engagement_score_avg",
    "sleep_hours_mean",
    "total_steps_mean",
    "wear_compliance_pct",
]

METRIC_LABELS = {
    "recovery_score_avg": "Avg recovery",
    "engagement_score_avg": "Avg engagement",
    "sleep_hours_mean": "Sleep (h)",
    "total_steps_mean": "Steps",
    "wear_compliance_pct": "Wear compliance",
}


# =============================================================================
# Data loading
# =============================================================================


@st.cache_data(ttl="1h", show_spinner=False)
def load_data():
    """Load and join all datasets into (daily, users, segments)."""
    daily_path = DATA_PROCESSED / "lifesnaps_daily.parquet"
    daily = pd.read_parquet(daily_path) if daily_path.exists() else pd.DataFrame()

    users_path = DATA_PROCESSED / "lifesnaps_user_features.csv"
    users = pd.read_csv(users_path) if users_path.exists() else pd.DataFrame()

    segments_path = DATA_PROCESSED / "user_segments.csv"
    segments = pd.read_csv(segments_path) if segments_path.exists() else pd.DataFrame()

    risk_path = DATA_PROCESSED / "engagement_risk.csv"
    risk = pd.read_csv(risk_path) if risk_path.exists() else pd.DataFrame()

    if not segments.empty and "user_id" in segments.columns and "user_id" in users.columns:
        users = users.merge(segments, on="user_id", how="left")
    if not risk.empty and "user_id" in risk.columns and "user_id" in users.columns:
        users = users.merge(risk, on="user_id", how="left", suffixes=("", "_risk"))

    if not daily.empty and "date" in daily.columns:
        daily["date"] = pd.to_datetime(daily["date"])

    return daily, users, segments


# =============================================================================
# Filtering
# =============================================================================


def apply_filters(daily, users, selected_segments, selected_risks, date_range):
    if not users.empty:
        if selected_segments and "segment_label" in users.columns:
            users = users[users["segment_label"].isin(selected_segments)]
        if selected_risks and "risk_tier" in users.columns:
            users = users[users["risk_tier"].isin(selected_risks)]

    if not daily.empty and "user_id" in daily.columns and not users.empty:
        daily = daily[daily["user_id"].isin(users["user_id"])]

    if date_range and len(date_range) == 2 and not daily.empty and "date" in daily.columns:
        start, end = date_range
        daily = daily[(daily["date"].dt.date >= start) & (daily["date"].dt.date <= end)]

    return daily, users


def compute_delta(series, periods=30):
    """Period-over-period percent change for sparkline deltas."""
    if len(series) < periods * 2:
        return None
    recent = series.tail(periods).mean()
    prior = series.iloc[-(periods * 2) : -periods].mean()
    if prior == 0:
        return None
    return ((recent - prior) / prior) * 100


# =============================================================================
# View: Overview
# =============================================================================


def render_overview(daily, users, segments):
    if users.empty:
        st.caption("User-level features not available yet. Run notebook 02_cleaning.ipynb first.")
        return

    # KPI row with sparklines and deltas — 4 equal-width columns
    kpi_cols = st.columns(4)

    with kpi_cols[0]:
        st.metric("Users", int(users["user_id"].nunique()), border=True)

    with kpi_cols[1]:
        if "recovery_score_avg" in users.columns:
            val = users["recovery_score_avg"].mean()
            sparkline = delta = None
            if not daily.empty and "recovery_score" in daily.columns:
                trend = daily.groupby("date")["recovery_score"].mean().sort_index()
                if len(trend) >= 7:
                    sparkline = trend.tail(30).tolist()
                delta_pct = compute_delta(trend)
                if delta_pct is not None:
                    delta = f"{delta_pct:+.1f}%"
            kw = {"chart_data": sparkline, "chart_type": "line"} if sparkline else {}
            st.metric("Avg recovery", f"{val:.1f}", delta=delta, border=True, **kw)

    with kpi_cols[2]:
        if "engagement_score_avg" in users.columns:
            val = users["engagement_score_avg"].mean()
            sparkline = delta = None
            if not daily.empty and "data_completeness_pct" in daily.columns:
                trend = daily.groupby("date")["data_completeness_pct"].mean().sort_index()
                if len(trend) >= 7:
                    sparkline = trend.tail(30).tolist()
                delta_pct = compute_delta(trend)
                if delta_pct is not None:
                    delta = f"{delta_pct:+.1f}%"
            kw = {"chart_data": sparkline, "chart_type": "line"} if sparkline else {}
            st.metric("Avg engagement", f"{val:.1f}", delta=delta, border=True, **kw)

    with kpi_cols[3]:
        if "disengagement_flag" in users.columns:
            rate = users["disengagement_flag"].mean()
            st.metric("Disengagement rate", f"{rate * 100:.1f}%", border=True)

    # Segment distribution — horizontal bar (not pie) — primary content for Overview
    if not segments.empty and "segment_label" in segments.columns:
        with st.container(border=True):
            st.markdown("**User segment distribution**")
            seg_counts = segments["segment_label"].value_counts().reset_index()
            seg_counts.columns = ["Segment", "Users"]
            seg_color_scale = alt.Scale(
                domain=list(SEGMENT_COLORS.keys()),
                range=list(SEGMENT_COLORS.values()),
            )
            chart = (
                alt.Chart(seg_counts)
                .mark_bar()
                .encode(
                    x=alt.X("Users:Q", title="Users"),
                    y=alt.Y("Segment:N", sort="-x", title=None),
                    color=alt.Color("Segment:N", scale=seg_color_scale, legend=None),
                )
                .properties(height=180)
            )
            st.altair_chart(chart, use_container_width=True)

    # Data completeness — secondary pipeline-health metric, collapsed by default
    if not daily.empty and "date" in daily.columns and "data_completeness_pct" in daily.columns:
        with st.expander("Pipeline health: data completeness over time", expanded=False):
            completeness = daily.groupby("date")["data_completeness_pct"].mean().reset_index()
            st.line_chart(completeness, x="date", y="data_completeness_pct", y_label="Completeness (%)")


# =============================================================================
# View: Recovery & sleep
# =============================================================================


def render_recovery(daily, users):
    if users.empty:
        st.caption("No user-level data; run earlier notebooks first.")
        return

    # Recovery score distribution (Altair histogram)
    if "recovery_score_avg" in users.columns:
        with st.container(border=True):
            st.markdown("**Recovery score distribution**")
            chart = (
                alt.Chart(users)
                .mark_bar()
                .encode(
                    alt.X("recovery_score_avg:Q", bin=alt.Bin(maxbins=20), title="Recovery score"),
                    alt.Y("count()", title="Users"),
                )
                .properties(height=250)
            )
            st.altair_chart(chart, use_container_width=True)

    # User drill-down (fragment — only this section reruns on selectbox change)
    user_ids = users["user_id"].unique().tolist()
    if user_ids and not daily.empty and "recovery_score" in daily.columns:
        _user_drill_down(daily, user_ids)

    # Sleep stage ratios — distribution boxplot (means are ~1.0 by construction; variance is what's interesting)
    sleep_cols = ["sleep_deep_ratio", "sleep_light_ratio", "sleep_rem_ratio", "sleep_wake_ratio"]
    if not daily.empty and set(sleep_cols).issubset(daily.columns):
        with st.container(border=True):
            st.markdown("**Sleep stage ratios** · normalized vs. study average (1.0 = average)")
            sleep_long = daily[sleep_cols].melt(var_name="Stage", value_name="Ratio")
            sleep_long["Stage"] = (
                sleep_long["Stage"]
                .str.replace("sleep_", "")
                .str.replace("_ratio", "")
                .str.capitalize()
            )
            chart = (
                alt.Chart(sleep_long)
                .mark_boxplot()
                .encode(
                    y=alt.Y("Stage:N", title=None),
                    x=alt.X("Ratio:Q", title="Ratio vs. average", scale=alt.Scale(zero=True)),
                )
                .properties(height=200)
            )
            st.altair_chart(chart, use_container_width=True)


@st.fragment
def _user_drill_down(daily, user_ids):
    selected_user = st.selectbox("Select user", user_ids)
    g = daily[daily["user_id"] == selected_user].sort_values("date")

    with st.container(border=True):
        st.markdown("**Recovery, HRV, and resting HR**")
        y_cols = [c for c in ["recovery_score", "hrv_ms", "resting_hr"] if c in g.columns]
        if y_cols:
            st.line_chart(g, x="date", y=y_cols)


# =============================================================================
# View: Engagement & retention
# =============================================================================


def render_engagement(daily, users):
    if users.empty:
        st.caption("Engagement risk outputs missing; run notebook 04_engagement_retention.ipynb.")
        return

    col1, col2 = st.columns(2)

    # Risk tier distribution — semantic colors (green = low, orange = medium, red = high)
    if "risk_tier" in users.columns:
        with col1:
            with st.container(border=True):
                st.markdown("**Risk tier distribution**")
                tier_counts = users["risk_tier"].value_counts(dropna=False).reset_index()
                tier_counts.columns = ["Risk tier", "Users"]
                tier_counts["Risk tier"] = tier_counts["Risk tier"].fillna("Unknown")
                if tier_counts.empty or tier_counts["Users"].sum() == 0:
                    st.caption("No risk tier data for selected filters.")
                else:
                    risk_color_scale = alt.Scale(
                        domain=list(RISK_COLORS.keys()),
                        range=list(RISK_COLORS.values()),
                    )
                    chart = (
                        alt.Chart(tier_counts)
                        .mark_bar()
                        .encode(
                            x=alt.X("Users:Q", title="Users"),
                            y=alt.Y("Risk tier:N", title=None, sort="-x"),
                            color=alt.Color("Risk tier:N", scale=risk_color_scale, legend=None),
                        )
                        .properties(height=180)
                    )
                    st.altair_chart(chart, use_container_width=True)

    # Risk score by segment (Altair boxplot)
    if "risk_score" in users.columns and "segment_label" in users.columns:
        with col2:
            with st.container(border=True):
                st.markdown("**Risk score by segment**")
                chart = (
                    alt.Chart(users)
                    .mark_boxplot()
                    .encode(
                        x=alt.X("segment_label:N", title="Segment"),
                        y=alt.Y("risk_score:Q", title="Risk score"),
                    )
                    .properties(height=300)
                )
                st.altair_chart(chart, use_container_width=True)

    # Engagement trajectories (fragment — isolates the 20-user chart)
    if not daily.empty and "data_completeness_pct" in daily.columns:
        _engagement_trajectories(daily)


@st.fragment
def _engagement_trajectories(daily):
    with st.container(border=True):
        st.markdown("**Engagement trend** · mean ± 95% CI across all users")
        agg = (
            daily.groupby("date")["data_completeness_pct"]
            .agg(mean="mean", std="std", n="count")
            .reset_index()
        )
        agg["ci"] = 1.96 * agg["std"] / agg["n"].pow(0.5)
        agg["upper"] = (agg["mean"] + agg["ci"]).clip(upper=100)
        agg["lower"] = (agg["mean"] - agg["ci"]).clip(lower=0)

        band = (
            alt.Chart(agg)
            .mark_area(opacity=0.12, color="#2563EB")
            .encode(
                x=alt.X("date:T", title="Date"),
                y=alt.Y("lower:Q", title="Engagement (%)"),
                y2="upper:Q",
            )
        )
        line = alt.Chart(agg).mark_line(strokeWidth=3, color="#2563EB").encode(
            x="date:T",
            y=alt.Y("mean:Q", title="Engagement (%)"),
        )
        st.altair_chart((band + line).properties(height=280), use_container_width=True)


# =============================================================================
# View: User segments
# =============================================================================


def render_segments(users):
    if users.empty or "segment_label" not in users.columns:
        st.caption("Segment info not available. Run notebook 03_segmentation.ipynb.")
        return

    metrics = [c for c in METRIC_COLS if c in users.columns]
    seg_summary = users.groupby("segment_label")[metrics].mean().reset_index()

    # Summary table with column config
    with st.container(border=True):
        st.markdown("**Segment summary**")
        column_config = {"segment_label": "Segment"}
        for col in metrics:
            if col == "wear_compliance_pct":
                column_config[col] = st.column_config.ProgressColumn(
                    METRIC_LABELS[col], min_value=0, max_value=100, format="%.1f%%"
                )
            elif col == "total_steps_mean":
                column_config[col] = st.column_config.NumberColumn(METRIC_LABELS[col], format="%d")
            else:
                column_config[col] = st.column_config.NumberColumn(METRIC_LABELS[col], format="%.1f")
        st.dataframe(seg_summary, hide_index=True, column_config=column_config)

    # Segment comparison — grouped bar (replaces scatter matrix)
    if len(metrics) >= 2:
        with st.container(border=True):
            st.markdown("**Segment comparison**")
            norm = seg_summary.copy()
            for col in metrics:
                cmin, cmax = norm[col].min(), norm[col].max()
                norm[col] = (norm[col] - cmin) / (cmax - cmin) if cmax > cmin else 0.5

            melted = norm.melt(
                id_vars=["segment_label"],
                value_vars=metrics,
                var_name="metric",
                value_name="score",
            )
            melted["metric"] = melted["metric"].map(METRIC_LABELS)

            seg_color_scale = alt.Scale(
                domain=list(SEGMENT_COLORS.keys()),
                range=list(SEGMENT_COLORS.values()),
            )
            chart = (
                alt.Chart(melted)
                .mark_bar()
                .encode(
                    x=alt.X("metric:N", title=None),
                    y=alt.Y("score:Q", title="Normalized score"),
                    color=alt.Color("segment_label:N", title="Segment", scale=seg_color_scale),
                    xOffset="segment_label:N",
                )
                .properties(height=300)
            )
            st.altair_chart(chart, use_container_width=True)


# =============================================================================
# View: Insights
# =============================================================================


def render_insights():
    st.markdown(
        ":green-badge[20% Well Recovered] "
        ":orange-badge[65% Low Engagement] "
        ":red-badge[27% High Risk]"
    )

    col1, col2 = st.columns(2)

    with col1:
        with st.container(border=True):
            st.markdown("**Recovery drivers**")
            st.markdown(
                "- Sleep duration is the strongest modifiable predictor (r = 0.24)\n"
                "- Daily step count shows moderate association (r = 0.21)\n"
                "- Conscientiousness correlates positively (r = 0.33)\n"
                "- Correlations are weak-to-moderate — recovery is multifactorial"
            )

        with st.container(border=True):
            st.markdown("**Engagement risk**")
            st.markdown(
                "- 46.5% of users showed disengagement signals\n"
                "- 19 users (27%) classified as high risk\n"
                "- Based on engagement and compliance metrics"
            )

    with col2:
        with st.container(border=True):
            st.markdown("**User segments**")
            st.markdown(
                "- **Low Engagement** (65%) — largest opportunity for intervention\n"
                "- **Active but Recovering** (6%) — potential overtraining\n"
                "- **Well Recovered** (20%) — best profiles, highest retention"
            )

        with st.container(border=True):
            st.markdown("**Data limitations**")
            st.markdown(
                "- Small sample (71 users) — may not generalize\n"
                "- HRV coverage only 33%\n"
                "- Weak cluster separation (silhouette = 0.182)\n"
                "- Correlational findings only — no causal claims"
            )


# =============================================================================
# Main layout
# =============================================================================

daily, users, segments = load_data()

# Sidebar filters
with st.sidebar:
    st.header("Filters")

    segment_options = sorted(users.get("segment_label", pd.Series(dtype=str)).dropna().unique())
    selected_segments = st.pills(
        "Segments", segment_options, default=segment_options, selection_mode="multi"
    )

    risk_options = sorted(
        users["risk_tier"].fillna("unknown").unique().tolist() if "risk_tier" in users.columns else []
    )
    selected_risks = st.pills(
        "Risk tiers", risk_options, default=risk_options, selection_mode="multi"
    )

    date_range = None
    if not daily.empty and "date" in daily.columns:
        min_date = daily["date"].min().date()
        max_date = daily["date"].max().date()
        date_range = st.date_input(
            "Date range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )

    st.caption("LifeSnaps · 71 participants")

    if st.button(":material/restart_alt: Reset filters", type="tertiary"):
        st.session_state.clear()
        st.rerun()

daily_f, users_f = apply_filters(daily, users, selected_segments, selected_risks, date_range)

# Page header
st.title("Wearable health analytics")

# Conditional rendering via segmented control (not tabs — only selected view executes)
view = st.segmented_control("View", VIEWS, default=VIEWS[0], label_visibility="collapsed")

if view == "Overview":
    render_overview(daily_f, users_f, segments)
elif view == "Recovery":
    render_recovery(daily_f, users_f)
elif view == "Engagement":
    render_engagement(daily_f, users_f)
elif view == "Segments":
    render_segments(users_f)
elif view == "Insights":
    render_insights()
