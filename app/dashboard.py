from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
DATA_PROCESSED = ROOT / "data" / "processed"


@st.cache_data(show_spinner=False)
def load_parquet(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


@st.cache_data(show_spinner=False)
def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def get_data():
    daily = load_parquet(DATA_PROCESSED / "lifesnaps_daily.parquet")
    users = load_csv(DATA_PROCESSED / "lifesnaps_user_features.csv")
    segments = load_csv(DATA_PROCESSED / "user_segments.csv")
    engagement_risk = load_csv(DATA_PROCESSED / "engagement_risk.csv")

    if not segments.empty and "user_id" in segments.columns and "user_id" in users.columns:
        users = users.merge(segments, on="user_id", how="left")
    if not engagement_risk.empty and "user_id" in engagement_risk.columns and "user_id" in users.columns:
        users = users.merge(engagement_risk, on="user_id", how="left", suffixes=("", "_risk"))

    if not daily.empty and "date" in daily.columns:
        daily["date"] = pd.to_datetime(daily["date"])

    return daily, users, segments, engagement_risk


def sidebar_filters(users: pd.DataFrame, daily: pd.DataFrame):
    with st.sidebar:
        st.header("Filters")

        segment_options = sorted(users.get("segment_label", pd.Series(dtype=str)).dropna().unique())
        selected_segments = st.multiselect("User segments", segment_options, default=segment_options)

        risk_options = sorted(engagement_risk_labels(users))
        selected_risks = st.multiselect("Risk tiers", risk_options, default=risk_options)

        if not daily.empty and "date" in daily.columns:
            min_date = daily["date"].min().date()
            max_date = daily["date"].max().date()
            date_range = st.slider(
                "Date range",
                min_value=min_date,
                max_value=max_date,
                value=(min_date, max_date),
            )
        else:
            date_range = None

        st.caption("LifeSnaps · 71 participants")

    return selected_segments, selected_risks, date_range


def engagement_risk_labels(users: pd.DataFrame):
    if "risk_tier" in users.columns:
        return users["risk_tier"].fillna("unknown").unique().tolist()
    return []


def apply_filters(
    daily: pd.DataFrame,
    users: pd.DataFrame,
    selected_segments,
    selected_risks,
    date_range: Optional[tuple],
):
    if not users.empty:
        if selected_segments and "segment_label" in users.columns:
            users = users[users["segment_label"].isin(selected_segments)]
        if selected_risks and "risk_tier" in users.columns:
            users = users[users["risk_tier"].isin(selected_risks)]

    if not daily.empty and "user_id" in daily.columns and not users.empty:
        daily = daily[daily["user_id"].isin(users["user_id"])]

    if date_range and not daily.empty and "date" in daily.columns:
        start, end = date_range
        daily = daily[(daily["date"].dt.date >= start) & (daily["date"].dt.date <= end)]

    return daily, users


def tab_executive_overview(daily: pd.DataFrame, users: pd.DataFrame, segments: pd.DataFrame):
    st.subheader("Executive KPIs")

    if users.empty:
        st.caption("User-level features not available yet. Run notebook 02_cleaning.ipynb first.")
        return

    with st.container(horizontal=True):
        st.metric("Users", int(users["user_id"].nunique()), border=True)
        if "recovery_score_avg" in users.columns:
            st.metric("Avg recovery score", f"{users['recovery_score_avg'].mean():.1f}", border=True)
        if "engagement_score_avg" in users.columns:
            st.metric("Avg engagement score", f"{users['engagement_score_avg'].mean():.1f}", border=True)
        if "disengagement_flag" in users.columns:
            rate = users["disengagement_flag"].mean()
            st.metric("Disengagement rate", f"{rate * 100:.1f}%", border=True)

    if not daily.empty and "date" in daily.columns and "data_completeness_pct" in daily.columns:
        with st.container(border=True):
            st.subheader("Average data completeness over time")
            daily_grouped = (
                daily.groupby("date")["data_completeness_pct"]
                .mean()
                .reset_index()
            )
            st.line_chart(daily_grouped, x="date", y="data_completeness_pct", y_label="Data completeness (%)")

    if not segments.empty and "segment_label" in segments.columns:
        with st.container(border=True):
            st.subheader("User segment distribution")
            seg_counts = segments["segment_label"].value_counts().reset_index()
            seg_counts.columns = ["segment_label", "n_users"]
            fig = px.pie(
                seg_counts,
                names="segment_label",
                values="n_users",
            )
            st.plotly_chart(fig, use_container_width=True)


def tab_recovery_sleep(daily: pd.DataFrame, users: pd.DataFrame):
    st.subheader("Recovery & sleep")

    if users.empty:
        st.caption("No user-level data; run earlier notebooks first.")
        return

    if "recovery_score_avg" in users.columns:
        with st.container(border=True):
            st.subheader("Distribution of average recovery score")
            fig = px.histogram(
                users,
                x="recovery_score_avg",
                nbins=20,
            )
            st.plotly_chart(fig, use_container_width=True)

    user_ids = users["user_id"].unique().tolist()
    if user_ids and not daily.empty and "recovery_score" in daily.columns:
        selected_user = st.selectbox("User for recovery & HRV time series", user_ids)
        g = daily[daily["user_id"] == selected_user].sort_values("date")

        with st.container(border=True):
            st.subheader("Recovery, HRV, and resting HR over time")
            fig = px.line(
                g,
                x="date",
                y=["recovery_score", "hrv_ms", "resting_hr"],
            )
            st.plotly_chart(fig, use_container_width=True)

    cols = ["sleep_deep_ratio", "sleep_light_ratio", "sleep_rem_ratio", "sleep_wake_ratio"]
    if not daily.empty and set(cols).issubset(daily.columns):
        with st.container(border=True):
            st.subheader("Average sleep stage ratios")
            sleep_avg = daily[cols].mean().reset_index()
            sleep_avg.columns = ["stage", "ratio"]
            st.bar_chart(sleep_avg, x="stage", y="ratio")


def tab_engagement_retention(daily: pd.DataFrame, users: pd.DataFrame):
    st.subheader("Engagement & retention")

    if users.empty:
        st.caption("Engagement risk outputs missing; run notebook 04_engagement_retention.ipynb.")
        return

    if "risk_tier" in users.columns:
        with st.container(border=True):
            st.subheader("Engagement risk tiers")
            tier_counts = users["risk_tier"].value_counts(dropna=False).reset_index()
            tier_counts.columns = ["risk_tier", "n_users"]
            fig = px.pie(
                tier_counts,
                names="risk_tier",
                values="n_users",
            )
            st.plotly_chart(fig, use_container_width=True)

    if "risk_score" in users.columns and "segment_label" in users.columns:
        with st.container(border=True):
            st.subheader("Engagement risk score by segment")
            fig = px.box(
                users,
                x="segment_label",
                y="risk_score",
            )
            st.plotly_chart(fig, use_container_width=True)

    if not daily.empty and "data_completeness_pct" in daily.columns:
        with st.container(border=True):
            st.subheader("Sample engagement trajectories (data completeness)")
            sample_users = daily["user_id"].dropna().unique().tolist()[:20]
            traj = daily[daily["user_id"].isin(sample_users)].copy()
            fig = px.line(
                traj,
                x="date",
                y="data_completeness_pct",
                color="user_id",
            )
            st.plotly_chart(fig, use_container_width=True)


def tab_user_segments(users: pd.DataFrame):
    st.subheader("User segments")

    if users.empty or "segment_label" not in users.columns:
        st.caption("User segment information not available. Run notebook 03_segmentation.ipynb.")
        return

    metrics = [
        c
        for c in [
            "recovery_score_avg",
            "engagement_score_avg",
            "sleep_hours_mean",
            "total_steps_mean",
            "wear_compliance_pct",
        ]
        if c in users.columns
    ]
    seg_summary = users.groupby("segment_label")[metrics].mean().reset_index()

    with st.container(border=True):
        st.subheader("Segment summary")
        column_config = {"segment_label": "Segment"}
        if "recovery_score_avg" in seg_summary.columns:
            column_config["recovery_score_avg"] = st.column_config.NumberColumn("Avg recovery", format="%.1f")
        if "engagement_score_avg" in seg_summary.columns:
            column_config["engagement_score_avg"] = st.column_config.NumberColumn("Avg engagement", format="%.1f")
        if "sleep_hours_mean" in seg_summary.columns:
            column_config["sleep_hours_mean"] = st.column_config.NumberColumn("Sleep (h)", format="%.1f")
        if "total_steps_mean" in seg_summary.columns:
            column_config["total_steps_mean"] = st.column_config.NumberColumn("Steps", format="%d")
        if "wear_compliance_pct" in seg_summary.columns:
            column_config["wear_compliance_pct"] = st.column_config.ProgressColumn(
                "Wear compliance", min_value=0, max_value=1
            )
        st.dataframe(seg_summary, hide_index=True, column_config=column_config)

    if len(metrics) >= 2:
        with st.container(border=True):
            st.subheader("Segment comparison across key metrics")
            fig = px.scatter_matrix(
                users,
                dimensions=metrics,
                color="segment_label",
            )
            st.plotly_chart(fig, use_container_width=True)


def tab_insights():
    st.subheader("Key findings & recommendations")
    st.markdown(
        """
### Recovery drivers
- Sleep duration is the strongest modifiable predictor of recovery score (r = 0.24)
- Daily step count shows a moderate positive association (r = 0.21)
- Conscientiousness (personality trait) correlates positively (r = 0.33) — may reflect consistent healthy habits
- Correlations are weak-to-moderate — recovery is multifactorial

### User segments
- **65% of users are Low Engagement** — the largest opportunity for intervention
- **Active but Recovering** users (6%) show high activity but low recovery — potential overtraining
- **Well Recovered** users (20%) have the best health profiles and highest retention

### Engagement risk
- 46.5% of users showed disengagement signals during the study period
- 19 users (27%) classified as high risk based on engagement and compliance metrics

### Data limitations
- Small sample (71 users) from an academic study — may not generalize to production
- HRV coverage only 33% — recovery score relies heavily on sleep and resting HR
- Weak cluster separation (silhouette = 0.182) — segments are tendencies, not rigid categories
- Correlational findings only — no causal claims
        """
    )


def main():
    st.set_page_config(
        page_title="Wearable health analytics",
        page_icon=":material/monitor_heart:",
        layout="wide",
    )
    st.title("Wearable health analytics")

    daily, users, segments, engagement_risk = get_data()

    selected_segments, selected_risks, date_range = sidebar_filters(users, daily)
    daily_f, users_f = apply_filters(daily, users, selected_segments, selected_risks, date_range)

    tabs = st.tabs(
        [
            ":material/dashboard: Overview",
            ":material/bedtime: Recovery & sleep",
            ":material/group: Engagement",
            ":material/pie_chart: Segments",
            ":material/lightbulb: Insights",
        ]
    )

    with tabs[0]:
        tab_executive_overview(daily_f, users_f, segments)
    with tabs[1]:
        tab_recovery_sleep(daily_f, users_f)
    with tabs[2]:
        tab_engagement_retention(daily_f, users_f)
    with tabs[3]:
        tab_user_segments(users_f)
    with tabs[4]:
        tab_insights()


if __name__ == "__main__":
    main()
