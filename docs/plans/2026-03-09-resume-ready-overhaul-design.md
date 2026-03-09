# Wearable Health Analytics — Resume-Ready Overhaul

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Overhaul the project to be accurate, honest, and resume-ready for a Senior BI Analyst role — removing fabricated data, fixing contradicted claims, rebranding, and reframing for BI.

**Architecture:** Pure BI analytics platform on the LifeSnaps Fitbit dataset (71 users, 7,410 daily rows). Five notebooks (EDA → Cleaning → Segmentation → Engagement → Insights), a Streamlit dashboard, expanded SQL, and stakeholder-ready deliverables. No ML showcase, no external data sources.

**Tech Stack:** Python, pandas, scikit-learn (clustering only), Streamlit, SQL, plotly

---

## Task 1: Delete Fabricated & Removed Content

**Files:**
- Delete: `data/scraped/reddit_whoop_posts.csv`
- Delete: `data/scraped/app_reviews.csv`
- Delete: `data/scripts/scrape_reddit.py`
- Delete: `data/scripts/scrape_reviews.py`
- Delete: `data/processed/sentiment_results.csv`
- Delete: `data/processed/mood_model_results.csv`
- Delete: `notebooks/06_sentiment_analysis.ipynb`
- Delete: `notebooks/05_recovery_wellness.ipynb`
- Delete: `IMPLEMENTATION_PLAN.md`

**Step 1: Delete all files**

```bash
rm -f data/scraped/reddit_whoop_posts.csv
rm -f data/scraped/app_reviews.csv
rm -f data/scripts/scrape_reddit.py
rm -f data/scripts/scrape_reviews.py
rm -f data/processed/sentiment_results.csv
rm -f data/processed/mood_model_results.csv
rm -f notebooks/06_sentiment_analysis.ipynb
rm -f notebooks/05_recovery_wellness.ipynb
rm -f IMPLEMENTATION_PLAN.md
```

**Step 2: Remove empty directories**

```bash
rmdir data/scraped data/scripts 2>/dev/null || true
```

**Step 3: Commit**

```bash
git add -A
git commit -m "Remove fabricated Reddit data, sentiment analysis, mood prediction, and outdated implementation plan"
```

---

## Task 2: Clean Up requirements.txt

**Files:**
- Modify: `requirements.txt`

**Step 1: Rewrite requirements.txt**

Remove all scraping, NLP, and survival analysis packages. Keep only what the remaining notebooks and dashboard actually use.

```
# Core data science
pandas>=2.0
numpy>=1.24
scipy>=1.11

# Visualization
matplotlib>=3.7
seaborn>=0.12
plotly>=5.15

# Analytics
scikit-learn>=1.3
statsmodels>=0.14

# Dashboard
streamlit>=1.28

# Data storage
pyarrow>=14.0

# Notebooks
jupyter>=1.0
ipykernel>=6.25
```

Removed packages and why:
- `wordcloud` — was only used in sentiment word clouds
- `lifelines` — survival analysis (Kaplan-Meier) is being removed
- `openpyxl` — no Excel files used
- `nltk`, `vaderSentiment`, `gensim` — NLP/sentiment removed
- `praw`, `google-play-scraper`, `app-store-scraper` — scraping removed

**Step 2: Commit**

```bash
git add requirements.txt
git commit -m "Remove unused dependencies: scraping, NLP, survival analysis packages"
```

---

## Task 3: Fix Notebook 01 — EDA

**Files:**
- Modify: `notebooks/01_eda.ipynb`

**Changes needed:**
1. Replace title "WHOOP Health & Engagement Intelligence Platform" → "Wearable Health Analytics — Exploratory Data Analysis"
2. Remove feature map cell that references "WHOOP-equivalent concepts" — replace with a neutral mapping that describes the features by their clinical/health meaning (e.g., "HRV: autonomic nervous system recovery indicator")
3. Ensure no WHOOP brand references remain in any markdown cell

No data or logic changes — this notebook's analysis is sound.

**Step 1: Edit notebook title and WHOOP references**

Open the notebook, find and replace:
- "WHOOP Health & Engagement Intelligence Platform" → "Wearable Health Analytics — Exploratory Data Analysis"
- "WHOOP-equivalent" → "Health wearable" or remove
- Any remaining "WHOOP" text → generic wearable language

**Step 2: Verify notebook still runs**

```bash
cd /Users/shrutimanohar/Developer/whoop-health-intelligence
source .venv/bin/activate
jupyter nbconvert --to notebook --execute notebooks/01_eda.ipynb --output 01_eda.ipynb
```

**Step 3: Commit**

```bash
git add notebooks/01_eda.ipynb
git commit -m "Remove WHOOP branding from EDA notebook"
```

---

## Task 4: Fix Notebook 02 — Cleaning & Feature Engineering

**Files:**
- Modify: `notebooks/02_cleaning.ipynb`

**Changes needed:**
1. Fix recovery score description — current markdown says "weighted by data availability" but code uses `fillna(0)`. Change the description to honestly say: "Composite of HRV, sleep hours, and resting HR z-scores, normalized to 0-100. Missing values are imputed to the population mean (z=0)."
2. Remove any WHOOP references in markdown cells
3. The actual code logic is fine — no changes to data processing

**Step 1: Fix recovery score description in markdown**

Find the markdown cell describing recovery score and replace the "weighted by data availability" language with honest description of the fillna(0) approach.

**Step 2: Verify notebook still runs and outputs are unchanged**

```bash
jupyter nbconvert --to notebook --execute notebooks/02_cleaning.ipynb --output 02_cleaning.ipynb
```

Verify: `lifesnaps_daily.parquet` has 7,410 rows, `lifesnaps_user_features.csv` has 71 rows.

**Step 3: Commit**

```bash
git add notebooks/02_cleaning.ipynb
git commit -m "Fix recovery score description to match actual implementation"
```

---

## Task 5: Fix Notebook 03 — Segmentation (Critical)

**Files:**
- Modify: `notebooks/03_segmentation.ipynb`
- Regenerate: `data/processed/user_segments.csv`

**Problem:** Segment labels are assigned by mechanical ranking of (recovery + engagement), not by actual cluster profiles. This causes "High Performer" to have the LOWEST recovery (33.2) of all segments.

**Changes needed:**
1. Replace the mechanical label assignment with data-driven labels based on actual cluster centroids
2. Use descriptive labels that match reality:

Current cluster profiles from the audit:
| segment_id | recovery_avg | engagement_avg | steps_mean | sleep_mean | n_users |
|-----------|-------------|---------------|-----------|-----------|---------|
| 2 | 33.22 | 75.99 | 15,111 | ~7.2 | 4 |
| 0 | 47.69 | 55.97 | ~8,500 | ~7.6 | 14 |
| 3 | 38.34 | 38.56 | ~7,000 | ~6.8 | 7 |
| 1 | 36.55 | 34.84 | ~6,500 | ~6.5 | 46 |

Proposed new labels based on actual profiles:
- **segment_id=2** (4 users): Highest engagement (76.0) + highest steps (15K) but lowest recovery (33.2) → **"Active but Recovering"** — highly active users who may be overtraining
- **segment_id=0** (14 users): Highest recovery (47.7) + good sleep (7.6h) + moderate engagement → **"Well Recovered"** — balanced health profiles
- **segment_id=3** (7 users): Mid-range everything, high variance → **"Inconsistent"** — irregular patterns
- **segment_id=1** (46 users): Lowest engagement (34.8) + low recovery (36.6) → **"Low Engagement"** — majority of users, at risk of disengagement

**Step 1: Rewrite the label assignment logic**

Replace the ranked label_map with explicit data-driven assignment:

```python
# Assign labels based on actual cluster profiles, not mechanical ranking
centroids = user_df.groupby("segment_id")[["recovery_score_avg", "engagement_score_avg", "total_steps_mean", "sleep_hours_mean"]].mean()

# Label based on dominant characteristic of each cluster
label_map = {}
for seg_id, row in centroids.iterrows():
    if row["engagement_score_avg"] > 70:
        label_map[seg_id] = "Active but Recovering"
    elif row["recovery_score_avg"] > 45:
        label_map[seg_id] = "Well Recovered"
    elif row["engagement_score_avg"] < 36:
        label_map[seg_id] = "Low Engagement"
    else:
        label_map[seg_id] = "Inconsistent"

user_df["segment_label"] = user_df["segment_id"].map(label_map)
```

**Step 2: Add a markdown cell with honest segment descriptions**

```markdown
### Segment Profiles

| Segment | Users | Avg Recovery | Avg Engagement | Avg Steps | Interpretation |
|---------|-------|-------------|---------------|----------|----------------|
| Active but Recovering | 4 (6%) | 33.2 | 76.0 | 15,111 | Highly active but low recovery — possible overtraining |
| Well Recovered | 14 (20%) | 47.7 | 56.0 | ~8,500 | Best recovery scores, balanced lifestyle |
| Inconsistent | 7 (10%) | 38.3 | 38.6 | ~7,000 | Mid-range, variable patterns |
| Low Engagement | 46 (65%) | 36.6 | 34.8 | ~6,500 | Majority — low device engagement, at-risk |

**Note:** Silhouette score = 0.182 (k=4). Cluster separation is weak, which is expected with 71 users and high-dimensional features. Segments should be treated as behavioral tendencies, not rigid categories.
```

**Step 3: Re-run notebook and regenerate user_segments.csv**

```bash
jupyter nbconvert --to notebook --execute notebooks/03_segmentation.ipynb --output 03_segmentation.ipynb
```

Verify: `user_segments.csv` has 71 rows with new labels.

**Step 4: Commit**

```bash
git add notebooks/03_segmentation.ipynb data/processed/user_segments.csv
git commit -m "Fix segment labels to match actual cluster profiles"
```

---

## Task 6: Rewrite Notebook 04 → Engagement Analysis

**Files:**
- Rewrite: `notebooks/04_engagement_retention.ipynb` (rename conceptually to engagement focus)
- Regenerate: `data/processed/engagement_risk.csv`

**Problems to fix:**
1. Remove Kaplan-Meier survival analysis (median 2 days is meaningless artifact)
2. Remove "gradual decay / sudden drop" narrative (68/71 users are "consistent" — the classification is broken)
3. Remove Random Forest / Logistic Regression ML models (reframing for BI, not ML)
4. Keep: engagement risk scoring, risk tier distribution, engagement trajectory visualization

**New notebook structure (4 analysis cells + markdown):**

```
Cell 1 (markdown): # 04 — Engagement & Risk Analysis
Cell 2 (code): Load data (daily parquet + user features + segments)
Cell 3 (code): Compute engagement metrics
  - Weekly wear compliance per user
  - Engagement trend (OLS slope already in user_features)
  - Disengagement flag (already computed in notebook 02)
  - Risk score: percentile rank of composite (engagement_score_avg * 0.4 + wear_compliance_pct * 0.3 + engagement_trend * 0.3), inverted so higher = more risk
  - Risk tiers: low (0-33), medium (34-66), high (67-100)
Cell 4 (code): Visualizations
  - Bar chart: risk tier distribution
  - Box plot: engagement score by segment
  - Line chart: sample user engagement trajectories over time
  - Table: high-risk users with their segment, engagement score, wear compliance
Cell 5 (code): Save engagement_risk.csv
  - Columns: user_id, risk_score, risk_tier, disengagement_flag, segment_id, segment_label
  - Remove: engagement_pattern column (was meaningless), duration_days, event
Cell 6 (markdown): Key findings with verified numbers only
```

**Key findings to include (verified):**
- 46.5% of users (33/71) showed disengagement signals
- Risk tier distribution: low 33, medium 16, high 22
- Low Engagement segment has the highest concentration of high-risk users

**Claims to NOT include:**
- No "gradual decay" or "sudden drop" trajectories
- No ML model AUC numbers
- No survival analysis / Kaplan-Meier
- No "predict disengagement weeks in advance" claims

**Step 1: Rewrite the notebook**

Create the new notebook with the structure above.

**Step 2: Run and verify**

```bash
jupyter nbconvert --to notebook --execute notebooks/04_engagement_retention.ipynb --output 04_engagement_retention.ipynb
```

Verify: `engagement_risk.csv` has 71 rows with correct columns.

**Step 3: Commit**

```bash
git add notebooks/04_engagement_retention.ipynb data/processed/engagement_risk.csv
git commit -m "Rewrite engagement notebook: remove broken survival analysis and ML models"
```

---

## Task 7: Rewrite Notebook 05 → Executive Insights (was 07)

**Files:**
- Rewrite: `notebooks/07_insights.ipynb` → rename to `notebooks/05_insights.ipynb`
- Delete: old `notebooks/07_insights.ipynb`

**Changes needed:**
1. Renumber from 07 to 05 (now the final notebook)
2. Remove all sentiment references (no more sentiment_results.csv)
3. Remove mood prediction references
4. Remove fabricated claims about decay patterns
5. Add honest "Data Limitations" section
6. All stats must be verified against actual data

**New notebook structure:**

```
Cell 1 (markdown): # 05 — Executive Insights & Recommendations
Cell 2 (code): Load all processed data (daily, user_features, user_segments, engagement_risk)
  - Do NOT load sentiment_results.csv or mood_model_results.csv
Cell 3 (code): Recovery drivers
  - Correlate candidate features with recovery_score_avg
  - Display sorted table: sleep_hours_mean (0.242), total_steps_mean (0.210), positive_affect_avg (0.148), etc.
  - Honest note: correlations are weak-to-moderate
Cell 4 (code): Segment profiles
  - Table of 4 segments with updated labels (Active but Recovering, Well Recovered, Inconsistent, Low Engagement)
  - Key metrics per segment
Cell 5 (code): Engagement risk distribution
  - Risk tier counts: low 33, medium 16, high 22
  - Cross-tab: segment × risk tier
Cell 6 (code): Recovery correlations summary
  - Load recovery_correlations.csv
  - Per-user recovery-to-next-day-steps correlation distribution
  - Note: R² = 0.01 — recovery score has weak predictive value for next-day activity
Cell 7 (markdown): Data Limitations
  - 71 users (small sample)
  - HRV 33% coverage, sleep 48%, stress 25%
  - Silhouette score 0.182 (weak cluster separation)
  - Recovery score heavily dependent on sleep and resting HR due to HRV sparsity
  - No causal claims — correlational only
Cell 8 (markdown): Business Recommendations (honest, qualified)
  - Sleep hygiene programs: strongest recovery driver (r=0.24)
  - Segment-based engagement strategies
  - Re-engagement targeting for Low Engagement segment (65% of users)
  - Data quality improvements needed before deploying predictive features
```

**Step 1: Write the new notebook as 05_insights.ipynb**

**Step 2: Delete old 07_insights.ipynb**

```bash
rm notebooks/07_insights.ipynb
```

**Step 3: Run and verify**

```bash
jupyter nbconvert --to notebook --execute notebooks/05_insights.ipynb --output 05_insights.ipynb
```

**Step 4: Commit**

```bash
git add notebooks/05_insights.ipynb
git rm notebooks/07_insights.ipynb
git commit -m "Consolidate insights notebook: remove sentiment/mood, add data limitations"
```

---

## Task 8: Delete Stale Processed Files

**Files:**
- Delete: `data/processed/recovery_correlations.csv` (if not referenced by new notebook 05)

**Step 1: Check if recovery_correlations.csv is still useful**

If the new notebook 05 references it, keep it. If not (because we removed the mood prediction notebook that generated it), delete it.

Decision: Keep `recovery_correlations.csv` — it contains per-user recovery-to-steps correlations from notebook 05 (old), which is useful data. But since we deleted old notebook 05, this file won't be regenerated. Either:
- (a) Add recovery correlation computation to notebook 04 or 05 (new), or
- (b) Delete the file

Recommendation: Delete it. The recovery-to-next-day-steps R² of 0.01 isn't a useful finding. The recovery driver correlations (sleep → recovery) computed in new notebook 05 from user_features are sufficient.

```bash
rm data/processed/recovery_correlations.csv
git add -A
git commit -m "Remove stale recovery_correlations.csv"
```

---

## Task 9: Rewrite Dashboard

**Files:**
- Modify: `app/dashboard.py`

**Changes needed:**
1. Remove `tab_sentiment` function and Sentiment tab entirely
2. Remove `tab_stress_mood` function — mood prediction is gone, and stress-mood correlation (−0.016) is negligible
3. Remove sentiment data loading from `get_data()`
4. Update `tab_insights` with real findings instead of placeholder text
5. Update segment descriptions to match new labels
6. Change from 7 tabs to 5 tabs: Executive Overview, Recovery & Sleep, Engagement & Retention, User Segments, Insights

**New tab structure:**
```python
tabs = st.tabs([
    "Executive Overview",
    "Recovery & Sleep",
    "Engagement & Retention",
    "User Segments",
    "Insights & Recommendations",
])
```

**Step 1: Rewrite dashboard.py**

Key changes:
- `get_data()`: Remove `sentiment = load_csv(...)` line. Return only daily, users, segments, engagement_risk.
- Delete `tab_sentiment()` function entirely
- Delete `tab_stress_mood()` function entirely
- Update `tab_insights()` to display actual verified findings:
  ```python
  def tab_insights():
      st.subheader("Key Findings & Recommendations")
      st.markdown("""
      ### Recovery Drivers
      - Sleep duration is the strongest predictor of recovery score (r=0.24)
      - Daily step count shows moderate positive association (r=0.21)
      - Correlations are weak-to-moderate — recovery is multifactorial

      ### User Segments
      - **65% of users are Low Engagement** — the largest opportunity for intervention
      - **Active but Recovering** users (6%) show high activity but low recovery — potential overtraining
      - **Well Recovered** users (20%) have the best health profiles and highest retention

      ### Engagement Risk
      - 46.5% of users showed disengagement signals during the study period
      - 31% (22 users) classified as high risk based on engagement and compliance metrics

      ### Data Limitations
      - Small sample (71 users) limits generalizability
      - HRV coverage only 33% — recovery score relies heavily on sleep and resting HR
      - Weak cluster separation (silhouette = 0.182) — segments are tendencies, not rigid categories
      """)
  ```
- Update `main()` to use 5 tabs instead of 7
- Update page title to "Wearable Health Analytics"

**Step 2: Test the dashboard locally**

```bash
streamlit run app/dashboard.py
```

Verify all 5 tabs render without errors.

**Step 3: Commit**

```bash
git add app/dashboard.py
git commit -m "Simplify dashboard: 5 tabs, remove sentiment and mood, add verified insights"
```

---

## Task 10: Expand SQL Queries

**Files:**
- Modify: `sql/queries.sql`

**Changes needed:**
1. Remove any queries referencing sentiment or mood tables
2. Add more BI-relevant queries that demonstrate SQL proficiency:
   - Engagement risk by segment (GROUP BY with window functions)
   - Weekly engagement trends (time-series aggregation)
   - Top/bottom users by recovery (ranking)
   - Data quality summary (completeness percentages)
   - Segment comparison with statistical summaries

**Step 1: Rewrite sql/queries.sql**

Keep the existing 4 queries (they're accurate) and add:

```sql
-- 5. Engagement risk distribution by segment
SELECT
    s.segment_label,
    r.risk_tier,
    COUNT(*) AS n_users,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (PARTITION BY s.segment_label), 1) AS pct_of_segment
FROM user_segments s
JOIN engagement_risk_scores r ON s.user_id = r.user_id
GROUP BY s.segment_label, r.risk_tier
ORDER BY s.segment_label, r.risk_tier;


-- 6. Weekly engagement trends (time-series for dashboard)
SELECT
    DATE_TRUNC('week', date::date) AS week_start,
    COUNT(DISTINCT user_id) AS active_users,
    AVG(data_completeness_pct) AS avg_completeness,
    AVG(engagement_score) AS avg_engagement,
    AVG(total_steps) AS avg_steps
FROM raw_daily_fitbit_sema
GROUP BY DATE_TRUNC('week', date::date)
ORDER BY week_start;


-- 7. Top and bottom users by recovery score (window function)
WITH ranked AS (
    SELECT
        user_id,
        recovery_score_avg,
        engagement_score_avg,
        sleep_hours_mean,
        ROW_NUMBER() OVER (ORDER BY recovery_score_avg DESC) AS recovery_rank,
        NTILE(4) OVER (ORDER BY recovery_score_avg DESC) AS recovery_quartile
    FROM user_features
)
SELECT *
FROM ranked
WHERE recovery_rank <= 10 OR recovery_rank > (SELECT MAX(recovery_rank) - 10 FROM ranked)
ORDER BY recovery_rank;


-- 8. Data quality summary per sensor
SELECT
    'resting_hr' AS sensor,
    ROUND(COUNT(resting_hr) * 100.0 / COUNT(*), 1) AS coverage_pct
FROM raw_daily_fitbit_sema
UNION ALL
SELECT 'hrv_ms', ROUND(COUNT(hrv_ms) * 100.0 / COUNT(*), 1)
FROM raw_daily_fitbit_sema
UNION ALL
SELECT 'sleep_hours', ROUND(COUNT(sleep_hours) * 100.0 / COUNT(*), 1)
FROM raw_daily_fitbit_sema
UNION ALL
SELECT 'fitbit_stress_score', ROUND(COUNT(fitbit_stress_score) * 100.0 / COUNT(*), 1)
FROM raw_daily_fitbit_sema
UNION ALL
SELECT 'spo2_pct', ROUND(COUNT(spo2_pct) * 100.0 / COUNT(*), 1)
FROM raw_daily_fitbit_sema
ORDER BY coverage_pct DESC;


-- 9. Segment comparison with key metrics
SELECT
    s.segment_label,
    COUNT(*) AS n_users,
    ROUND(AVG(u.recovery_score_avg), 1) AS avg_recovery,
    ROUND(AVG(u.engagement_score_avg), 1) AS avg_engagement,
    ROUND(AVG(u.sleep_hours_mean), 1) AS avg_sleep_hours,
    ROUND(AVG(u.total_steps_mean), 0) AS avg_daily_steps,
    ROUND(AVG(u.wear_compliance_pct), 1) AS avg_wear_compliance,
    ROUND(AVG(CASE WHEN u.disengagement_flag = 1 THEN 1.0 ELSE 0.0 END) * 100, 1) AS disengagement_pct
FROM user_features u
JOIN user_segments s ON u.user_id = s.user_id
GROUP BY s.segment_label
ORDER BY avg_recovery DESC;
```

**Step 2: Commit**

```bash
git add sql/queries.sql
git commit -m "Expand SQL with BI queries: window functions, time-series, data quality"
```

---

## Task 11: Rewrite Executive Summary

**Files:**
- Rewrite: `deliverables/executive_summary.md`

**Problem:** Current file is a draft template with "(example)" placeholders, WHOOP branding, fabricated claims about mood prediction and sentiment.

**Step 1: Write new executive_summary.md**

```markdown
# Wearable Health Analytics — Executive Summary

## Dataset
71 Fitbit users tracked over several months (LifeSnaps academic dataset). 7,410 daily records covering heart rate, HRV, sleep architecture, activity, stress scores, mood surveys, and personality assessments. Sensor coverage varies: activity 65-96%, resting HR 60-65%, sleep 48%, HRV 33%, stress 25%.

## Key Findings

### 1. Recovery Score Drivers
A composite recovery score (0-100) was engineered from HRV, sleep hours, and resting heart rate. The population average was **38.7/100**, consistent with a general (non-athlete) population.

Top correlates of higher recovery:
- Sleep duration (r = 0.24) — the strongest modifiable driver
- Daily step count (r = 0.21)
- Positive affect (r = 0.15)

*Note: All correlations are weak-to-moderate. Recovery is multifactorial.*

### 2. User Segments
K-means clustering (k=4, silhouette = 0.182) identified four behavioral groups:

| Segment | % of Users | Key Characteristics |
|---------|-----------|-------------------|
| Low Engagement | 65% | Lowest engagement and recovery scores |
| Well Recovered | 20% | Highest recovery, balanced lifestyle |
| Inconsistent | 10% | Mid-range metrics, variable patterns |
| Active but Recovering | 6% | Most active (15K steps/day) but lowest recovery |

### 3. Engagement & Retention Risk
- **46.5%** of users showed disengagement signals (engagement dropped >50% vs baseline)
- Risk tier breakdown: 33 low, 16 medium, 22 high risk
- The Low Engagement segment contains the highest concentration of at-risk users

## Recommendations

1. **Sleep hygiene programs** — strongest lever for improving recovery scores
2. **Segment-based engagement** — Low Engagement users (65%) need simplified onboarding and re-engagement nudges; Active but Recovering users may benefit from recovery-focused coaching
3. **Data quality investment** — HRV (33% coverage) and stress (25%) are too sparse for reliable individual-level insights; improving sensor compliance would unlock better analytics
4. **Cautious feature deployment** — weak cluster separation and small sample size (n=71) mean these segments should be validated on larger populations before production use

## Limitations
- Small sample (71 users) from an academic study, not production data
- Sensor sparsity means recovery score relies heavily on sleep and resting HR (HRV missing 67% of the time)
- Correlational findings only — no causal claims
- Clustering is exploratory with weak separation (silhouette = 0.182)
```

**Step 2: Commit**

```bash
git add deliverables/executive_summary.md
git commit -m "Rewrite executive summary with verified statistics and honest limitations"
```

---

## Task 12: Rewrite Project Overview

**Files:**
- Rewrite: `deliverables/project_overview.md`

**Problems to fix:**
- Remove all "6 Core Analyses" — now 4 (recovery, segmentation, engagement, insights)
- Remove mood prediction section
- Remove sentiment analysis section
- Remove "Kaplan-Meier" and "survival analysis" references
- Remove "gradual decay / sudden drop" claims
- Fix segment descriptions to match new labels
- Fix "High Performer: high recovery" → new accurate labels
- Remove "weighted by data availability" recovery claim
- Remove all WHOOP references
- Remove "multiple ML techniques" portfolio framing — reframe for BI
- Update "One-Line Summary"

**Step 1: Write new project_overview.md**

Restructure around 4 analyses: Recovery Engineering, User Segmentation, Engagement Risk, Executive Insights. Frame for Senior BI Analyst — emphasize data quality assessment, business segmentation, stakeholder deliverables, SQL.

**Step 2: Commit**

```bash
git add deliverables/project_overview.md
git commit -m "Rewrite project overview: accurate claims, BI framing, no fabricated data references"
```

---

## Task 13: Rewrite README.md

**Files:**
- Rewrite: `README.md`

**Changes:**
1. Title: "Wearable Health Analytics"
2. Description: BI analytics platform built on the LifeSnaps Fitbit dataset, demonstrating the analytics a health wearable company would use to understand user behavior and reduce churn
3. Remove all scraping references, PRAW setup, sentiment notebook
4. Update notebook list to 01-05
5. Update dashboard tabs to 5
6. Remove mood prediction and sentiment from deliverables description
7. Add "Data Source" section crediting LifeSnaps dataset
8. Add "Limitations" section
9. Update project structure to reflect deleted files

**Step 1: Write new README.md**

**Step 2: Commit**

```bash
git add README.md
git commit -m "Rebrand to Wearable Health Analytics with accurate project description"
```

---

## Task 14: Rename Repository Directory

**Files:**
- Rename: project root directory from `whoop-health-intelligence` to `wearable-health-analytics`

**Step 1: Rename the directory**

```bash
cd /Users/shrutimanohar/Developer
mv whoop-health-intelligence wearable-health-analytics
cd wearable-health-analytics
```

**Step 2: Update any internal path references**

Check for hardcoded paths in notebooks (the ROOT path resolution uses `Path(__file__).resolve().parents[1]` which is relative, so dashboard.py is fine). Check `.claude/` settings if any reference the old name.

**Step 3: If using GitHub, rename the remote**

```bash
# If a remote exists:
# gh repo rename wearable-health-analytics
```

**Step 4: Commit**

No git commit needed for directory rename — it's outside the repo.

---

## Task 15: Final Verification

**Step 1: Run all notebooks in sequence**

```bash
cd /Users/shrutimanohar/Developer/wearable-health-analytics
source .venv/bin/activate
for nb in notebooks/01_eda.ipynb notebooks/02_cleaning.ipynb notebooks/03_segmentation.ipynb notebooks/04_engagement_retention.ipynb notebooks/05_insights.ipynb; do
    echo "Running $nb..."
    jupyter nbconvert --to notebook --execute "$nb" --output "$(basename $nb)" --ExecutePreprocessor.timeout=300
done
```

**Step 2: Run the dashboard**

```bash
streamlit run app/dashboard.py
```

Verify all 5 tabs render without errors.

**Step 3: Grep for remaining issues**

```bash
# Check for any remaining WHOOP references
grep -ri "whoop" --include="*.py" --include="*.md" --include="*.sql" .
grep -ri "whoop" notebooks/*.ipynb

# Check for sentiment/mood/reddit references
grep -ri "sentiment\|reddit\|mood_prediction\|scrape" --include="*.py" --include="*.md" --include="*.sql" .

# Check for fabricated claims
grep -ri "gradual.decay\|sudden.drop\|kaplan.meier\|survival.analysis" --include="*.py" --include="*.md" --include="*.sql" .
grep -ri "weighted by data availability" --include="*.py" --include="*.md" .
```

All greps should return zero results.

**Step 4: Final commit**

```bash
git add -A
git commit -m "Final verification: all notebooks run, dashboard renders, no stale references"
```

---

## Execution Order Summary

| Task | Description | Depends On |
|------|------------|-----------|
| 1 | Delete fabricated content | — |
| 2 | Clean requirements.txt | — |
| 3 | Fix notebook 01 (EDA) | — |
| 4 | Fix notebook 02 (Cleaning) | — |
| 5 | Fix notebook 03 (Segmentation) | Task 4 (needs clean user_features.csv) |
| 6 | Rewrite notebook 04 (Engagement) | Task 5 (needs new segment labels) |
| 7 | Rewrite notebook 05 (Insights) | Tasks 5, 6 (needs all processed data) |
| 8 | Delete stale processed files | Task 7 |
| 9 | Rewrite dashboard | Tasks 5, 6, 7 (needs final data) |
| 10 | Expand SQL | — |
| 11 | Rewrite executive summary | Tasks 5, 6, 7 (needs verified numbers) |
| 12 | Rewrite project overview | Task 11 |
| 13 | Rewrite README | Task 12 |
| 14 | Rename directory | Task 13 |
| 15 | Final verification | All tasks |

**Parallelizable:** Tasks 1-4 and 10 can run simultaneously. Tasks 5 → 6 → 7 are sequential. Tasks 11 → 12 → 13 are sequential. Task 9 depends on 7. Task 15 is last.
