# Wearable Health Analytics — Project Overview

## What is this project?

A **BI analytics portfolio project** built on the LifeSnaps Fitbit dataset, demonstrating the kind of analytical work a Senior BI Analyst would do at a health wearable company — understanding user behavior, assessing data quality, building segments, and producing stakeholder-ready deliverables.

The core question: **"How can a wearable company use its own sensor data to understand user behavior, identify at-risk users, and make data-driven product decisions?"**

---

## The Data

**Dataset: LifeSnaps** — a real academic research dataset from a 2022 study where 71 participants wore Fitbit devices continuously for several months.

Daily measurements per user:
- **Heart rate** (resting HR throughout the day)
- **HRV** (Heart Rate Variability — autonomic nervous system recovery indicator)
- **Sleep** (total hours, deep/REM/light/wake stage breakdown, efficiency)
- **Activity** (steps, calories, active minutes by intensity zone)
- **SpO2** (blood oxygen saturation)
- **Skin temperature and respiratory rate**
- **Fitbit stress score**
- **SEMA3 mood surveys** — self-reported mood and context
- **Personality assessments** — Big Five (OCEAN), anxiety (STAI), affect (PANAS), exercise motivation

**Scale:** 7,410 daily rows × 62 columns across 71 users.

**Honest caveat:** Sensor coverage varies significantly — HRV 33%, sleep 48%, stress 25%, activity 65–96%. The project accounts for this rather than treating the data as complete.

---

## The 4 Core Analyses

### 1. Recovery Score Engineering
**What:** A composite daily score (0–100) combining HRV, sleep hours, and resting heart rate (z-scored and averaged; missing values imputed to population mean, z=0).

**Key finding:** Population average recovery was **38.7/100** — consistent with a general (non-athlete) population.

**BI value:** Demonstrates feature engineering from sparse sensor data, including explicit handling of missingness and honest documentation of formula limitations.

---

### 2. User Segmentation
**What:** K-means clustering (k=4) grouped 71 users into behavioral profiles using biometrics, engagement patterns, and personality scores.

| Segment | Users | Key Characteristics |
|---------|-------|-------------------|
| Low Engagement | 65% | Lowest engagement and recovery scores |
| Well Recovered | 20% | Highest recovery, balanced lifestyle |
| Inconsistent | 10% | Mid-range metrics, variable patterns |
| Active but Recovering | 6% | Most active (15K steps/day), lowest recovery — possible overtraining |

**Caveat:** Silhouette score = 0.182 — weak cluster separation. Segments reflect behavioral tendencies, not rigid categories. Should be validated on larger populations before driving product decisions.

**BI value:** Segmentation enables personalized interventions — re-engagement nudges for Low Engagement users, recovery coaching for Active but Recovering users.

---

### 3. Engagement & Risk Analysis
**What:** Computed engagement risk scores for all 71 users based on wear compliance, engagement trend, and disengagement signals.

**Key findings:**
- 46.5% of users (33/71) showed disengagement signals
- Risk tier breakdown: 22 low, 30 medium, 19 high risk
- Low Engagement segment has the highest concentration of at-risk users

**BI value:** Risk scoring produces an actionable ranked list for re-engagement outreach, without requiring ML models.

---

### 4. Executive Insights
**What:** Synthesized findings into stakeholder-ready deliverables — recovery driver analysis, segment comparison, engagement risk distribution, honest data limitations, and business recommendations.

**Key findings:**
- Sleep duration is the strongest modifiable predictor of recovery (r = 0.24)
- Daily steps (r = 0.21) and positive affect (r = 0.15) also correlate with recovery
- All correlations are weak-to-moderate — recovery is multifactorial

---

## The Dashboard

A 5-tab interactive Streamlit web app for exploring findings without writing code.

**Tabs:** Executive Overview · Recovery & Sleep · Engagement & Retention · User Segments · Insights & Recommendations

---

## SQL Portfolio

`sql/queries.sql` contains 9 production-style queries demonstrating:
- Aggregation and feature engineering (user-level summaries)
- Window functions (`ROW_NUMBER`, `NTILE`, `OVER PARTITION BY`)
- Time-series aggregation (weekly engagement trends)
- Data quality reporting (sensor coverage by column)
- Segment comparison with statistical summaries

---

## Why This Project Matters for BI

- Works with **real, incomplete, messy data** — not a pre-cleaned Kaggle dataset
- Explicitly documents **data quality** (coverage percentages, silhouette scores, correlation strength)
- Demonstrates **honest analysis** — null findings and limitations are stated, not hidden
- Produces **stakeholder-ready deliverables**: dashboard, executive summary, SQL queries
- Covers the full BI workflow: data assessment → cleaning → feature engineering → segmentation → risk scoring → reporting

---

## One-Line Summary

> *"BI analytics platform on real Fitbit sensor data (71 users, 7,410 records) covering recovery scoring, behavioral segmentation, engagement risk analysis, and stakeholder reporting — deployed as an interactive dashboard with supporting SQL and executive documentation."*
