# Wearable Health Analytics — Executive Summary

## Dataset
71 Fitbit users tracked over several months (LifeSnaps academic dataset). 7,410 daily records covering heart rate, HRV, sleep architecture, activity, stress scores, mood surveys, and personality assessments. Sensor coverage varies: activity 65–96%, resting HR 60–65%, sleep 48%, HRV 33%, stress 25%.

## Key Findings

### 1. Recovery Score Drivers
A composite recovery score (0–100) was engineered from HRV, sleep hours, and resting heart rate (z-scored and averaged; missing values imputed to population mean). The population average was **38.7/100**, consistent with a general (non-athlete) population.

Top correlates of higher recovery:
- Sleep duration (r = 0.24) — the strongest modifiable driver
- Daily step count (r = 0.21)
- Positive affect (r = 0.15)

*Note: All correlations are weak-to-moderate. Recovery is multifactorial. HRV is excluded from this list as it is directly used in the recovery formula.*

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
- Risk tier breakdown: 22 low, 30 medium, 19 high risk
- The Low Engagement segment contains the highest concentration of at-risk users

## Recommendations

1. **Sleep hygiene programs** — strongest lever for improving recovery scores (r = 0.24)
2. **Segment-based engagement** — Low Engagement users (65%) need simplified onboarding and re-engagement nudges; Active but Recovering users may benefit from recovery-focused coaching
3. **Data quality investment** — HRV (33% coverage) and stress (25%) are too sparse for reliable individual-level insights; improving sensor compliance would unlock better analytics
4. **Cautious feature deployment** — weak cluster separation and small sample size (n=71) mean these segments should be validated on larger populations before production use

## Limitations
- Small sample (71 users) from an academic study, not production data
- Sensor sparsity means recovery score relies heavily on sleep and resting HR (HRV missing 67% of the time)
- Correlational findings only — no causal claims
- Clustering is exploratory with weak separation (silhouette = 0.182)
