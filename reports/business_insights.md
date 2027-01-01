# Netflix Content Success Analytics Engine — Executive Intelligence Briefing

## 1. Executive Catalog Snapshot
- **Catalog Size:** 8,790 titles (6,126 Movies, 2,664 TV Shows)
- **TV Show Multi-Season Renewal Rate:** 32.8%
- **Frontline Acquisition Rate (<=1 Yr Lag):** 55.0% (TV: 67.5% vs Movies: 49.6%)
- **Focused Single-Genre Titles:** 22.9% across 85 primary markets

## 2. Winning ML Models (Leak-Free Holdout Evaluation)
- **TV Show Multi-Season Renewal:** `Random Forest` — ROC-AUC `0.7527`, PR-AUC `0.5750`, F1 `0.5707`, Brier `0.1832`
- **Frontline Acquisition Strategy:** `HistGradientBoosting` — ROC-AUC `0.7792`, PR-AUC `0.8039`, F1 `0.7642`, Brier `0.1905`

## 3. Automated Business Insights & Strategic Recommendations

### 1. [High Impact] Canada TV series renew at 66.7% vs 12.3% for India
- **Domain:** Renewal Economics | **Key Metric:** `+54.4 pp spread` | **Impact Score:** `92.6/100`
- **Evidence:** Across markets with >=50 series, Canada (84 shows) achieves 66.7% multi-season renewal vs the 32.8% TV catalog average, while India (81 shows) sits at 12.3% due to single-season limited-run commissioning formats.
- **Recommendation:** Budget multi-year franchise reserves toward Canada & North American/UK serials, while structuring India & East Asian acquisitions as high-velocity limited-series slates.

### 2. [High Impact] Leak-free ML models reach 0.753 ROC-AUC on TV Renewal & 0.779 on Frontline Strategy
- **Domain:** ML Model Intelligence | **Key Metric:** `AUC 0.753 / 0.779` | **Impact Score:** `91.0/100`
- **Evidence:** Random Forest leads Track A (TV Show Multi-Season Renewal) with PR-AUC 0.575 (vs 0.328 base rate), while HistGradientBoosting leads Track B (Frontline Acquisition Strategy) with PR-AUC 0.804.
- **Recommendation:** Integrate pre-greenlight scoring into acquisition committee reviews to prioritize high-probability multi-season series and calibrate licensing terms for back-catalog titles.

### 3. [Strategic Opportunity] TV Shows lead frontline acquisition at 67.5% vs 49.6% for Movies
- **Domain:** Acquisition Velocity | **Key Metric:** `+17.9 pp TV lead` | **Impact Score:** `88.5/100`
- **Evidence:** Catalog-wide, 55.0% of titles arrive within 1 year of release, led by TV Shows (67.5%). Between 2015 and 2021, TV Show share of annual additions expanded from 31.7% to 33.7%.
- **Recommendation:** Continue shifting day-and-date original/exclusive commissioning capital toward serialized TV, while using Movies selectively for lower-cost back-catalog library depth.

### 4. [High Impact] Kids TV programming achieves 48.1% multi-season renewal (1.79x Teens TV)
- **Domain:** Genre & Maturity Mix | **Key Metric:** `48.1% Kids renewal` | **Impact Score:** `86.3/100`
- **Evidence:** Kids-rated series (464 shows across TV-Y/TV-Y7/TV-G) renew at 48.1%, substantially outperforming Teens (13+) at 26.8% and Adults (17+) at 32.4%.
- **Recommendation:** Prioritize animated & family IP with multi-season episode pipelines to anchor household retention and lower subscriber churn.

### 5. [Strategic Opportunity] Focused single-genre titles convert at 38.8% TV renewal (+7.6 pp vs multi-genre crossovers)
- **Domain:** Regional Strategy | **Key Metric:** `+7.6 pp renewal lift` | **Impact Score:** `84.0/100`
- **Evidence:** Focused single-genre titles (2,012 entries such as pure Stand-Up, Documentaries, and Kids' TV) achieve 38.8% TV renewal and 62.0% frontline freshness (+9.0 pp over multi-genre library titles at 53.0%).
- **Recommendation:** Avoid diluting flagship original series positioning with excessive secondary genre tags; anchor marketing around clear single-category identity.

### 6. [Strategic Opportunity] 'Kids' TV' delivers 50.7% TV renewal despite moderate volume (448 series)
- **Domain:** Genre & Maturity Mix | **Key Metric:** `50.7% renewal rate` | **Impact Score:** `82.0/100`
- **Evidence:** Compared against the 32.8% TV benchmark, 'Kids' TV' achieves 50.7% multi-season renewal and 60.7% frontline freshness across 448 catalog entries.
- **Recommendation:** Increase greenlight allocation for 'Kids' TV' slate projects where audience retention significantly outperforms catalog averages.

### 7. [Operational Risk] 90.7% of TV Shows lack director credits (vs 2.8% of Movies)
- **Domain:** Catalog Operations | **Key Metric:** `90.7% TV missing director` | **Impact Score:** `76.5/100`
- **Evidence:** Director metadata is absent on 2,415 of 2,664 TV series and 173 of 6,126 Movies, alongside 3.3% unattributed primary country records.
- **Recommendation:** Enforce showrunner/creator ingestion schemas at contract onboarding so talent-graph recommendation and predictive scoring pipelines capture full creative lineage.
