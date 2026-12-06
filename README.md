# U.S. College Degree ROI & Student Debt Payback Calculator

**Course:** DATA 3125 — Data Science Fundamentals (Fall 2026)  
**Author:** Temirlan Argynbay  
**Data Sources:** U.S. Department of Education College Scorecard (Field of Study & Institution datasets) and U.S. Bureau of Labor Statistics (CPI-U Annual Averages)

---

## Overview

Evaluating the financial return on investment (ROI) of a U.S. Bachelor's degree requires looking past headline tuition to measure student borrowing, early-career earnings, institutional control, and academic field. This project builds a reproducible data science pipeline to estimate federal student loan payback timelines, test whether private nonprofit institutions deliver an adjusted earnings premium, track historical cohort trends, and predict post-graduation financial risk using strictly pre-graduation features.

### Research Questions

1. **Loan Payback Timeline:** How many years does it take a typical Bachelor's degree graduate to fully pay off their median federal student loan balance?
2. **Private vs. Public Earnings Premium:** Once adjusted for net tuition cost, graduation debt load, and state, do private nonprofit universities yield a statistically significant 4-year earnings premium compared to public state universities within STEM, Business, and Humanities?
3. **Cohort Trends & 3-Year Forecast:** How have the median Debt-to-Starting-Salary ratio and inflation-adjusted Year-1 earnings evolved across graduation cohorts, and what is the projected 3-year trend for payback periods?
4. **Predictive Modeling & Risk Classification:** Can a degree program's 4-year median earnings be accurately predicted—and "High Debt-to-Income Risk" programs (median debt > Year-1 earnings) reliably classified—using only pre-graduation institutional and academic features?

---

## Repository Structure

```text
.
├── README.md                                  # Project documentation and setup guide
├── Codes/
│   └── IP_ROI.ipynb                           # End-to-end Jupyter Notebook analysis
├── Data/
│   ├── Most-Recent-Cohorts-Field-of-Study.csv # Program-level Scorecard data (or sample)
│   ├── Most-Recent-Cohorts-Institution.csv    # Institution-level Scorecard data (or sample)
│   └── FieldOfStudyData*_PP.csv               # Historical cohort archives (or samples)
├── Graph/
│   ├── Q1_loan_payback.png                    # Payback histogram & sensitivity heatmap
│   ├── Q2_adjusted_premium.png                # Adjusted 4-year earnings premium (95% CI)
│   ├── Q3_cohort_trends.png                   # Historical DTI, real earnings & 3-year forecast
│   └── Q4_model_performance.png               # Actual vs. predicted earnings, ROC & PR curves
└── Report/
    ├── Final_Report.docx                      # Final IMRAD report (Word format)
    └── Final_Report.pdf                       # Final IMRAD report (PDF format)
```

> **Note on Data Files:** Full College Scorecard CSV archives may exceed GitHub's single-file size limit. Where applicable, `Data/` contains truncated sample files for reference; the complete datasets can be downloaded directly from the [U.S. Department of Education College Scorecard portal](https://collegescorecard.ed.gov/data/).

---

## Datasets & Feature Engineering

- **Data Merging:** Left-joins program-level outcomes (`Most-Recent-Cohorts-Field-of-Study.csv`) with deduplicated school-level records (`Most-Recent-Cohorts-Institution.csv`) on `UNITID`, and parses historical `FieldOfStudyData*_PP.csv` files for cohort tracking.
- **Data Cleaning & Preprocessing:** Converts privacy-suppressed strings (e.g., `"PS"`) to `NaN`, filters strictly to Bachelor's degree programs (`CREDDESC`), and applies in-fold median imputation and `StandardScaler` normalization inside cross-validation to prevent data leakage.
- **Engineered Features:**
  - `major_group`: Maps 2-digit `CIPCODE` values into `STEM`, `Business`, `Humanities`, and `Other`.
  - `control_group`: Standardizes institutional ownership into `Public`, `Private nonprofit`, and `Private for-profit`.
  - `net_price`: Combines public (`NPT4_PUB`) and private (`NPT4_PRIV`) net price metrics.
  - `debt_to_salary` & `payback_years`: Ratio of median federal debt to Year-1 earnings and exact amortization payoff timeline.
  - `debt_2024` & `earn_2024`: CPI-U inflation-adjusted figures normalized to 2024 USD (2014–2024).
  - `high_debt_risk`: Binary classification target equal to `1` when `debt_median > earnings_1yr`.

---

## Methodology

| Analysis | Quantitative Method & Tools | Design & Validation |
| :--- | :--- | :--- |
| **Q1: Payback Calculator** | Closed-form loan amortization: $n = \frac{\ln(P / (P - rB))}{\ln(1 + r)}$ (`numpy`, `pandas`, `seaborn`) | Baseline of 5.5% annual interest and 10% gross salary allocation; flags non-amortizing loans ($P \le rB$); evaluated across a 3×3 sensitivity grid of interest rates (3.0%, 5.5%, 8.0%) and salary shares (5%, 10%, 15%). |
| **Q2: Institutional Premium** | Multiple OLS regression (`statsmodels`) stratified by major (`STEM`, `Business`, `Humanities`) | Controls for `net_price`, `debt_median`, and state fixed effects `C(state)`; reports adjusted dollar differences, 95% confidence intervals, and Holm-adjusted $p$-values. |
| **Q3: Cohort Trends** | CPI-U deflation to 2024 USD + log-linear trend regression (`scipy.stats.linregress`) | Uses strictly comparable cohort definitions (`EARN_MDN_1YR` and median debt); models $\ln(\text{payback})$ over time to project 3 years ahead. |
| **Q4: Predictive Modeling** | Regression (Ridge, Random Forest, XGBoost) & Classification (Logistic Regression, Random Forest, XGBoost) via `scikit-learn` & `xgboost` | Strictly pre-graduation predictors (`admission_rate`, `tuition_in_state`, `major_group`, `control_group`, `state`); 5-fold `GroupKFold` grouped by `UNITID` to prevent university-level leakage; balanced class weights / `scale_pos_weight` for imbalance; evaluated on RMSE, MAE, $R^2$, ROC-AUC, PR-AUC, and F1-Score. |

---

## Key Results

- **Q1 — Loan Payback Timeline:** Across **21,363** usable Bachelor's programs, median student loan debt is **$23,000** and median Year-1 earnings are **$45,736** (median Debt-to-Salary ratio of **0.48**). Under baseline repayment (5.5% interest, 10% salary share), median payoff takes **5.73 years**, with only **0.02%** of programs failing to amortize. Payment share outweighs interest rate: allocating **15%** of salary cuts median payoff to **3.42–3.85 years**, while dropping to **5%** stretches payoff to **11.50–14.13 years**.
- **Q2 — Private vs. Public Earnings Premium:** After controlling for net tuition cost, debt, and state, private nonprofit universities do **not** produce a statistically significant 4-year earnings premium over public universities:
  - **STEM ($n = 4,224$):** $-\$1,140$ difference ($p = 0.534$, not significant).
  - **Business ($n = 3,221$):** $-\$3,724$ difference ($p = 0.001$, Holm-adjusted $p = 0.002$ — statistically significant public advantage).
  - **Humanities ($n = 2,675$):** $+\$1,586$ difference ($p = 0.080$, Holm-adjusted $p = 0.160$, not significant).
- **Q3 — Cohort Trends & Forecast:** Across the **3 comparable cohorts (2019, 2020, 2022)** from the historical archives, median Debt-to-Salary declined from **0.65** to **0.51**, real Year-1 earnings increased from **$45,862** to **$47,064** (2024 USD), and median payback dropped from **8.30** to **6.17 years**. A log-linear fit ($R^2 = 0.986$, $\approx -9.6\%$/year) projects exploratory median payback timelines of **5.62 years (2023)**, **5.08 years (2024)**, and **4.59 years (2025)**.
- **Q4 — Earnings & Risk Prediction:** Under 5-fold university-grouped cross-validation using strictly pre-graduation features, 4-year earnings regression achieves **RMSE = $15,874**, **MAE = $11,582**, and **$R^2 = 0.422$**, while High Debt-to-Income Risk classification achieves **ROC-AUC = 0.915** and **PR-AUC = 0.372**.

---

## How to Run

### 1. Prerequisites

Install Python 3.9+ and the required packages:

```bash
pip install numpy pandas matplotlib seaborn statsmodels scipy scikit-learn xgboost
```

### 2. Data Setup

1. Download the Field of Study, Institution, and historical `FieldOfStudyData*_PP.csv` files from the [U.S. Department of Education College Scorecard](https://collegescorecard.ed.gov/data/).
2. Place the CSV files into the `Data/` directory.

### 3. Run the Notebook

1. Open `Codes/IP_ROI.ipynb` in Jupyter Notebook or Google Colab.
2. Update `DATA_DIR` to point to your `Data/` folder and `OUTPUT_DIR` to `Graph/`.
3. Select **Kernel → Restart & Run All** to reproduce all tables, model metrics, and exported charts (`Q1_loan_payback.png` through `Q4_model_performance.png`).

---

## Future Work

- Incorporate graduation and completion rates to capture non-completion debt risk.
- Extend the analysis to graduate, master's, and professional degree programs.
- Integrate regional cost-of-living indices (e.g., BEA Regional Price Parities) to compare real purchasing power across states.

---

## References

[1] U.S. Department of Education, "College Scorecard Data," *U.S. Department of Education*. [Online]. Available: https://collegescorecard.ed.gov/data/  
[2] U.S. Bureau of Labor Statistics, "Consumer Price Index for All Urban Consumers (CPI-U), Annual Averages 2014–2024," *U.S. Department of Labor*.
