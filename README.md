# Credit Card Customer Analytics & Campaign Optimization Dashboard

Production-style Python project for customer portfolio analytics, churn
diagnostics, marketing campaign simulation, opportunity sizing, SQL analysis,
and an interactive Plotly Dash dashboard.

## Project Structure

```text
credit_card_analytics/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── src/
│   ├── data_ingestion.py
│   ├── data_quality.py
│   ├── eda.py
│   ├── campaign_analysis.py
│   ├── opportunity_sizing.py
│   └── dashboard.py
├── reports/
├── requirements.txt
└── README.md
```

## Data Source

The pipeline uses the Kaggle dataset
[Credit Card customers by sakshigoyal7](https://www.kaggle.com/datasets/sakshigoyal7/credit-card-customers).
If Kaggle credentials are unavailable, the ingestion layer creates a synthetic
dataset with the same schema so every downstream step still runs.

## How to Run

```bash
cd credit_card_analytics
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/dashboard.py
```

Open the dashboard at [http://127.0.0.1:8050](http://127.0.0.1:8050).

To enable Kaggle download, configure either environment variables or
`~/.kaggle/kaggle.json` before running:

```bash
export KAGGLE_USERNAME="your_username"
export KAGGLE_KEY="your_api_key"
```

## Pipeline Outputs

- `data/processed/credit_card_customers_processed.csv`
- `data/processed/credit_card_customers.sqlite`
- `data/processed/customer_segments.csv`
- `reports/data_quality_report.html`
- `reports/customer_segment_summary.csv`
- `reports/churn_vs_active_comparison.png`
- `reports/correlation_heatmap.png`
- `reports/key_metric_distributions.png`
- `reports/customer_segment_mix.png`
- `reports/campaign_customer_level.csv`
- `reports/campaign_performance_summary.csv`
- `reports/campaign_pre_post_impact.png`
- `reports/opportunity_sizing.csv`
- `reports/opportunity_sizing_scenarios.png`
- `reports/analytical_queries.sql`
- `reports/sql_result_*.csv`
- `reports/pipeline.log`

## Dashboard Tabs

- Portfolio Overview: portfolio mix, age distribution, and spend vs limit
- Churn Analysis: churn rate, inactivity, relationship depth, and behavior
- Campaign Impact: high-value targeting simulation and estimated P&L
- Opportunity Sizing: 10%, 20%, and 30% churn reduction scenarios

Global filters are available for Gender, Income Category, and Card Category.

## SQL Layer

The ingestion script loads the processed data into SQLite using SQLAlchemy and
writes five analytical SQL queries:

1. Churn rate by income bracket
2. Top 10% customers by transaction volume
3. Monthly transaction trend using `Months_on_book` as the tenure proxy
4. Credit utilization by card category
5. Customer LTV approximation

## Key Insights to Review

The generated reports are designed to surface:

- Churn concentration by income tier, inactivity, and relationship depth
- High-value customer segments based on transaction behavior and credit limits
- Revenue uplift and estimated ROI from targeting the top transaction quartile
- Financial upside from reducing attrition by 10%, 20%, and 30%
- Utilization and portfolio quality differences across card categories

## Screenshots

Run `python src/dashboard.py`, open the local dashboard, and capture the four
tabs after the pipeline finishes. Static chart outputs are also saved in
`reports/` for documentation and presentation use.
