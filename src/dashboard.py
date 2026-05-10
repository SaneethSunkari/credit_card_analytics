"""Interactive Plotly Dash dashboard and end-to-end pipeline runner."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
from dash import Dash, Input, Output, dcc, html

if __package__ in {None, ""}:  # pragma: no cover - direct script execution path
    sys.path.append(str(Path(__file__).resolve().parent))
    from campaign_analysis import CampaignAnalyzer
    from data_ingestion import (
        PROCESSED_DIR,
        REPORTS_DIR,
        DataIngestor,
        configure_logging,
    )
    from data_quality import DataQualityChecker
    from eda import DataExplorer
    from opportunity_sizing import OpportunitySizer
else:  # pragma: no cover - package import path
    from .campaign_analysis import CampaignAnalyzer
    from .data_ingestion import (
        PROCESSED_DIR,
        REPORTS_DIR,
        DataIngestor,
        configure_logging,
    )
    from .data_quality import DataQualityChecker
    from .eda import DataExplorer
    from .opportunity_sizing import OpportunitySizer


LOGGER = logging.getLogger(__name__)


def run_full_pipeline() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run ingestion, quality, EDA, campaign, and sizing workflows."""
    configure_logging()
    LOGGER.info("Starting full credit card analytics pipeline.")
    ingestion_result = DataIngestor().run()
    dataframe = ingestion_result.dataframe

    DataQualityChecker(dataframe).generate_html_report()
    DataExplorer(dataframe).run()
    campaign_result = CampaignAnalyzer(dataframe).run()
    opportunity_result = OpportunitySizer(dataframe).run()

    LOGGER.info("Full pipeline complete.")
    return dataframe, campaign_result.customer_level, opportunity_result.sizing_table


def load_existing_or_run_pipeline() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load prior outputs when present; otherwise run the full pipeline."""
    data_path = PROCESSED_DIR / "credit_card_customers_processed.csv"
    campaign_path = REPORTS_DIR / "campaign_customer_level.csv"
    sizing_path = REPORTS_DIR / "opportunity_sizing.csv"
    required_paths = [data_path, campaign_path, sizing_path]
    if all(path.exists() for path in required_paths):
        LOGGER.info("Loading existing pipeline outputs.")
        return (
            pd.read_csv(data_path),
            pd.read_csv(campaign_path),
            pd.read_csv(sizing_path),
        )
    return run_full_pipeline()


def build_dashboard_app(
    dataframe: pd.DataFrame,
    campaign_data: pd.DataFrame,
    sizing_table: pd.DataFrame,
) -> Dash:
    """Create the Dash app with tabs, KPI cards, and filtered charts."""
    app = Dash(__name__)
    app.title = "Credit Card Customer Analytics"

    filter_style = {
        "minWidth": "220px",
        "flex": "1",
    }
    app.layout = html.Div(
        style={
            "fontFamily": "Inter, Arial, sans-serif",
            "background": "#f7f9fc",
            "minHeight": "100vh",
            "padding": "24px",
            "color": "#172b4d",
        },
        children=[
            html.H1(
                "Credit Card Customer Analytics & Campaign Optimization",
                style={"marginBottom": "8px"},
            ),
            html.Div(
                style={
                    "display": "flex",
                    "gap": "16px",
                    "flexWrap": "wrap",
                    "margin": "18px 0",
                },
                children=[
                    html.Div(
                        style=filter_style,
                        children=[
                            html.Label("Gender"),
                            dcc.Dropdown(
                                id="gender-filter",
                                options=_dropdown_options(dataframe, "Gender"),
                                multi=True,
                                placeholder="All genders",
                            ),
                        ],
                    ),
                    html.Div(
                        style=filter_style,
                        children=[
                            html.Label("Income Category"),
                            dcc.Dropdown(
                                id="income-filter",
                                options=_dropdown_options(
                                    dataframe,
                                    "Income_Category",
                                ),
                                multi=True,
                                placeholder="All income categories",
                            ),
                        ],
                    ),
                    html.Div(
                        style=filter_style,
                        children=[
                            html.Label("Card Category"),
                            dcc.Dropdown(
                                id="card-filter",
                                options=_dropdown_options(dataframe, "Card_Category"),
                                multi=True,
                                placeholder="All card categories",
                            ),
                        ],
                    ),
                ],
            ),
            html.Div(id="kpi-cards"),
            dcc.Tabs(
                id="dashboard-tabs",
                value="overview",
                children=[
                    dcc.Tab(label="Portfolio Overview", value="overview"),
                    dcc.Tab(label="Churn Analysis", value="churn"),
                    dcc.Tab(label="Campaign Impact", value="campaign"),
                    dcc.Tab(label="Opportunity Sizing", value="opportunity"),
                ],
            ),
            html.Div(id="tab-content", style={"marginTop": "18px"}),
        ],
    )

    @app.callback(
        Output("kpi-cards", "children"),
        Output("tab-content", "children"),
        Input("gender-filter", "value"),
        Input("income-filter", "value"),
        Input("card-filter", "value"),
        Input("dashboard-tabs", "value"),
    )
    def update_dashboard(
        genders: list[str] | None,
        incomes: list[str] | None,
        cards: list[str] | None,
        active_tab: str,
    ) -> tuple[Any, Any]:
        filtered = filter_dataframe(dataframe, genders, incomes, cards)
        filtered_campaign = filter_dataframe(campaign_data, genders, incomes, cards)
        kpis = build_kpi_cards(filtered)
        content = build_tab_content(
            active_tab=active_tab,
            dataframe=filtered,
            campaign_data=filtered_campaign,
            sizing_table=sizing_table,
        )
        return kpis, content

    return app


def _dropdown_options(dataframe: pd.DataFrame, column: str) -> list[dict[str, str]]:
    """Build sorted Dash dropdown options from a categorical column."""
    values = sorted(dataframe[column].dropna().astype(str).unique())
    return [{"label": value, "value": value} for value in values]


def filter_dataframe(
    dataframe: pd.DataFrame,
    genders: list[str] | None,
    incomes: list[str] | None,
    cards: list[str] | None,
) -> pd.DataFrame:
    """Apply global dashboard filters."""
    filtered = dataframe.copy()
    if genders:
        filtered = filtered[filtered["Gender"].isin(genders)]
    if incomes:
        filtered = filtered[filtered["Income_Category"].isin(incomes)]
    if cards:
        filtered = filtered[filtered["Card_Category"].isin(cards)]
    return filtered


def build_kpi_cards(dataframe: pd.DataFrame) -> html.Div:
    """Create KPI cards for the selected customer portfolio."""
    total_customers = len(dataframe)
    churn_rate = (
        (dataframe["Attrition_Flag"] == "Attrited Customer").mean() * 100
        if total_customers
        else 0
    )
    avg_credit_limit = dataframe["Credit_Limit"].mean() if total_customers else 0
    avg_transaction = dataframe["Total_Trans_Amt"].mean() if total_customers else 0
    cards = [
        ("Total Customers", f"{total_customers:,.0f}"),
        ("Churn Rate", f"{churn_rate:.1f}%"),
        ("Avg Credit Limit", f"${avg_credit_limit:,.0f}"),
        ("Avg Transaction", f"${avg_transaction:,.0f}"),
    ]
    return html.Div(
        style={
            "display": "grid",
            "gridTemplateColumns": "repeat(auto-fit, minmax(190px, 1fr))",
            "gap": "14px",
            "margin": "18px 0",
        },
        children=[_kpi_card(label, value) for label, value in cards],
    )


def _kpi_card(label: str, value: str) -> html.Div:
    """Create a single KPI card."""
    return html.Div(
        style={
            "background": "#ffffff",
            "border": "1px solid #d9e2ec",
            "borderRadius": "8px",
            "padding": "16px",
            "boxShadow": "0 1px 2px rgba(16, 42, 67, 0.06)",
        },
        children=[
            html.Div(label, style={"fontSize": "13px", "color": "#52606d"}),
            html.Div(
                value,
                style={
                    "fontSize": "26px",
                    "fontWeight": "700",
                    "marginTop": "6px",
                },
            ),
        ],
    )


def build_tab_content(
    active_tab: str,
    dataframe: pd.DataFrame,
    campaign_data: pd.DataFrame,
    sizing_table: pd.DataFrame,
) -> html.Div:
    """Route the selected dashboard tab to its chart layout."""
    if dataframe.empty:
        return html.Div("No records match the selected filters.")
    if active_tab == "churn":
        return build_churn_tab(dataframe)
    if active_tab == "campaign":
        return build_campaign_tab(campaign_data)
    if active_tab == "opportunity":
        filtered_sizing = OpportunitySizer(dataframe).calculate_scenarios()
        return build_opportunity_tab(filtered_sizing)
    return build_overview_tab(dataframe, sizing_table)


def build_overview_tab(dataframe: pd.DataFrame, sizing_table: pd.DataFrame) -> html.Div:
    """Build portfolio overview charts."""
    del sizing_table
    scatter = px.scatter(
        dataframe,
        x="Credit_Limit",
        y="Total_Trans_Amt",
        color="Attrition_Flag",
        hover_data=["CLIENTNUM", "Income_Category", "Card_Category"],
        title="Credit Limit vs Transaction Amount",
    )
    age_hist = px.histogram(
        dataframe,
        x="Customer_Age",
        color="Attrition_Flag",
        nbins=35,
        title="Customer Age Distribution",
    )
    card_income = (
        dataframe.groupby(["Income_Category", "Card_Category"], observed=True)
        .size()
        .reset_index(name="customers")
    )
    card_bar = px.bar(
        card_income,
        x="Income_Category",
        y="customers",
        color="Card_Category",
        barmode="group",
        title="Customers by Income and Card Category",
    )
    return chart_grid([scatter, age_hist, card_bar])


def build_churn_tab(dataframe: pd.DataFrame) -> html.Div:
    """Build churn analysis charts."""
    churn_by_income = (
        dataframe.groupby("Income_Category", observed=True)
        .agg(
            customers=("CLIENTNUM", "count"),
            churn_rate=(
                "Attrition_Flag",
                lambda s: (s == "Attrited Customer").mean() * 100,
            ),
        )
        .reset_index()
    )
    income_fig = px.bar(
        churn_by_income,
        x="Income_Category",
        y="churn_rate",
        hover_data=["customers"],
        title="Churn Rate by Income Category",
    )
    inactive_fig = px.box(
        dataframe,
        x="Attrition_Flag",
        y="Months_Inactive_12_mon",
        color="Attrition_Flag",
        title="Months Inactive by Customer Status",
    )
    relationship_fig = px.scatter(
        dataframe,
        x="Total_Relationship_Count",
        y="Total_Trans_Ct",
        color="Attrition_Flag",
        size="Total_Trans_Amt",
        title="Relationship Depth vs Transaction Count",
    )
    return chart_grid([income_fig, inactive_fig, relationship_fig])


def build_campaign_tab(campaign_data: pd.DataFrame) -> html.Div:
    """Build campaign impact charts."""
    if campaign_data.empty:
        return html.Div("No campaign records match the selected filters.")

    grouped = (
        campaign_data.groupby("Is_Targeted_High_Value", observed=True)
        .agg(
            pre_campaign=("Pre_Campaign_Trans_Amt", "mean"),
            post_campaign=("Post_Campaign_Trans_Amt", "mean"),
            net_profit=("Estimated_Net_Profit", "sum"),
            customers=("CLIENTNUM", "count"),
        )
        .rename(index={False: "Control", True: "Targeted High Value"})
        .reset_index(names="group")
    )
    pre_post = grouped.melt(
        id_vars=["group", "customers"],
        value_vars=["pre_campaign", "post_campaign"],
        var_name="period",
        value_name="avg_transaction_amount",
    )
    impact_fig = px.bar(
        pre_post,
        x="group",
        y="avg_transaction_amount",
        color="period",
        barmode="group",
        hover_data=["customers"],
        title="Campaign Pre vs Post Transaction Behavior",
    )
    profit_fig = px.bar(
        grouped,
        x="group",
        y="net_profit",
        hover_data=["customers"],
        title="Estimated Net Profit by Campaign Group",
    )
    lift_fig = px.scatter(
        campaign_data,
        x="Pre_Campaign_Trans_Amt",
        y="Post_Campaign_Trans_Amt",
        color="Is_Targeted_High_Value",
        hover_data=["CLIENTNUM", "Income_Category", "Card_Category"],
        title="Customer-Level Pre vs Post Campaign Amount",
    )
    return chart_grid([impact_fig, profit_fig, lift_fig])


def build_opportunity_tab(sizing_table: pd.DataFrame) -> html.Div:
    """Build opportunity sizing charts."""
    retained_fig = px.bar(
        sizing_table,
        x="scenario",
        y="retained_customers",
        title="Retained Customers by Churn Reduction Scenario",
    )
    impact_long = sizing_table.melt(
        id_vars="scenario",
        value_vars=["annual_revenue_impact", "ltv_impact"],
        var_name="impact_metric",
        value_name="impact_value",
    )
    impact_fig = px.bar(
        impact_long,
        x="scenario",
        y="impact_value",
        color="impact_metric",
        barmode="group",
        title="Revenue and LTV Impact by Scenario",
    )
    return chart_grid([retained_fig, impact_fig])


def chart_grid(figures: list[Any]) -> html.Div:
    """Arrange Plotly figures in a responsive grid."""
    return html.Div(
        style={
            "display": "grid",
            "gridTemplateColumns": "repeat(auto-fit, minmax(420px, 1fr))",
            "gap": "18px",
        },
        children=[
            html.Div(
                style={
                    "background": "#ffffff",
                    "border": "1px solid #d9e2ec",
                    "borderRadius": "8px",
                    "padding": "10px",
                },
                children=dcc.Graph(figure=figure),
            )
            for figure in figures
        ],
    )


if __name__ == "__main__":
    try:
        data, campaign, sizing = run_full_pipeline()
        dashboard_app = build_dashboard_app(data, campaign, sizing)
        dashboard_app.run(host="127.0.0.1", port=8050, debug=False)
    except Exception as error:
        LOGGER.exception("Dashboard failed to start: %s", error)
        raise SystemExit(f"Dashboard failed to start: {error}") from error
