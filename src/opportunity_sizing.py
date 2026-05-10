"""Churn reduction opportunity sizing."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

try:
    from .data_ingestion import REPORTS_DIR
except ImportError:  # pragma: no cover - direct script execution fallback
    from data_ingestion import REPORTS_DIR


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class OpportunityAssumptions:
    """Financial assumptions for churn opportunity sizing."""

    revenue_rate: float = 0.018
    ltv_months: int = 36


@dataclass(frozen=True)
class OpportunityResult:
    """Opportunity sizing output artifacts."""

    sizing_table: pd.DataFrame
    sizing_path: Path
    chart_path: Path


class OpportunitySizer:
    """Model churn reduction scenarios and financial impact."""

    def __init__(
        self,
        dataframe: pd.DataFrame,
        reports_dir: Path = REPORTS_DIR,
        assumptions: OpportunityAssumptions | None = None,
    ) -> None:
        self.dataframe = dataframe.copy()
        self.reports_dir = reports_dir
        self.assumptions = assumptions or OpportunityAssumptions()
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def run(self) -> OpportunityResult:
        """Calculate scenarios, save table/chart, and return artifacts."""
        sizing_table = self.calculate_scenarios()
        sizing_path = self.reports_dir / "opportunity_sizing.csv"
        chart_path = self.plot_scenarios(sizing_table)
        sizing_table.to_csv(sizing_path, index=False)
        LOGGER.info("Opportunity sizing table saved to %s", sizing_path)
        return OpportunityResult(
            sizing_table=sizing_table,
            sizing_path=sizing_path,
            chart_path=chart_path,
        )

    def calculate_scenarios(
        self,
        churn_reduction_scenarios: tuple[float, ...] = (0.10, 0.20, 0.30),
    ) -> pd.DataFrame:
        """Calculate retained customers, revenue impact, and LTV impact."""
        df = self.dataframe.copy()
        churned = df[df["Attrition_Flag"] == "Attrited Customer"]
        churned_count = len(churned)
        if churned_count:
            avg_transaction_amount = float(churned["Total_Trans_Amt"].mean())
        else:
            avg_transaction_amount = float(df["Total_Trans_Amt"].mean())

        annual_revenue_per_retained_customer = (
            avg_transaction_amount * self.assumptions.revenue_rate
        )
        rows = []
        for scenario in churn_reduction_scenarios:
            retained_customers = int(round(churned_count * scenario))
            annual_revenue_impact = (
                retained_customers * annual_revenue_per_retained_customer
            )
            ltv_impact = annual_revenue_impact * (self.assumptions.ltv_months / 12)
            rows.append(
                {
                    "scenario": f"{int(scenario * 100)}% churn reduction",
                    "churn_reduction_pct": scenario,
                    "baseline_churned_customers": churned_count,
                    "retained_customers": retained_customers,
                    "annual_revenue_impact": round(annual_revenue_impact, 2),
                    "ltv_impact": round(ltv_impact, 2),
                }
            )
        return pd.DataFrame(rows)

    def plot_scenarios(self, sizing_table: pd.DataFrame) -> Path:
        """Save a bar chart comparing revenue and LTV impact by scenario."""
        melted = sizing_table.melt(
            id_vars="scenario",
            value_vars=["annual_revenue_impact", "ltv_impact"],
            var_name="impact_metric",
            value_name="impact_value",
        )
        plt.figure(figsize=(11, 6))
        sns.barplot(
            data=melted,
            x="scenario",
            y="impact_value",
            hue="impact_metric",
        )
        plt.title("Churn Reduction Opportunity Sizing")
        plt.ylabel("Estimated impact")
        plt.xlabel("Scenario")
        plt.tight_layout()
        output_path = self.reports_dir / "opportunity_sizing_scenarios.png"
        plt.savefig(output_path, dpi=160)
        plt.close()
        return output_path
