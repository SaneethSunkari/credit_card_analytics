"""Marketing campaign simulation and impact assessment."""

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
class CampaignAssumptions:
    """Financial assumptions for campaign sizing."""

    campaign_months: int = 3
    revenue_rate: float = 0.018
    cost_per_targeted_customer: float = 4.75
    active_customer_lift: float = 0.12
    attrited_customer_lift: float = 0.06


@dataclass(frozen=True)
class CampaignResult:
    """Campaign simulation output paths and customer-level data."""

    customer_level: pd.DataFrame
    summary: pd.DataFrame
    customer_level_path: Path
    summary_path: Path
    chart_path: Path


class CampaignAnalyzer:
    """Analyze a simulated high-value customer marketing campaign."""

    def __init__(
        self,
        dataframe: pd.DataFrame,
        reports_dir: Path = REPORTS_DIR,
        assumptions: CampaignAssumptions | None = None,
    ) -> None:
        self.dataframe = dataframe.copy()
        self.reports_dir = reports_dir
        self.assumptions = assumptions or CampaignAssumptions()
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def run(self) -> CampaignResult:
        """Run campaign simulation, save outputs, and return results."""
        customer_level = self.simulate_campaign()
        summary = self.summarize_campaign(customer_level)
        customer_level_path = self.reports_dir / "campaign_customer_level.csv"
        summary_path = self.reports_dir / "campaign_performance_summary.csv"
        chart_path = self.plot_campaign_impact(customer_level)
        customer_level.to_csv(customer_level_path, index=False)
        summary.to_csv(summary_path, index=False)
        LOGGER.info("Campaign summary saved to %s", summary_path)
        return CampaignResult(
            customer_level=customer_level,
            summary=summary,
            customer_level_path=customer_level_path,
            summary_path=summary_path,
            chart_path=chart_path,
        )

    def simulate_campaign(self) -> pd.DataFrame:
        """Simulate pre/post campaign transaction behavior.

        Months on book are used as the proxy for historical monthly transaction
        intensity. The campaign then estimates a three-month post-period lift
        for the top quartile of customers by transaction amount.
        """
        df = self.dataframe.copy()
        high_value_threshold = df["Total_Trans_Amt"].quantile(0.75)
        df["Is_Targeted_High_Value"] = df["Total_Trans_Amt"] >= high_value_threshold
        df["Estimated_Monthly_Trans_Amt"] = (
            df["Total_Trans_Amt"] / df["Months_on_book"].clip(lower=1)
        )
        df["Pre_Campaign_Trans_Amt"] = (
            df["Estimated_Monthly_Trans_Amt"] * self.assumptions.campaign_months
        )

        lift = pd.Series(0.0, index=df.index)
        active_target = (
            df["Is_Targeted_High_Value"]
            & (df["Attrition_Flag"] == "Existing Customer")
        )
        churned_target = (
            df["Is_Targeted_High_Value"]
            & (df["Attrition_Flag"] == "Attrited Customer")
        )
        lift.loc[active_target] = self.assumptions.active_customer_lift
        lift.loc[churned_target] = self.assumptions.attrited_customer_lift
        df["Campaign_Lift_Pct"] = lift
        df["Post_Campaign_Trans_Amt"] = df["Pre_Campaign_Trans_Amt"] * (1 + lift)
        df["Incremental_Trans_Amt"] = (
            df["Post_Campaign_Trans_Amt"] - df["Pre_Campaign_Trans_Amt"]
        )
        df["Revenue_Uplift"] = (
            df["Incremental_Trans_Amt"] * self.assumptions.revenue_rate
        )
        df["Campaign_Cost"] = df["Is_Targeted_High_Value"].astype(float) * (
            self.assumptions.cost_per_targeted_customer
        )
        df["Estimated_Net_Profit"] = df["Revenue_Uplift"] - df["Campaign_Cost"]
        money_columns = [
            "Estimated_Monthly_Trans_Amt",
            "Pre_Campaign_Trans_Amt",
            "Post_Campaign_Trans_Amt",
            "Incremental_Trans_Amt",
            "Revenue_Uplift",
            "Campaign_Cost",
            "Estimated_Net_Profit",
        ]
        df[money_columns] = df[money_columns].round(2)
        return df

    def summarize_campaign(self, customer_level: pd.DataFrame) -> pd.DataFrame:
        """Create a campaign performance summary table."""
        targeted = customer_level[customer_level["Is_Targeted_High_Value"]]
        total_cost = float(customer_level["Campaign_Cost"].sum())
        revenue_uplift = float(customer_level["Revenue_Uplift"].sum())
        net_profit = float(customer_level["Estimated_Net_Profit"].sum())
        roi = net_profit / total_cost if total_cost else 0.0
        summary_rows = [
            ("targeting_rule", "Top 25% by Total_Trans_Amt"),
            ("targeted_customers", len(targeted)),
            ("control_customers", len(customer_level) - len(targeted)),
            (
                "avg_pre_campaign_transaction_targeted",
                targeted["Pre_Campaign_Trans_Amt"].mean(),
            ),
            (
                "avg_post_campaign_transaction_targeted",
                targeted["Post_Campaign_Trans_Amt"].mean(),
            ),
            ("incremental_transaction_amount", targeted["Incremental_Trans_Amt"].sum()),
            ("estimated_revenue_uplift", revenue_uplift),
            ("campaign_cost", total_cost),
            ("estimated_net_profit", net_profit),
            ("estimated_roi", roi),
        ]
        return pd.DataFrame(summary_rows, columns=["metric", "value"])

    def plot_campaign_impact(self, customer_level: pd.DataFrame) -> Path:
        """Save a pre/post campaign comparison chart."""
        grouped = (
            customer_level.groupby("Is_Targeted_High_Value")
            .agg(
                pre_campaign=("Pre_Campaign_Trans_Amt", "mean"),
                post_campaign=("Post_Campaign_Trans_Amt", "mean"),
            )
            .rename(index={False: "Control", True: "Targeted High Value"})
            .reset_index(names="group")
        )
        melted = grouped.melt(
            id_vars="group",
            var_name="period",
            value_name="avg_transaction_amount",
        )
        plt.figure(figsize=(10, 6))
        sns.barplot(
            data=melted,
            x="group",
            y="avg_transaction_amount",
            hue="period",
        )
        plt.title("Simulated Campaign Impact: Pre vs Post")
        plt.tight_layout()
        output_path = self.reports_dir / "campaign_pre_post_impact.png"
        plt.savefig(output_path, dpi=160)
        plt.close()
        return output_path
