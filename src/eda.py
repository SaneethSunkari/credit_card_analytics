"""Exploratory data analysis and plot generation."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

try:
    from .data_ingestion import PROCESSED_DIR, REPORTS_DIR
except ImportError:  # pragma: no cover - direct script execution fallback
    from data_ingestion import PROCESSED_DIR, REPORTS_DIR


LOGGER = logging.getLogger(__name__)


class DataExplorer:
    """Create segmentation tables and exploratory plots."""

    def __init__(
        self,
        dataframe: pd.DataFrame,
        reports_dir: Path = REPORTS_DIR,
        processed_dir: Path = PROCESSED_DIR,
    ) -> None:
        self.dataframe = dataframe.copy()
        self.reports_dir = reports_dir
        self.processed_dir = processed_dir
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        sns.set_theme(style="whitegrid")

    def run(self) -> list[Path]:
        """Run all EDA artifacts and return plot paths."""
        self.create_customer_segments()
        plot_paths = [
            self.plot_churn_comparison(),
            self.plot_correlation_heatmap(),
            self.plot_distributions(),
            self.plot_segment_mix(),
        ]
        LOGGER.info("EDA complete. Generated %s plots.", len(plot_paths))
        return plot_paths

    def create_customer_segments(self) -> pd.DataFrame:
        """Build customer segmentation features and save segment summaries."""
        df = self.dataframe.copy()
        df["Age_Band"] = pd.cut(
            df["Customer_Age"],
            bins=[0, 35, 45, 55, 65, 120],
            labels=["Under 35", "35-44", "45-54", "55-64", "65+"],
            include_lowest=True,
        )
        df["Credit_Limit_Band"] = self._quantile_band(
            df["Credit_Limit"],
            labels=["Low Limit", "Mid Limit", "High Limit", "Premium Limit"],
        )
        df["Transaction_Value_Band"] = self._quantile_band(
            df["Total_Trans_Amt"],
            labels=["Low Spend", "Mid Spend", "High Spend", "Top Spend"],
        )
        df["Behavior_Segment"] = self._cluster_customers(df)

        segment_path = self.processed_dir / "customer_segments.csv"
        df.to_csv(segment_path, index=False)

        summary = (
            df.groupby(
                [
                    "Behavior_Segment",
                    "Age_Band",
                    "Income_Category",
                    "Card_Category",
                    "Transaction_Value_Band",
                ],
                observed=True,
            )
            .agg(
                customer_count=("CLIENTNUM", "count"),
                avg_credit_limit=("Credit_Limit", "mean"),
                avg_transaction_amount=("Total_Trans_Amt", "mean"),
                churn_rate=(
                    "Attrition_Flag",
                    lambda s: (s == "Attrited Customer").mean(),
                ),
            )
            .reset_index()
        )
        summary["churn_rate"] = (summary["churn_rate"] * 100).round(2)
        summary_path = self.reports_dir / "customer_segment_summary.csv"
        summary.to_csv(summary_path, index=False)
        LOGGER.info("Customer segments saved to %s", segment_path)
        return df

    @staticmethod
    def _quantile_band(series: pd.Series, labels: list[str]) -> pd.Series:
        """Create stable quantile bands even when duplicated values exist."""
        ranked = series.rank(method="first")
        return pd.qcut(ranked, q=len(labels), labels=labels)

    @staticmethod
    def _cluster_customers(dataframe: pd.DataFrame) -> pd.Series:
        """Cluster customers using behavior and portfolio features."""
        feature_columns = [
            "Customer_Age",
            "Credit_Limit",
            "Total_Trans_Amt",
            "Total_Trans_Ct",
            "Avg_Utilization_Ratio",
            "Months_Inactive_12_mon",
            "Contacts_Count_12_mon",
        ]
        categorical_columns = ["Gender", "Income_Category", "Card_Category"]
        features = dataframe[feature_columns + categorical_columns].copy()
        features = pd.get_dummies(
            features,
            columns=categorical_columns,
            drop_first=True,
        )
        features = features.fillna(features.median(numeric_only=True))

        scaler = StandardScaler()
        scaled_features = scaler.fit_transform(features)
        cluster_count = min(4, max(1, len(dataframe)))
        model = KMeans(n_clusters=cluster_count, random_state=42, n_init=10)
        labels = model.fit_predict(scaled_features)
        return pd.Series(labels, index=dataframe.index).map(
            lambda value: f"Segment {value + 1}"
        )

    def plot_churn_comparison(self) -> Path:
        """Save active vs churned customer metric comparison."""
        metrics = [
            "Credit_Limit",
            "Total_Trans_Amt",
            "Total_Trans_Ct",
            "Avg_Utilization_Ratio",
            "Months_Inactive_12_mon",
        ]
        grouped = self.dataframe.groupby("Attrition_Flag")[metrics].mean().reset_index()
        melted = grouped.melt(
            id_vars="Attrition_Flag",
            var_name="metric",
            value_name="average_value",
        )

        plt.figure(figsize=(12, 7))
        sns.barplot(
            data=melted,
            x="metric",
            y="average_value",
            hue="Attrition_Flag",
        )
        plt.xticks(rotation=25, ha="right")
        plt.title("Churned vs Active Customer Metric Comparison")
        plt.tight_layout()
        output_path = self.reports_dir / "churn_vs_active_comparison.png"
        plt.savefig(output_path, dpi=160)
        plt.close()
        return output_path

    def plot_correlation_heatmap(self) -> Path:
        """Save a correlation heatmap for key numeric features."""
        metrics = [
            "Customer_Age",
            "Dependent_count",
            "Months_on_book",
            "Total_Relationship_Count",
            "Months_Inactive_12_mon",
            "Contacts_Count_12_mon",
            "Credit_Limit",
            "Total_Revolving_Bal",
            "Avg_Open_To_Buy",
            "Total_Amt_Chng_Q4_Q1",
            "Total_Trans_Amt",
            "Total_Trans_Ct",
            "Total_Ct_Chng_Q4_Q1",
            "Avg_Utilization_Ratio",
        ]
        corr = self.dataframe[metrics].corr(numeric_only=True)
        plt.figure(figsize=(12, 10))
        sns.heatmap(corr, cmap="vlag", center=0, linewidths=0.3)
        plt.title("Correlation Heatmap")
        plt.tight_layout()
        output_path = self.reports_dir / "correlation_heatmap.png"
        plt.savefig(output_path, dpi=160)
        plt.close()
        return output_path

    def plot_distributions(self) -> Path:
        """Save distributions for core portfolio and transaction metrics."""
        metrics = [
            "Customer_Age",
            "Credit_Limit",
            "Total_Trans_Amt",
            "Total_Trans_Ct",
        ]
        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        for metric, axis in zip(metrics, axes.flatten(), strict=True):
            sns.histplot(
                data=self.dataframe,
                x=metric,
                hue="Attrition_Flag",
                kde=True,
                bins=35,
                ax=axis,
            )
            axis.set_title(f"Distribution of {metric}")
        plt.tight_layout()
        output_path = self.reports_dir / "key_metric_distributions.png"
        plt.savefig(output_path, dpi=160)
        plt.close(fig)
        return output_path

    def plot_segment_mix(self) -> Path:
        """Save a customer segment mix plot."""
        segment_path = self.processed_dir / "customer_segments.csv"
        if segment_path.exists():
            segment_df = pd.read_csv(segment_path)
        else:
            segment_df = self.create_customer_segments()

        plt.figure(figsize=(11, 7))
        sns.countplot(
            data=segment_df,
            x="Behavior_Segment",
            hue="Attrition_Flag",
            order=sorted(segment_df["Behavior_Segment"].unique()),
        )
        plt.title("Customer Behavior Segment Mix")
        plt.tight_layout()
        output_path = self.reports_dir / "customer_segment_mix.png"
        plt.savefig(output_path, dpi=160)
        plt.close()
        return output_path
