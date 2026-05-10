"""Automated data quality checks and reporting."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

try:
    from .data_ingestion import EXPECTED_COLUMNS, NUMERIC_COLUMNS, REPORTS_DIR
except ImportError:  # pragma: no cover - direct script execution fallback
    from data_ingestion import EXPECTED_COLUMNS, NUMERIC_COLUMNS, REPORTS_DIR


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class QualityReport:
    """Structured data quality check outputs."""

    null_summary: pd.DataFrame
    duplicate_summary: pd.DataFrame
    dtype_summary: pd.DataFrame
    outlier_summary: pd.DataFrame
    range_summary: pd.DataFrame
    schema_summary: pd.DataFrame


class DataQualityChecker:
    """Run data quality checks and create an HTML report."""

    def __init__(self, dataframe: pd.DataFrame) -> None:
        self.dataframe = dataframe.copy()

    def run_checks(self) -> QualityReport:
        """Run all quality checks."""
        report = QualityReport(
            null_summary=self.check_nulls(),
            duplicate_summary=self.check_duplicates(),
            dtype_summary=self.check_data_types(),
            outlier_summary=self.check_outliers(),
            range_summary=self.check_value_ranges(),
            schema_summary=self.check_schema(),
        )
        self.log_issues(report)
        return report

    def check_nulls(self) -> pd.DataFrame:
        """Calculate null counts and percentages by column."""
        total_rows = max(len(self.dataframe), 1)
        summary = pd.DataFrame(
            {
                "column": self.dataframe.columns,
                "null_count": self.dataframe.isna().sum().values,
            }
        )
        summary["null_pct"] = (summary["null_count"] / total_rows * 100).round(2)
        return summary.sort_values(["null_count", "column"], ascending=[False, True])

    def check_duplicates(self) -> pd.DataFrame:
        """Check exact duplicate rows and duplicate customer identifiers."""
        exact_duplicates = int(self.dataframe.duplicated().sum())
        duplicate_clients = 0
        if "CLIENTNUM" in self.dataframe.columns:
            duplicate_clients = int(self.dataframe["CLIENTNUM"].duplicated().sum())
        return pd.DataFrame(
            {
                "check": ["exact_duplicate_rows", "duplicate_client_ids"],
                "issue_count": [exact_duplicates, duplicate_clients],
            }
        )

    def check_data_types(self) -> pd.DataFrame:
        """Capture data types and inferred numeric expectations."""
        rows = []
        for column in self.dataframe.columns:
            expected_type = "numeric" if column in NUMERIC_COLUMNS else "categorical"
            rows.append(
                {
                    "column": column,
                    "actual_dtype": str(self.dataframe[column].dtype),
                    "expected_family": expected_type,
                }
            )
        return pd.DataFrame(rows)

    def check_outliers(self) -> pd.DataFrame:
        """Detect numeric outliers using the IQR rule."""
        rows = []
        numeric_df = self.dataframe.select_dtypes(include="number")
        ignored_columns = {"CLIENTNUM"}
        for column in numeric_df.columns:
            if column in ignored_columns:
                continue
            series = numeric_df[column].dropna()
            if series.empty:
                continue
            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            outlier_count = int(
                ((series < lower_bound) | (series > upper_bound)).sum()
            )
            rows.append(
                {
                    "column": column,
                    "lower_bound": round(float(lower_bound), 4),
                    "upper_bound": round(float(upper_bound), 4),
                    "outlier_count": outlier_count,
                    "outlier_pct": round(outlier_count / len(series) * 100, 2),
                }
            )
        return pd.DataFrame(rows).sort_values(
            "outlier_count",
            ascending=False,
            ignore_index=True,
        )

    def check_value_ranges(self) -> pd.DataFrame:
        """Run business-rule range checks for key columns."""
        checks = {
            "Customer_Age_outside_18_100": (
                "Customer_Age",
                lambda s: (s < 18) | (s > 100),
            ),
            "Credit_Limit_non_positive": ("Credit_Limit", lambda s: s <= 0),
            "Total_Trans_Amt_negative": ("Total_Trans_Amt", lambda s: s < 0),
            "Total_Trans_Ct_negative": ("Total_Trans_Ct", lambda s: s < 0),
            "Avg_Utilization_Ratio_outside_0_1": (
                "Avg_Utilization_Ratio",
                lambda s: (s < 0) | (s > 1),
            ),
        }
        rows = []
        for check_name, (column, rule) in checks.items():
            if column not in self.dataframe.columns:
                rows.append(
                    {
                        "check": check_name,
                        "column": column,
                        "issue_count": "missing_column",
                    }
                )
                continue
            numeric_series = pd.to_numeric(self.dataframe[column], errors="coerce")
            issue_count = int(rule(numeric_series).sum())
            rows.append(
                {
                    "check": check_name,
                    "column": column,
                    "issue_count": issue_count,
                }
            )
        return pd.DataFrame(rows)

    def check_schema(self) -> pd.DataFrame:
        """Compare actual columns against the expected Kaggle schema."""
        actual_columns = set(self.dataframe.columns)
        rows = [
            {
                "column": column,
                "status": "present" if column in actual_columns else "missing",
            }
            for column in EXPECTED_COLUMNS
        ]
        unexpected_columns = sorted(actual_columns - set(EXPECTED_COLUMNS))
        rows.extend(
            {"column": column, "status": "unexpected"}
            for column in unexpected_columns
        )
        return pd.DataFrame(rows)

    def log_issues(self, report: QualityReport) -> None:
        """Log all detected data quality issues."""
        null_issues = report.null_summary.query("null_count > 0")
        for row in null_issues.itertuples(index=False):
            LOGGER.warning(
                "Null issue: %s has %s null values (%.2f%%).",
                row.column,
                row.null_count,
                row.null_pct,
            )

        duplicate_issues = report.duplicate_summary.query("issue_count != 0")
        for row in duplicate_issues.itertuples(index=False):
            LOGGER.warning("Duplicate issue: %s = %s.", row.check, row.issue_count)

        outlier_issues = report.outlier_summary.query("outlier_count > 0")
        for row in outlier_issues.itertuples(index=False):
            LOGGER.info(
                "Outlier notice: %s has %s IQR outliers (%.2f%%).",
                row.column,
                row.outlier_count,
                row.outlier_pct,
            )

        range_issues = report.range_summary.query("issue_count != 0")
        for row in range_issues.itertuples(index=False):
            LOGGER.warning(
                "Range issue: %s on %s = %s.",
                row.check,
                row.column,
                row.issue_count,
            )

        schema_issues = report.schema_summary.query("status != 'present'")
        for row in schema_issues.itertuples(index=False):
            LOGGER.warning("Schema issue: %s is %s.", row.column, row.status)

    def generate_html_report(
        self,
        output_path: Path = REPORTS_DIR / "data_quality_report.html",
    ) -> Path:
        """Generate a styled HTML report with all quality check outputs."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        report = self.run_checks()
        sections = {
            "Schema Validation": report.schema_summary,
            "Null Summary": report.null_summary,
            "Duplicate Summary": report.duplicate_summary,
            "Data Type Summary": report.dtype_summary,
            "Outlier Summary": report.outlier_summary,
            "Range Checks": report.range_summary,
        }
        html_sections = []
        for title, table in sections.items():
            html_sections.append(f"<h2>{title}</h2>")
            html_sections.append(table.to_html(index=False, classes="dq-table"))

        html = f"""
        <!doctype html>
        <html lang="en">
        <head>
            <meta charset="utf-8">
            <title>Credit Card Data Quality Report</title>
            <style>
                body {{
                    font-family: Arial, sans-serif;
                    margin: 32px;
                    color: #1f2933;
                }}
                h1, h2 {{ color: #102a43; }}
                .dq-table {{
                    border-collapse: collapse;
                    width: 100%;
                    margin-bottom: 32px;
                    font-size: 14px;
                }}
                .dq-table th, .dq-table td {{
                    border: 1px solid #d9e2ec;
                    padding: 8px 10px;
                    text-align: left;
                }}
                .dq-table th {{
                    background: #f0f4f8;
                }}
            </style>
        </head>
        <body>
            <h1>Credit Card Customer Data Quality Report</h1>
            <p>Rows checked: {len(self.dataframe):,}</p>
            {"".join(html_sections)}
        </body>
        </html>
        """
        output_path.write_text(html, encoding="utf-8")
        LOGGER.info("Data quality report saved to %s", output_path)
        return output_path
