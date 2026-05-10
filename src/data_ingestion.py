"""Data ingestion utilities for credit card customer analytics.

The module downloads the Kaggle dataset when Kaggle credentials are available.
If credentials, network access, or the dataset download fail, it creates a
schema-compatible synthetic dataset so the rest of the project remains fully
runnable.
"""

from __future__ import annotations

import logging
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sqlalchemy import create_engine


LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
SQLITE_PATH = PROCESSED_DIR / "credit_card_customers.sqlite"

DATASET_SLUG = "sakshigoyal7/credit-card-customers"
DATASET_URL = "https://www.kaggle.com/datasets/sakshigoyal7/credit-card-customers"
TABLE_NAME = "credit_card_customers"

EXPECTED_COLUMNS = [
    "CLIENTNUM",
    "Attrition_Flag",
    "Customer_Age",
    "Gender",
    "Dependent_count",
    "Education_Level",
    "Marital_Status",
    "Income_Category",
    "Card_Category",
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
    (
        "Naive_Bayes_Classifier_Attrition_Flag_Card_Category_"
        "Contacts_Count_12_mon_Dependent_count_Education_Level_"
        "Months_Inactive_12_mon_1"
    ),
    (
        "Naive_Bayes_Classifier_Attrition_Flag_Card_Category_"
        "Contacts_Count_12_mon_Dependent_count_Education_Level_"
        "Months_Inactive_12_mon_2"
    ),
]

NUMERIC_COLUMNS = [
    "CLIENTNUM",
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
    EXPECTED_COLUMNS[-2],
    EXPECTED_COLUMNS[-1],
]

CATEGORICAL_COLUMNS = [
    "Attrition_Flag",
    "Gender",
    "Education_Level",
    "Marital_Status",
    "Income_Category",
    "Card_Category",
]

ANALYTICAL_SQL_QUERIES = {
    "churn_rate_by_income_bracket": """
        SELECT
            Income_Category,
            COUNT(*) AS customer_count,
            SUM(CASE WHEN Attrition_Flag = 'Attrited Customer' THEN 1 ELSE 0 END)
                AS churned_customers,
            ROUND(
                100.0 * SUM(
                    CASE WHEN Attrition_Flag = 'Attrited Customer' THEN 1 ELSE 0 END
                ) / COUNT(*),
                2
            ) AS churn_rate_pct
        FROM credit_card_customers
        GROUP BY Income_Category
        ORDER BY churn_rate_pct DESC;
    """,
    "top_10pct_customers_by_transaction_volume": """
        WITH ranked_customers AS (
            SELECT
                CLIENTNUM,
                Attrition_Flag,
                Income_Category,
                Card_Category,
                Total_Trans_Amt,
                Total_Trans_Ct,
                NTILE(10) OVER (ORDER BY Total_Trans_Amt DESC) AS decile
            FROM credit_card_customers
        )
        SELECT *
        FROM ranked_customers
        WHERE decile = 1
        ORDER BY Total_Trans_Amt DESC;
    """,
    "monthly_transaction_trend": """
        SELECT
            Months_on_book AS tenure_month,
            COUNT(*) AS customer_count,
            ROUND(AVG(Total_Trans_Amt), 2) AS avg_total_transaction_amount,
            ROUND(AVG(Total_Trans_Ct), 2) AS avg_transaction_count
        FROM credit_card_customers
        GROUP BY Months_on_book
        ORDER BY Months_on_book;
    """,
    "credit_utilization_by_card_category": """
        SELECT
            Card_Category,
            COUNT(*) AS customer_count,
            ROUND(AVG(Avg_Utilization_Ratio), 4) AS avg_utilization_ratio,
            ROUND(SUM(Total_Revolving_Bal) / NULLIF(SUM(Credit_Limit), 0), 4)
                AS balance_to_limit_ratio,
            ROUND(AVG(Credit_Limit), 2) AS avg_credit_limit
        FROM credit_card_customers
        GROUP BY Card_Category
        ORDER BY avg_utilization_ratio DESC;
    """,
    "customer_ltv_approximation": """
        SELECT
            CLIENTNUM,
            Attrition_Flag,
            Income_Category,
            Card_Category,
            Total_Trans_Amt,
            ROUND(Total_Trans_Amt * 0.018 * 3, 2) AS ltv_36mo_estimate
        FROM credit_card_customers
        ORDER BY ltv_36mo_estimate DESC
        LIMIT 100;
    """,
}


@dataclass(frozen=True)
class DataIngestionResult:
    """Container for ingestion pipeline outputs."""

    dataframe: pd.DataFrame
    raw_path: Path
    processed_path: Path
    sqlite_path: Path
    sql_query_file: Path
    sql_result_files: list[Path]


class DataIngestor:
    """Download, load, standardize, and persist customer data."""

    def __init__(
        self,
        raw_dir: Path = RAW_DIR,
        processed_dir: Path = PROCESSED_DIR,
        reports_dir: Path = REPORTS_DIR,
        sqlite_path: Path = SQLITE_PATH,
    ) -> None:
        self.raw_dir = raw_dir
        self.processed_dir = processed_dir
        self.reports_dir = reports_dir
        self.sqlite_path = sqlite_path
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def run(self) -> DataIngestionResult:
        """Run the full ingestion process and return output locations."""
        raw_path = self.get_or_create_raw_dataset()
        dataframe = self.load_csv(raw_path)
        dataframe = self.standardize_schema(dataframe)
        processed_path = self.save_processed_data(dataframe)
        self.load_to_sqlite(dataframe)
        sql_query_file = self.write_sql_queries()
        sql_result_files = self.execute_sql_queries()

        LOGGER.info("Ingestion complete. Processed data saved to %s", processed_path)
        return DataIngestionResult(
            dataframe=dataframe,
            raw_path=raw_path,
            processed_path=processed_path,
            sqlite_path=self.sqlite_path,
            sql_query_file=sql_query_file,
            sql_result_files=sql_result_files,
        )

    def get_or_create_raw_dataset(self) -> Path:
        """Find an existing CSV, download from Kaggle, or create synthetic data."""
        existing_csv = self.find_existing_csv()
        if existing_csv is not None:
            LOGGER.info("Using existing raw dataset at %s", existing_csv)
            return existing_csv

        downloaded_csv = self.download_dataset()
        if downloaded_csv is not None:
            LOGGER.info("Downloaded Kaggle dataset to %s", downloaded_csv)
            return downloaded_csv

        LOGGER.warning(
            "Kaggle dataset unavailable. Creating schema-compatible synthetic data."
        )
        synthetic_df = self.create_synthetic_data()
        synthetic_path = self.raw_dir / "synthetic_credit_card_customers.csv"
        synthetic_df.to_csv(synthetic_path, index=False)
        return synthetic_path

    def find_existing_csv(self) -> Path | None:
        """Return the first raw CSV that looks like the credit card dataset."""
        preferred_names = {"BankChurners.csv", "credit_card_customers.csv"}
        csv_files = sorted(self.raw_dir.rglob("*.csv"))
        for csv_path in csv_files:
            if csv_path.name in preferred_names:
                return csv_path
        return csv_files[0] if csv_files else None

    def download_dataset(self) -> Path | None:
        """Attempt a non-interactive Kaggle download."""
        if not self.has_kaggle_credentials():
            LOGGER.warning(
                "Kaggle credentials not found. Set KAGGLE_USERNAME/KAGGLE_KEY "
                "or ~/.kaggle/kaggle.json to enable download."
            )
            return None

        for download_method in (
            self._download_with_kaggle_api,
            self._download_with_opendatasets,
        ):
            try:
                csv_path = download_method()
                if csv_path is not None:
                    return csv_path
            except Exception as exc:  # pragma: no cover - external service path
                LOGGER.exception("Dataset download failed: %s", exc)
        return None

    @staticmethod
    def has_kaggle_credentials() -> bool:
        """Check for Kaggle credentials without triggering an input prompt."""
        env_credentials = os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY")
        kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
        return bool(env_credentials or kaggle_json.exists())

    def _download_with_kaggle_api(self) -> Path | None:
        """Download and unzip the dataset using the Kaggle API package."""
        try:
            from kaggle.api.kaggle_api_extended import KaggleApi
        except ImportError:
            LOGGER.warning("kaggle package is not installed.")
            return None

        api = KaggleApi()
        api.authenticate()
        api.dataset_download_files(
            DATASET_SLUG,
            path=str(self.raw_dir),
            quiet=False,
            unzip=True,
        )
        return self.find_existing_csv()

    def _download_with_opendatasets(self) -> Path | None:
        """Download the dataset using opendatasets."""
        try:
            import opendatasets as od
        except ImportError:
            LOGGER.warning("opendatasets package is not installed.")
            return None

        od.download(DATASET_URL, data_dir=str(self.raw_dir))
        return self.find_existing_csv()

    @staticmethod
    def load_csv(csv_path: Path) -> pd.DataFrame:
        """Load a CSV file into a pandas DataFrame."""
        try:
            return pd.read_csv(csv_path)
        except FileNotFoundError as exc:
            msg = f"CSV file not found: {csv_path}"
            LOGGER.exception(msg)
            raise FileNotFoundError(msg) from exc
        except pd.errors.ParserError as exc:
            msg = f"Unable to parse CSV file: {csv_path}"
            LOGGER.exception(msg)
            raise ValueError(msg) from exc

    def standardize_schema(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """Standardize column names, types, and column order."""
        df = dataframe.copy()
        df.columns = [column.strip() for column in df.columns]
        df = df.drop(columns=[col for col in df.columns if col.startswith("Unnamed")])

        missing_columns = [col for col in EXPECTED_COLUMNS if col not in df.columns]
        if missing_columns:
            LOGGER.warning("Missing expected columns: %s", missing_columns)

        for column in NUMERIC_COLUMNS:
            if column in df.columns:
                df[column] = pd.to_numeric(df[column], errors="coerce")

        for column in CATEGORICAL_COLUMNS:
            if column in df.columns:
                df[column] = df[column].astype("string").fillna("Unknown").str.strip()

        df = df.drop_duplicates().reset_index(drop=True)
        ordered_columns = [col for col in EXPECTED_COLUMNS if col in df.columns]
        remaining_columns = [col for col in df.columns if col not in ordered_columns]
        return df[ordered_columns + remaining_columns]

    def save_processed_data(
        self,
        dataframe: pd.DataFrame,
        filename: str = "credit_card_customers_processed.csv",
    ) -> Path:
        """Save standardized data to the processed data folder."""
        output_path = self.processed_dir / filename
        dataframe.to_csv(output_path, index=False)
        return output_path

    def load_to_sqlite(self, dataframe: pd.DataFrame) -> Path:
        """Load the processed data into a SQLite database through SQLAlchemy."""
        engine = create_engine(f"sqlite:///{self.sqlite_path}")
        try:
            dataframe.to_sql(TABLE_NAME, engine, if_exists="replace", index=False)
            LOGGER.info("SQLite table %s written to %s", TABLE_NAME, self.sqlite_path)
        finally:
            engine.dispose()
        return self.sqlite_path

    def write_sql_queries(self) -> Path:
        """Write the analytical SQL query library to a .sql file."""
        output_path = self.reports_dir / "analytical_queries.sql"
        query_blocks = []
        for name, query in ANALYTICAL_SQL_QUERIES.items():
            query_blocks.append(f"-- {name}\n{query.strip()}\n")
        output_path.write_text("\n".join(query_blocks), encoding="utf-8")
        return output_path

    def execute_sql_queries(self) -> list[Path]:
        """Execute analytical queries and save each result as CSV."""
        output_paths: list[Path] = []
        with sqlite3.connect(self.sqlite_path) as connection:
            for name, query in ANALYTICAL_SQL_QUERIES.items():
                result = pd.read_sql_query(query, connection)
                output_path = self.reports_dir / f"sql_result_{name}.csv"
                result.to_csv(output_path, index=False)
                output_paths.append(output_path)
        return output_paths

    @staticmethod
    def create_synthetic_data(
        rows: int = 10_127,
        random_state: int = 42,
    ) -> pd.DataFrame:
        """Create synthetic customer records using the Kaggle dataset schema."""
        rng = np.random.default_rng(random_state)
        customer_age = np.clip(rng.normal(46, 8, rows).round(), 26, 73).astype(int)
        gender = rng.choice(["M", "F"], size=rows, p=[0.47, 0.53])
        dependent_count = rng.integers(0, 6, rows)
        education = rng.choice(
            [
                "High School",
                "Graduate",
                "Uneducated",
                "Unknown",
                "College",
                "Post-Graduate",
                "Doctorate",
            ],
            size=rows,
            p=[0.20, 0.31, 0.15, 0.14, 0.10, 0.06, 0.04],
        )
        marital_status = rng.choice(
            ["Married", "Single", "Divorced", "Unknown"],
            size=rows,
            p=[0.47, 0.39, 0.08, 0.06],
        )
        income_category = rng.choice(
            [
                "Less than $40K",
                "$40K - $60K",
                "$60K - $80K",
                "$80K - $120K",
                "$120K +",
                "Unknown",
            ],
            size=rows,
            p=[0.35, 0.18, 0.14, 0.15, 0.08, 0.10],
        )
        card_category = rng.choice(
            ["Blue", "Silver", "Gold", "Platinum"],
            size=rows,
            p=[0.93, 0.055, 0.012, 0.003],
        )

        income_limit = {
            "Less than $40K": 4_800,
            "$40K - $60K": 7_000,
            "$60K - $80K": 10_500,
            "$80K - $120K": 15_000,
            "$120K +": 22_000,
            "Unknown": 8_000,
        }
        card_multiplier = {
            "Blue": 1.0,
            "Silver": 1.6,
            "Gold": 2.3,
            "Platinum": 3.0,
        }
        base_limits = np.array([income_limit[value] for value in income_category])
        card_multipliers = np.array([card_multiplier[value] for value in card_category])
        credit_limit = base_limits * card_multipliers * rng.lognormal(0, 0.28, rows)
        credit_limit = np.clip(credit_limit, 1_000, 34_516.99).round(2)

        months_on_book = np.clip(
            (customer_age - 20 + rng.normal(0, 5, rows)).round(),
            13,
            56,
        ).astype(int)
        total_relationship_count = rng.integers(1, 7, rows)
        months_inactive = rng.choice(
            np.arange(0, 7),
            size=rows,
            p=[0.03, 0.23, 0.32, 0.25, 0.11, 0.04, 0.02],
        )
        contacts_count = rng.choice(
            np.arange(0, 7),
            size=rows,
            p=[0.04, 0.15, 0.31, 0.31, 0.13, 0.05, 0.01],
        )
        transaction_score = rng.lognormal(8.0, 0.58, rows)
        transaction_score *= np.where(card_category == "Blue", 1.0, 1.25)
        transaction_score *= np.where(card_category == "Gold", 1.45, 1.0)
        transaction_score *= np.where(card_category == "Platinum", 1.80, 1.0)
        total_trans_amt = np.clip(transaction_score, 510, 18_484).round(2)

        churn_logit = (
            -2.1
            + 0.42 * (months_inactive >= 3)
            + 0.25 * (contacts_count >= 3)
            - 0.00012 * total_trans_amt
            - 0.12 * (total_relationship_count >= 4)
        )
        churn_probability = 1 / (1 + np.exp(-churn_logit))
        attrited = rng.random(rows) < churn_probability
        attrition_flag = np.where(attrited, "Attrited Customer", "Existing Customer")
        total_trans_amt = np.where(attrited, total_trans_amt * 0.78, total_trans_amt)
        total_trans_amt = total_trans_amt.round(2)

        total_trans_ct = np.clip(
            (total_trans_amt / rng.normal(67, 12, rows)).round(),
            10,
            139,
        ).astype(int)
        revolving_ratio = np.clip(rng.beta(1.7, 4.2, rows), 0, 0.97)
        total_revolving_bal = np.minimum(
            credit_limit * revolving_ratio,
            2_517,
        ).round(2)
        avg_open_to_buy = (credit_limit - total_revolving_bal).round(2)
        utilization = np.divide(
            total_revolving_bal,
            credit_limit,
            out=np.zeros(rows),
            where=credit_limit > 0,
        ).round(3)

        amount_change = np.clip(rng.normal(0.76, 0.22, rows), 0.0, 3.4).round(3)
        count_change = np.clip(rng.normal(0.71, 0.20, rows), 0.0, 3.7).round(3)
        naive_1 = np.clip(churn_probability + rng.normal(0, 0.04, rows), 0, 1)
        naive_2 = 1 - naive_1

        return pd.DataFrame(
            {
                "CLIENTNUM": np.arange(700_000_000, 700_000_000 + rows),
                "Attrition_Flag": attrition_flag,
                "Customer_Age": customer_age,
                "Gender": gender,
                "Dependent_count": dependent_count,
                "Education_Level": education,
                "Marital_Status": marital_status,
                "Income_Category": income_category,
                "Card_Category": card_category,
                "Months_on_book": months_on_book,
                "Total_Relationship_Count": total_relationship_count,
                "Months_Inactive_12_mon": months_inactive,
                "Contacts_Count_12_mon": contacts_count,
                "Credit_Limit": credit_limit,
                "Total_Revolving_Bal": total_revolving_bal,
                "Avg_Open_To_Buy": avg_open_to_buy,
                "Total_Amt_Chng_Q4_Q1": amount_change,
                "Total_Trans_Amt": total_trans_amt,
                "Total_Trans_Ct": total_trans_ct,
                "Total_Ct_Chng_Q4_Q1": count_change,
                "Avg_Utilization_Ratio": utilization,
                EXPECTED_COLUMNS[-2]: naive_1.round(6),
                EXPECTED_COLUMNS[-1]: naive_2.round(6),
            }
        )


def configure_logging(log_path: Path = REPORTS_DIR / "pipeline.log") -> None:
    """Configure root logging for scripts and dashboard execution."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(),
        ],
        force=True,
    )


def run_ingestion_pipeline() -> DataIngestionResult:
    """Convenience function for CLI or dashboard orchestration."""
    configure_logging()
    return DataIngestor().run()


def ensure_directories(paths: Iterable[Path]) -> None:
    """Create project directories if they do not already exist."""
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    result = run_ingestion_pipeline()
    print(f"Processed data: {result.processed_path}")
    print(f"SQLite database: {result.sqlite_path}")
