-- churn_rate_by_income_bracket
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

-- top_10pct_customers_by_transaction_volume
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

-- monthly_transaction_trend
SELECT
            Months_on_book AS tenure_month,
            COUNT(*) AS customer_count,
            ROUND(AVG(Total_Trans_Amt), 2) AS avg_total_transaction_amount,
            ROUND(AVG(Total_Trans_Ct), 2) AS avg_transaction_count
        FROM credit_card_customers
        GROUP BY Months_on_book
        ORDER BY Months_on_book;

-- credit_utilization_by_card_category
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

-- customer_ltv_approximation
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
