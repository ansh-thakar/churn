-- ============================================================
-- Bank Customer Churn Intelligence: SQL analysis
-- Table: churn_modelling (10,000 customers, target column: Churn)
-- Every "churn by X" query shows: total_customers, churned, churn_rate_pct
-- ============================================================


-- Q1. Overall churn rate
-- Insight: The bank loses about 20% of its customers.
SELECT
    COUNT(*) AS total_customers,
    SUM(Churn) AS churned,
    ROUND(SUM(Churn) / COUNT(*) * 100, 2) AS churn_rate_pct
FROM churn_modelling;


-- Q2. Churn by geography
-- Insight: Germany churns at about 32%, roughly double France and Spain.
SELECT
    Geography,
    COUNT(*) AS total_customers,
    SUM(Churn) AS churned,
    ROUND(SUM(Churn) / COUNT(*) * 100, 2) AS churn_rate_pct
FROM churn_modelling
GROUP BY Geography
ORDER BY churn_rate_pct DESC;


-- Q3. Churn by age group
-- Insight: The 46-60 age group churns the most, at about 51%.
SELECT
    CASE
        WHEN Age >= 18 AND Age < 31 THEN '18-30'
        WHEN Age > 30 AND Age < 46 THEN '31-45'
        WHEN Age > 45 AND Age < 61 THEN '46-60'
        ELSE '60+'
    END AS age_group,
    COUNT(*) AS total_customers,
    SUM(Churn) AS churned,
    ROUND(SUM(Churn) / COUNT(*) * 100, 2) AS churn_rate_pct
FROM churn_modelling
GROUP BY age_group
ORDER BY churn_rate_pct DESC;


-- Q4. Churn by number of products
-- Insight: Customers with 3-4 products churn heavily; the 4-product group is
-- 100% churn but very small, so treat it with caution.
SELECT
    NumOfProducts,
    COUNT(*) AS total_customers,
    SUM(Churn) AS churned,
    ROUND(SUM(Churn) / COUNT(*) * 100, 2) AS churn_rate_pct
FROM churn_modelling
GROUP BY NumOfProducts
ORDER BY churn_rate_pct DESC;


-- Q5. Churn by activity status
-- Insight: Inactive members are more likely to churn than active members.
SELECT
    CASE WHEN IsActiveMember = 1 THEN 'Active' ELSE 'Inactive' END AS activity_status,
    COUNT(*) AS total_customers,
    SUM(Churn) AS churned,
    ROUND(SUM(Churn) / COUNT(*) * 100, 2) AS churn_rate_pct
FROM churn_modelling
GROUP BY activity_status
ORDER BY churn_rate_pct DESC;


-- Q6. Churn by gender
-- Insight: (write one line after checking the result)
SELECT
    Gender,
    COUNT(*) AS total_customers,
    SUM(Churn) AS churned,
    ROUND(SUM(Churn) / COUNT(*) * 100, 2) AS churn_rate_pct
FROM churn_modelling
GROUP BY Gender
ORDER BY churn_rate_pct DESC;


-- Q7. Average balance: churned vs retained
-- Insight: Churned customers had a higher average balance than retained ones.
SELECT
    Churn,
    COUNT(*) AS total_customers,
    ROUND(AVG(Balance), 2) AS avg_balance
FROM churn_modelling
GROUP BY Churn
ORDER BY avg_balance DESC;


-- Q8. Money leaving the bank
-- Insight: About 25% of the bank's total balance belongs to churned customers.
WITH balances AS (
    SELECT
        SUM(CASE WHEN Churn = 1 THEN Balance ELSE 0 END) AS balance_of_churned,
        SUM(Balance) AS total_balance
    FROM churn_modelling
)
SELECT
    balance_of_churned,
    total_balance,
    ROUND(balance_of_churned / total_balance * 100, 2) AS pct_of_total_balance
FROM balances;


-- Q9. Riskiest segment (Geography + age group), ranked
-- Insight: The 46-60 age group is the riskiest in every country, especially Germany.
-- HAVING keeps tiny segments (under 50 customers) from topping the ranking.
WITH segments AS (
    SELECT
        Geography,
        CASE
            WHEN Age >= 18 AND Age < 31 THEN '18-30'
            WHEN Age > 30 AND Age < 46 THEN '31-45'
            WHEN Age > 45 AND Age < 61 THEN '46-60'
            ELSE '60+'
        END AS age_group,
        COUNT(*) AS total_customers,
        SUM(Churn) AS churned,
        ROUND(SUM(Churn) / COUNT(*) * 100, 2) AS churn_rate_pct
    FROM churn_modelling
    GROUP BY Geography, age_group
    HAVING COUNT(*) >= 50
)
SELECT
    Geography,
    age_group,
    total_customers,
    churned,
    churn_rate_pct,
    DENSE_RANK() OVER (ORDER BY churn_rate_pct DESC) AS risk_rank
FROM segments
ORDER BY risk_rank;