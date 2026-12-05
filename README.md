# Bank Customer Churn: SQL Analysis and XGBoost Model

An end-to-end analysis of why bank customers leave and a model that predicts who is likely to leave. The project has two parts: SQL queries that find the churn patterns, and an XGBoost classifier with a validated decision threshold.

## Dataset

Bank Customer Churn Modelling dataset (public Kaggle dataset): 10,000 customers, 10 usable features, and a binary target `Churn` (1 = customer left, 0 = customer stayed).

- Features used: CreditScore, Geography, Gender, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary
- Removed as identifiers: RowNumber, CustomerId, Surname
- No missing values
- About 20% of customers churned (imbalanced target)

## Part 1: SQL Analysis

All queries are in the [`sql/`](sql/) folder (MySQL syntax, using GROUP BY, CASE WHEN, CTEs and a window function). For each "churn by X" query I report total customers, churned customers and churn rate %, because churn rate is more reliable than raw counts when group sizes differ.

| Question | Finding |
|---|---|
| Overall churn rate | About 20% of customers churned |
| Churn by country | Germany 32.44% (814 of 2,509), France 16.16% (810 of 5,014), Spain 16.67% (413 of 2,477) |
| Churn by age group | The 46-60 group churns the most, at about 51% |
| Churn by number of products | Customers with 3-4 products churn heavily. The 4-product segment shows 100% churn but contains few customers, so this figure should be read cautiously |
| Churn by activity | Inactive members churn more than active members |
| Balance | Churned customers had a higher average balance than retained customers |
| Money leaving the bank | About a quarter of the total balance belonged to customers who churned |
| Riskiest segment (Geography + age group, ranked with a window function) | The 46-60 age group ranks as the riskiest in every country, especially Germany |

These are descriptive patterns in one dataset. They show where churn is concentrated, not why it happens.

## Part 2: Machine Learning Model

### Workflow

1. Dropped identifier columns and checked data types and missing values.
2. Split the data with a stratified split: 80% train / 20% test. The training portion was split again (75% / 25%) into a fitting set and a validation set, so the final model was fitted on 6,000 rows, validated on 2,000 and tested on 2,000.
3. Built a scikit-learn `Pipeline`: `OneHotEncoder` for Geography and Gender (`drop='first'`, `handle_unknown='ignore'`) followed by an `XGBClassifier`.
4. Handled class imbalance with XGBoost's `scale_pos_weight` (ratio of negative to positive training samples, about 3.9).
5. Tuned hyperparameters with `GridSearchCV` (3-fold cross-validation, 48 parameter combinations) on the fitting set only.
6. Chose the decision threshold (0.60) on the validation set by comparing precision, recall and F1 across thresholds. The test set was used once, at the end.
7. Saved the tuned pipeline and the threshold together with Joblib (`bank_churn_model.joblib`).

### Results (test set, 2,000 customers, threshold 0.60)

| Model | Accuracy | Churn precision | Churn recall | Churn F1 |
|---|---:|---:|---:|---:|
| Baseline XGBoost (untuned, default 0.50 threshold) | 0.81 | 0.53 | 0.70 | 0.60 |
| Tuned XGBoost + validated threshold (final) | 0.84 | 0.61 | 0.65 | 0.63 |

Validation F1 (0.63) and test F1 (0.63) are consistent.

Confusion matrix for the final model:

| | Predicted: stays | Predicted: churns |
|---|---:|---:|
| **Actually stayed** | 1,426 | 167 |
| **Actually churned** | 144 | 263 |

Of the 407 customers who churned in the test set, the model identified 263 and missed 144. It also flagged 167 customers who actually stayed.

Accuracy alone is not a good measure here: a model that always predicts "stays" would score about 80%, so churn precision, recall and F1 are the numbers to look at.

### Feature importance

In the baseline XGBoost model, the most important features were NumOfProducts, IsActiveMember, Age and Geography (Germany). These are the same factors that stood out in the SQL analysis.

## Limitations

- One public dataset with 10,000 customers; results are not validated on any other bank's data.
- Metrics come from a single train / validation / test split, so small differences (for example 0.60 vs 0.63 F1) may partly be noise.
- The threshold was chosen to balance precision and recall (F1). A real retention campaign would set it using the cost of a missed churner versus the cost of a wasted offer.
- SQL findings are correlations, not causes.

## Project Structure

```text
.
├── data/          dataset
├── notebook/      Churn_model.ipynb (preprocessing, tuning, threshold selection, evaluation)
├── sql/           SQL queries for the churn analysis
└── README.md
```

## Tech Stack

Python, Pandas, NumPy, Scikit-learn, XGBoost, Joblib, SQL (MySQL syntax), Jupyter Notebook

## Planned Next Steps

- Serve the saved model through a FastAPI endpoint
- Containerize it with Docker and deploy it

## Author

**Ansh Thakar**, Diploma in Computer Engineering student

- GitHub: [ansh-thakar](https://github.com/ansh-thakar)
- Portfolio: [ansh-thakar.github.io/portfolio](https://ansh-thakar.github.io/portfolio)
