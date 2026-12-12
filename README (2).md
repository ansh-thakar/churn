# Bank Customer Churn: SQL Analysis, XGBoost Model and Deployment

An end-to-end project that finds why bank customers leave and serves churn predictions through a FastAPI backend and a Streamlit frontend.

## Live Demo

- **Web app (Streamlit):** https://churn-ml1.streamlit.app/
- **Prediction API (FastAPI on Render):** https://churn-e9ee.onrender.com (`POST /predict`, interactive docs at `/docs`)
- **Source code:** https://github.com/ansh-thakar/churn

The apps run on free-tier hosting, so the first request after a period of inactivity can be slow while the service wakes up.

---

## Dataset

Bank Customer Churn Modelling dataset (public Kaggle dataset): **10,000 customers**, **10 usable features**, and a binary target `Churn` (`1` = customer left, `0` = customer stayed).

- **Features used:** `CreditScore`, `Geography`, `Gender`, `Age`, `Tenure`, `Balance`, `NumOfProducts`, `HasCrCard`, `IsActiveMember`, `EstimatedSalary`
- **Removed as identifiers:** `RowNumber`, `CustomerId`, `Surname`
- **Data quality:** No missing values; about 20% of customers churned (imbalanced target)

---

## Part 1: SQL Exploratory Analysis

All queries are in [`sql/queries.sql`](sql/queries.sql) (MySQL syntax, using `GROUP BY`, `CASE WHEN`, CTEs and a window function). Each segment reports total customers, churned customers and churn rate (%), so groups of different sizes can be compared fairly.

| Question | Finding |
| :--- | :--- |
| **Overall churn rate** | About 20% of customers churned |
| **Churn by country** | **Germany:** 32.44% (814 of 2,509) · **France:** 16.16% (810 of 5,014) · **Spain:** 16.67% (413 of 2,477) |
| **Churn by age group** | The **46-60** age group churns the most (about 51%) |
| **Churn by number of products** | Customers with 3-4 products churn heavily; the 4-product segment shows 100% churn but is a small group |
| **Churn by activity** | Inactive members churn more than active members |
| **Account balance** | Churned customers had a higher average balance than retained customers |
| **Balance at risk** | About a quarter of the bank's total balance belonged to customers who churned |
| **Riskiest segment (Geography and age group)** | Ranked with a window function: the **46-60** age group is the riskiest in every country, especially Germany |

*These are descriptive patterns in one dataset, not proven causes of churn.*

---

## Part 2: Machine Learning Pipeline

### Workflow

1. **Data cleaning:** Removed identifier columns and checked data types and missing values.
2. **Splitting:** Stratified 80% train / 20% test split, then the training set was split 75% / 25% into fitting and validation sets (**6,000 fit / 2,000 validation / 2,000 test**).
3. **Preprocessing and model:** A scikit-learn `Pipeline` with `OneHotEncoder` (`drop='first'`, `handle_unknown='ignore'`) for `Geography` and `Gender`, followed by an `XGBClassifier`.
4. **Class imbalance:** Used XGBoost's `scale_pos_weight` (about 3.9, the negative-to-positive ratio in the training data).
5. **Hyperparameter tuning:** 3-fold `GridSearchCV` over 48 parameter combinations, on the fitting set only.
6. **Threshold selection:** Chose a decision threshold of **0.60** on the validation set by comparing precision, recall and F1. The test set was used once, at the end.
7. **Saving:** Saved the fitted pipeline and threshold together with Joblib (`model/bank_churn_model.joblib`).

### Test Set Results (2,000 customers, threshold 0.60)

| Model | Accuracy | Churn Precision | Churn Recall | Churn F1 |
| :--- | :---: | :---: | :---: | :---: |
| Baseline XGBoost (untuned, 0.50 threshold) | 0.81 | 0.53 | 0.70 | 0.60 |
| **Tuned XGBoost + validated threshold (final)** | **0.84** | **0.61** | **0.65** | **0.63** |

Validation F1 (0.63) and test F1 (0.63) are consistent, which suggests the chosen threshold carried over to unseen data.

### Confusion Matrix (final model)

| | Predicted: Stays (0) | Predicted: Churns (1) |
| :--- | :---: | :---: |
| **Actually stayed (0)** | 1,426 | 167 |
| **Actually churned (1)** | 144 | 263 |

- The model identified 263 of the 407 customers who churned, missed 144, and flagged 167 customers who actually stayed.
- A model that always predicts "stays" would score about 80% accuracy on this data, so churn precision, recall and F1 are the main metrics.

### Feature Importance

In the baseline XGBoost model, the most important features were `NumOfProducts`, `IsActiveMember`, `Age` and `Geography` (Germany). These match the patterns found in the SQL analysis.

---

## Part 3: Application and Deployment

The trained model is served through a FastAPI REST API (`api/api.py`) with Pydantic input validation, and used by a Streamlit web app (`frontend/app.py`). The project includes a Dockerfile for containerization.

### Project Structure

```text
churn/
├── api/
│   └── api.py                    # FastAPI inference service (/predict)
├── data/
│   └── Churn_Modelling.csv       # Raw dataset
├── frontend/
│   └── app.py                    # Streamlit user interface
├── model/
│   └── bank_churn_model.joblib   # Saved pipeline and threshold
├── notebook/
│   └── Churn_model.ipynb         # Preprocessing, tuning, threshold selection, evaluation
├── sql/
│   └── queries.sql               # MySQL analysis queries
├── Dockerfile                    # Container configuration
├── requirements.txt              # Dependencies
└── README.md
```

### Running Locally

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Start the FastAPI backend:
   ```bash
   uvicorn api.api:app --host 0.0.0.0 --port 8000 --reload
   ```

3. Start the Streamlit frontend in a second terminal:
   ```bash
   streamlit run frontend/app.py
   ```

### Running with Docker

```bash
docker build -t bank-churn-app .
docker run -p 8501:8501 bank-churn-app
```

---

## Limitations

- **Single dataset:** Trained and tested on one public 10,000-row dataset; results are not validated on other banks' data.
- **Single split:** Metrics come from one train / validation / test split, so small differences (for example 0.60 vs 0.63 F1) may partly be noise.
- **Threshold choice:** The 0.60 threshold balances precision and recall (F1). A real retention campaign would set it from the cost of a retention offer versus the value of a retained customer.

---

## Tech Stack

- **ML and data:** Python, Pandas, NumPy, Scikit-learn, XGBoost, Joblib
- **Database and analysis:** SQL (MySQL), Jupyter Notebook
- **Backend and frontend:** FastAPI, Pydantic, Uvicorn, Streamlit, Requests
- **DevOps:** Docker, Render, Streamlit Community Cloud

---

## Author

**Ansh Thakar**, Diploma in Computer Engineering student

- GitHub: [ansh-thakar](https://github.com/ansh-thakar)
- Portfolio: [ansh-thakar.github.io/portfolio](https://ansh-thakar.github.io/portfolio)
