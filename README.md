# Bank Customer Churn: SQL Analysis, XGBoost Model & Full-Stack Deployment

An end-to-end data science and machine learning application that uncovers why bank customers leave and serves real-time churn predictions through a **FastAPI** backend and **Streamlit** frontend.

---

## Dataset

Bank Customer Churn Modelling dataset (public Kaggle dataset): **10,000 customers**, **10 usable features**, and a binary target `Churn` (`1` = customer left, `0` = customer stayed).

- **Features used:** `CreditScore`, `Geography`, `Gender`, `Age`, `Tenure`, `Balance`, `NumOfProducts`, `HasCrCard`, `IsActiveMember`, `EstimatedSalary`
- **Removed as identifiers:** `RowNumber`, `CustomerId`, `Surname`
- **Data quality:** No missing values; ~20% overall churn rate (imbalanced target)

---

## Part 1: SQL Exploratory Analysis

All queries are located in [`sql/queries.sql`](sql/queries.sql) (written in MySQL syntax using `GROUP BY`, `CASE WHEN`, CTEs, and window functions). Each segment reports total customers, churned customers, and churn rate (%) to account for differing group sizes.

| Question | Finding |
| :--- | :--- |
| **Overall churn rate** | ~20% of customers churned |
| **Churn by country** | **Germany:** 32.44% (814 of 2,509) · **France:** 16.16% (810 of 5,014) · **Spain:** 16.67% (413 of 2,477) |
| **Churn by age group** | The **46–60** age group churns the most (~51%) |
| **Churn by number of products** | Customers with 3–4 products churn heavily (4-product segment shows 100% churn, though sample size is small) |
| **Churn by activity** | Inactive members churn significantly more than active members |
| **Account balance** | Churned customers carried a higher average balance than retained customers |
| **Balance at risk** | Roughly one-quarter of the bank's total balance belonged to customers who churned |
| **Riskiest segment (Geography × Age)** | Ranked via window function: the **46–60** age group is the highest-risk segment across every country, led by Germany |

*Note: These findings highlight descriptive patterns and correlations within this dataset rather than causal drivers.*

---

## Part 2: Machine Learning Pipeline

### Workflow

1. **Data Cleaning:** Removed identifier columns (`RowNumber`, `CustomerId`, `Surname`) and verified data types.
2. **Stratified Splitting:** Split 80% train / 20% test, then split the training set 75% / 25% into fitting and validation sets (**6,000 train / 2,000 validation / 2,000 test**).
3. **Preprocessing & Modeling:** Built a Scikit-learn `Pipeline` with `OneHotEncoder` (`drop='first'`, `handle_unknown='ignore'`) for `Geography` and `Gender`, followed by an `XGBClassifier`.
4. **Class Imbalance Handling:** Applied XGBoost's `scale_pos_weight` (~3.9, matching the negative-to-positive training ratio).
5. **Hyperparameter Tuning:** Ran 3-fold `GridSearchCV` across 48 parameter combinations strictly on the fitting set.
6. **Threshold Optimization:** Selected an optimal decision threshold of **0.60** on the validation set to balance precision and recall before evaluating once on the test set.
7. **Serialization:** Exported the fitted pipeline and threshold together using Joblib (`model/bank_churn_model.joblib`).

### Test Set Results (2,000 Customers, Threshold = 0.60)

| Model | Accuracy | Churn Precision | Churn Recall | Churn F1 |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline XGBoost** *(untuned, 0.50 threshold)* | 0.81 | 0.53 | 0.70 | 0.60 |
| **Tuned XGBoost + Validated Threshold** *(final)* | **0.84** | **0.61** | **0.65** | **0.63** |

*Validation F1 (0.63) and Test F1 (0.63) remain consistent, confirming minimal overfitting.*

### Confusion Matrix (Final Model)

| | Predicted: Stays (0) | Predicted: Churns (1) |
| :--- | :---: | :---: |
| **Actually Stayed (0)** | **1,426** | 167 |
| **Actually Churned (1)** | 144 | **263** |

- Identified **263 of 407** actual churners while missing 144, and generated 167 false positives.
- Because a naive "always stays" baseline achieves ~80% accuracy on this imbalanced dataset, **Churn Precision, Recall, and F1** are the primary evaluation metrics.

### Key Feature Drivers

In the XGBoost model, the strongest predictors were **`NumOfProducts`**, **`IsActiveMember`**, **`Age`**, and **`Geography` (Germany)**—aligning directly with the SQL findings.

---

## Part 3: Application Architecture & Deployment

The trained model is served via a decoupled **FastAPI** REST API (`api/api.py`) and consumed by an interactive **Streamlit** web application (`frontend/app.py`), containerized with **Docker**.

### Project Structure

```text
churn/
├── api/
│   └── api.py                    # FastAPI inference service (/predict endpoint)
├── data/
│   └── Churn_Modelling.csv       # Raw dataset
├── frontend/
│   └── app.py                    # Streamlit user interface
├── model/
│   └── bank_churn_model.joblib   # Saved Scikit-learn + XGBoost pipeline
├── notebook/
│   └── Churn_model.ipynb         # EDA, preprocessing, tuning, and evaluation
├── sql/
│   └── queries.sql               # MySQL analytical queries
├── Dockerfile                    # Container configuration
├── requirements.txt              # Project dependencies
└── README.md
```

### Running Locally

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Start the FastAPI backend:**
   ```bash
   uvicorn api.api:app --host 0.0.0.0 --port 8000 --reload
   ```

3. **Start the Streamlit frontend (in a second terminal):**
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

- **Single dataset:** Trained and evaluated on one public 10,000-row dataset; external generalization to live banking populations requires further validation.
- **Single split evaluation:** Metrics reflect one stratified train/validation/test split.
- **Business threshold trade-offs:** The 0.60 threshold optimizes F1 score; production deployment should calibrate the threshold based on retention offer costs versus customer lifetime value.

---

## Tech Stack

- **Machine Learning & Data:** Python, Pandas, NumPy, Scikit-learn, XGBoost, Joblib
- **Database & Analysis:** SQL (MySQL), Jupyter Notebook
- **Backend & Frontend:** FastAPI, Pydantic, Uvicorn, Streamlit, Requests
- **DevOps:** Docker

---

## Author

**Ansh Thakar** — Diploma in Computer Engineering Student  
- **GitHub:** [ansh-thakar](https://github.com)  
- **Portfolio:** [ansh-thakar.github.io/portfolio](https://github.io)
