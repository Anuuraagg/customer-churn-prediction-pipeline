# Customer Churn Prediction Pipeline

End-to-end supervised machine learning pipeline and FastAPI REST service for predicting subscription customer churn, built with **Python**, **Scikit-learn**, and **FastAPI**.

## Project Structure

```text
OJT/
├── data/                       # Real-world IBM Telco Customer Churn CSV
├── artifacts/                  # Saved winning Pipeline (.joblib) & metadata (.json)
├── reports/                    # Model benchmark comparison (.json & .md)
├── src/
│   ├── config.py               # Paths, feature lists, CV & business assumptions
│   ├── data.py                 # Dataset download, cleaning & type normalization
│   ├── features.py             # Custom FeatureEngineer + ColumnTransformer preprocessor
│   ├── evaluation.py           # ROC-AUC, PR-AUC, threshold tuning & net retention value
│   ├── train.py                # 3-model GridSearchCV training & business-impact selection
│   ├── schemas.py              # Pydantic v2 request/response schemas with OpenAPI docs
│   └── api.py                  # FastAPI application (/health, /model-info, /predict)
├── tests/
│   └── test_pipeline.py        # Unit & FastAPI integration tests
├── requirements.txt
└── README.md
```

## Key Features Implemented

1. **Real-World Data Cleaning (`src/data.py`)**
   - Loads the IBM Telco Customer Churn dataset (`data/telco_churn.csv`).
   - Strips whitespace, drops identifier columns (`customerID`), removes duplicates, and coerces numeric fields (`TotalCharges` blank strings become `NaN` for leak-free imputation).
   - Handles missing numeric values with median imputation and missing categorical values with most-frequent imputation inside the Scikit-learn `Pipeline`.
   - Applies `OneHotEncoder(handle_unknown="ignore")` to all categorical features.

2. **Feature Engineering & Scaling (`src/features.py`)**
   - `avg_monthly_spend`: Effective historical spend per tenure month.
   - `charge_ratio`: Current `MonthlyCharges` divided by `avg_monthly_spend` to detect bill shock.
   - `tenure_group`: Lifecycle bucket (`0-12m`, `13-24m`, `25-48m`, `49m+`).
   - `service_count`: Number of subscribed add-on services (stickiness indicator).
   - `has_auto_payment`: Flag indicating automated payment enrollment.
   - `support_service_ratio`: Share of add-ons dedicated to security/support.
   - All numerical features (raw + engineered) are standardized via `StandardScaler`.

3. **Model Training, Hyperparameter Tuning & Business-Impact Selection (`src/train.py`, `src/evaluation.py`)**
   - Trains and tunes three classification models using 5-fold `StratifiedKFold` `GridSearchCV`:
     - `LogisticRegression`
     - `RandomForestClassifier`
     - `HistGradientBoostingClassifier`
   - Evaluates ROC-AUC, PR-AUC, Precision, Recall, F1, Accuracy, Brier score, and **Expected Net Retention Value**:
     - Retention offer cost: `$50` per flagged customer
     - Customer Lifetime Value (CLV): `$500`
     - Retention save success rate: `45%` ($225 expected gross save per true churner targeted)
   - Optimizes each model's decision threshold using out-of-fold validation predictions to maximize Net Retention Value, then selects the best model on the held-out test set.

4. **FastAPI REST API (`src/api.py`)**
   - `GET /health` — Service readiness and loaded model status
   - `GET /model-info` — Benchmark metrics and optimal decision threshold
   - `POST /predict` — Single-customer churn probability, binary prediction, risk tier, and recommended action
   - `POST /predict/batch` — Batch scoring endpoint
   - Interactive OpenAPI/Swagger UI available at `/docs`.

## Quickstart

### 1. Install Dependencies
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Train & Evaluate Models
```bash
python -m src.train
```

### 3. Run Tests
```bash
pytest -v
```

### 4. Start the REST API
```bash
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Open Swagger UI at `http://127.0.0.1:8000/docs`, or send a prediction request:

```bash
curl -X POST "http://127.0.0.1:8000/predict" ^
  -H "Content-Type: application/json" ^
  -d "{\"gender\":\"Female\",\"SeniorCitizen\":0,\"Partner\":\"No\",\"Dependents\":\"No\",\"tenure\":3,\"PhoneService\":\"Yes\",\"MultipleLines\":\"No\",\"InternetService\":\"Fiber optic\",\"OnlineSecurity\":\"No\",\"OnlineBackup\":\"No\",\"DeviceProtection\":\"No\",\"TechSupport\":\"No\",\"StreamingTV\":\"Yes\",\"StreamingMovies\":\"Yes\",\"Contract\":\"Month-to-month\",\"PaperlessBilling\":\"Yes\",\"PaymentMethod\":\"Electronic check\",\"MonthlyCharges\":89.85,\"TotalCharges\":269.55}"
```
