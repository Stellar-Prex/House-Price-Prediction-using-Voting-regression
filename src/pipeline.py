"""End-to-end House Price Prediction pipeline using Voting Regression."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestRegressor,
    VotingRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

NUMERIC_FEATURES = [
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "waterfront",
    "view",
    "condition",
    "grade",
    "sqft_above",
    "sqft_basement",
    "lat",
    "long",
    "sqft_living15",
    "sqft_lot15",
    "sale_year",
    "sale_month",
    "house_age",
    "is_renovated",
    "years_since_renovation",
    "log_sqft_living",
    "log_sqft_lot",
]

CATEGORICAL_FEATURES = ["zipcode"]

MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_dataset(path: str | Path = "kc_house_data.csv") -> pd.DataFrame:
    """Load the King County housing dataset from CSV or Excel."""
    file_path = Path(path)
    if file_path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(file_path)
    return pd.read_csv(file_path)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Parse temporal fields, engineer age/renovation features, and normalize skewed metrics."""
    data = df.copy()
    parsed_date = pd.to_datetime(data["date"].astype(str).str.slice(0, 8), format="%Y%m%d")
    data["sale_year"] = parsed_date.dt.year
    data["sale_month"] = parsed_date.dt.month

    data["house_age"] = (data["sale_year"] - data["yr_built"]).clip(lower=0)
    data["is_renovated"] = (data["yr_renovated"] > 0).astype(int)
    data["years_since_renovation"] = np.where(
        data["yr_renovated"] > 0,
        (data["sale_year"] - data["yr_renovated"]).clip(lower=0),
        data["house_age"],
    )

    data["log_sqft_living"] = np.log1p(data["sqft_living"].clip(lower=0))
    data["log_sqft_lot"] = np.log1p(data["sqft_lot"].clip(lower=0))
    data["zipcode"] = data["zipcode"].astype(str)
    return data


def build_preprocessor() -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer for numeric scaling and zipcode encoding."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute R2, MAE, MSE, and RMSE regression metrics."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
    }


def get_candidate_models(random_state: int = 42) -> dict[str, Any]:
    """Return candidate regression models for comparative benchmarking."""
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=10.0),
        "Decision Tree": DecisionTreeRegressor(max_depth=12, random_state=random_state),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=18, random_state=random_state, n_jobs=-1
        ),
        "Gradient Boosting (GBM)": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=4, random_state=random_state
        ),
        "XGBoost": XGBRegressor(
            n_estimators=250,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def train_and_benchmark(
    data_path: str | Path = "kc_house_data.csv",
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run preprocessing, benchmark individual models, and train the VotingRegressor."""
    raw_df = load_dataset(data_path)
    df = engineer_features(raw_df)

    X = df[MODEL_FEATURES]
    y = df["price"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    preprocessor = build_preprocessor()
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out()

    candidates = get_candidate_models(random_state=random_state)
    results = []
    fitted_models = {}

    for name, model in candidates.items():
        model.fit(X_train_proc, y_train)
        preds = model.predict(X_test_proc)
        metrics = evaluate_predictions(y_test, preds)
        results.append({"Model": name, **metrics})
        fitted_models[name] = model

    benchmark_df = (
        pd.DataFrame(results).sort_values(by="R2", ascending=False).reset_index(drop=True)
    )

    # Ensemble the top 3 tree-based/boosting models
    voting_regressor = VotingRegressor(
        estimators=[
            ("rf", fitted_models["Random Forest"]),
            ("gbm", fitted_models["Gradient Boosting (GBM)"]),
            ("xgb", fitted_models["XGBoost"]),
        ]
    )
    voting_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("regressor", voting_regressor),
        ]
    )
    voting_pipeline.fit(X_train, y_train)
    voting_preds = voting_pipeline.predict(X_test)
    voting_metrics = evaluate_predictions(y_test, voting_preds)

    return {
        "raw_df": raw_df,
        "engineered_df": df,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "benchmark_df": benchmark_df,
        "fitted_models": fitted_models,
        "voting_pipeline": voting_pipeline,
        "voting_metrics": voting_metrics,
        "voting_preds": voting_preds,
        "feature_names": feature_names,
    }


def predict_house_price(
    sample_house: dict[str, Any],
    pipeline: Pipeline,
) -> float:
    """Predict the market value of an unpriced sample property from raw input features."""
    sample_df = pd.DataFrame([sample_house])
    engineered = engineer_features(sample_df)
    prediction = pipeline.predict(engineered[MODEL_FEATURES])[0]
    return float(prediction)


if __name__ == "__main__":
    output = train_and_benchmark("kc_house_data.csv")
    print("=== Individual Model Benchmark ===")
    print(output["benchmark_df"].to_string(index=False))
    print("\n=== Voting Regressor (RF + GBM + XGBoost) ===")
    for k, v in output["voting_metrics"].items():
        print(f"{k}: {v:,.4f}")
