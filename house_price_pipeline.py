"""
House Price Prediction using Voting Regression.

End-to-end supervised continuous regression pipeline covering:
1. Dataset loading & validation
2. Exploratory Data Analysis (EDA) & visualization
3. Temporal, renovation, spatial, and target-encoded feature engineering
4. Comparative benchmarking of individual regression models
5. VotingRegressor ensemble (Random Forest + Gradient Boosting + XGBoost)
6. Feature importance explainability
7. End-to-end inference pipeline for unpriced sample homes
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestRegressor,
    VotingRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor


RANDOM_STATE = 42
OUTPUT_DIR = Path("outputs")
MODEL_DIR = Path("models")


def load_dataset(filepath: str | Path = "kc_house_data.xlsx") -> pd.DataFrame:
    """Load the King County housing dataset from Excel or CSV."""
    path = Path(filepath)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        # Row 0 is the sheet title ('kc_house_data'); row 1 contains column headers.
        df = pd.read_excel(path, header=1)
    else:
        df = pd.read_csv(path)

    # Drop any completely empty columns or rows if present
    df = df.dropna(how="all").reset_index(drop=True)
    return df


def run_eda(df: pd.DataFrame, output_dir: Path = OUTPUT_DIR) -> dict[str, Any]:
    """Generate EDA visualizations and return summary statistics."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="muted")

    # 1. Target & Spatial Distributions
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    sns.histplot(df["price"] / 1e3, bins=60, kde=True, ax=axes[0, 0], color="#2b5c8f")
    axes[0, 0].set_title("House Price Distribution ($ Thousands)")
    axes[0, 0].set_xlabel("Price ($K)")

    sns.histplot(np.log1p(df["price"]), bins=60, kde=True, ax=axes[0, 1], color="#1f8a70")
    axes[0, 1].set_title("Log-Transformed Price Distribution: log1p(price)")
    axes[0, 1].set_xlabel("log1p(price)")

    sns.histplot(df["sqft_living"], bins=60, kde=True, ax=axes[1, 0], color="#e07a5f")
    axes[1, 0].set_title("Living Area Distribution (sqft_living)")
    axes[1, 0].set_xlabel("sqft_living")

    sns.histplot(np.log1p(df["sqft_lot"]), bins=60, kde=True, ax=axes[1, 1], color="#81b29a")
    axes[1, 1].set_title("Log-Transformed Lot Size Distribution: log1p(sqft_lot)")
    axes[1, 1].set_xlabel("log1p(sqft_lot)")

    plt.tight_layout()
    plt.savefig(output_dir / "01_target_and_spatial_distributions.png", dpi=150)
    plt.close(fig)

    # 2. Quality, Aesthetics & Waterfront Relationships
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    sns.boxplot(x="grade", y=df["price"] / 1e3, data=df, ax=axes[0, 0], palette="viridis", hue="grade", legend=False)
    axes[0, 0].set_title("Price ($K) by Construction Grade")
    axes[0, 0].set_ylabel("Price ($K)")

    sns.boxplot(x="condition", y=df["price"] / 1e3, data=df, ax=axes[0, 1], palette="coolwarm", hue="condition", legend=False)
    axes[0, 1].set_title("Price ($K) by Property Condition")
    axes[0, 1].set_ylabel("Price ($K)")

    sns.boxplot(x="waterfront", y=df["price"] / 1e3, data=df, ax=axes[1, 0], palette="Set2", hue="waterfront", legend=False)
    axes[1, 0].set_title("Price ($K) by Waterfront (0 = No, 1 = Yes)")
    axes[1, 0].set_ylabel("Price ($K)")

    sns.boxplot(x="view", y=df["price"] / 1e3, data=df, ax=axes[1, 1], palette="magma", hue="view", legend=False)
    axes[1, 1].set_title("Price ($K) by View Rating (0-4)")
    axes[1, 1].set_ylabel("Price ($K)")

    plt.tight_layout()
    plt.savefig(output_dir / "02_quality_and_waterfront_analysis.png", dpi=150)
    plt.close(fig)

    # 3. Geospatial Coordinate Map & Top Zipcodes
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    clipped_price = np.clip(df["price"], df["price"].quantile(0.01), df["price"].quantile(0.98))
    sc = axes[0].scatter(
        df["long"],
        df["lat"],
        c=clipped_price / 1e3,
        cmap="plasma",
        alpha=0.45,
        s=8,
    )
    plt.colorbar(sc, ax=axes[0], label="Price ($K, clipped at 98th pct)")
    axes[0].set_title("Geospatial Distribution of House Prices (King County)")
    axes[0].set_xlabel("Longitude")
    axes[0].set_ylabel("Latitude")

    top_zips = (
        df.groupby("zipcode")["price"]
        .median()
        .sort_values(ascending=False)
        .head(12)
        / 1e3
    )
    sns.barplot(x=top_zips.values, y=top_zips.index.astype(str), ax=axes[1], palette="rocket", hue=top_zips.index.astype(str), legend=False)
    axes[1].set_title("Top 12 Zipcodes by Median House Price ($K)")
    axes[1].set_xlabel("Median Price ($K)")
    axes[1].set_ylabel("Zipcode")

    plt.tight_layout()
    plt.savefig(output_dir / "03_geospatial_price_map.png", dpi=150)
    plt.close(fig)

    # 4. Correlation Heatmap
    numeric_cols = df.select_dtypes(include=[np.number]).drop(columns=["id"], errors="ignore")
    corr = numeric_cols.corr()
    fig, ax = plt.subplots(figsize=(14, 11))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, linewidths=0.4, ax=ax, annot_kws={"size": 8})
    ax.set_title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(output_dir / "04_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_values": int(df.isnull().sum().sum()),
        "price_mean": float(df["price"].mean()),
        "price_median": float(df["price"].median()),
        "price_min": float(df["price"].min()),
        "price_max": float(df["price"].max()),
        "price_skew": float(df["price"].skew()),
        "sqft_living_skew": float(df["sqft_living"].skew()),
    }


@dataclass
class HousePricePreprocessor:
    """
    Leakage-free feature engineering & preprocessing transformer.

    Fits zipcode smoothed target encoding, missing-value medians, and
    StandardScaler strictly on training data, and applies identical
    transformations during validation and single-sample inference.
    """

    smoothing: float = 20.0
    skewed_cols: list[str] = field(
        default_factory=lambda: [
            "sqft_living",
            "sqft_lot",
            "sqft_above",
            "sqft_living15",
            "sqft_lot15",
        ]
    )
    global_price_mean_: float = 0.0
    zipcode_target_map_: dict[int, float] = field(default_factory=dict)
    numeric_medians_: dict[str, float] = field(default_factory=dict)
    scaler_: StandardScaler = field(default_factory=StandardScaler)
    feature_names_: list[str] = field(default_factory=list)

    @staticmethod
    def _engineer_base_features(df: pd.DataFrame) -> pd.DataFrame:
        data = df.copy()
        data = data.drop(columns=["id"], errors="ignore")

        # Parse temporal sale date
        parsed_date = pd.to_datetime(data["date"].astype(str).str.slice(0, 8), format="%Y%m%d", errors="coerce")
        data["sale_year"] = parsed_date.dt.year.fillna(2014).astype(int)
        data["sale_month"] = parsed_date.dt.month.fillna(6).astype(int)
        data["sale_dayofweek"] = parsed_date.dt.dayofweek.fillna(0).astype(int)
        data = data.drop(columns=["date"])

        # Age & renovation decay features
        data["house_age"] = np.maximum(0, data["sale_year"] - data["yr_built"])
        data["is_renovated"] = (data["yr_renovated"] > 0).astype(int)
        data["years_since_renovation"] = np.where(
            data["yr_renovated"] > 0,
            np.maximum(0, data["sale_year"] - data["yr_renovated"]),
            data["house_age"],
        )

        # Structural & neighborhood benchmark ratios
        data["basement_ratio"] = data["sqft_basement"] / (data["sqft_living"] + 1e-5)
        data["living_to_neighbor15"] = data["sqft_living"] / (data["sqft_living15"] + 1e-5)
        data["lot_to_neighbor15"] = data["sqft_lot"] / (data["sqft_lot15"] + 1e-5)
        data["total_rooms"] = data["bedrooms"] + data["bathrooms"]
        data["zipcode"] = data["zipcode"].astype(int)
        return data

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "HousePricePreprocessor":
        data = self._engineer_base_features(X)

        # Smoothed target encoding for zipcode (fitted only on training set)
        self.global_price_mean_ = float(y.mean())
        temp = pd.DataFrame({"zipcode": data["zipcode"], "price": y.values})
        stats = temp.groupby("zipcode")["price"].agg(["count", "mean"])
        smoothed = (
            (stats["count"] * stats["mean"] + self.smoothing * self.global_price_mean_)
            / (stats["count"] + self.smoothing)
        )
        self.zipcode_target_map_ = {int(k): float(v) for k, v in smoothed.items()}
        data["zipcode_encoded"] = data["zipcode"].map(self.zipcode_target_map_).fillna(self.global_price_mean_)
        data = data.drop(columns=["zipcode"])

        # Log1p normalize right-skewed spatial features
        for col in self.skewed_cols:
            if col in data.columns:
                data[f"{col}_log"] = np.log1p(np.maximum(0, data[col]))

        self.feature_names_ = list(data.columns)
        self.numeric_medians_ = {col: float(data[col].median()) for col in self.feature_names_}
        data = data.fillna(self.numeric_medians_)

        self.scaler_.fit(data[self.feature_names_])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        data = self._engineer_base_features(X)
        data["zipcode_encoded"] = data["zipcode"].map(self.zipcode_target_map_).fillna(self.global_price_mean_)
        data = data.drop(columns=["zipcode"])

        for col in self.skewed_cols:
            if col in data.columns:
                data[f"{col}_log"] = np.log1p(np.maximum(0, data[col]))

        for col in self.feature_names_:
            if col not in data.columns:
                data[col] = self.numeric_medians_[col]
            else:
                data[col] = data[col].fillna(self.numeric_medians_[col])

        scaled = self.scaler_.transform(data[self.feature_names_])
        return pd.DataFrame(scaled, columns=self.feature_names_, index=X.index)

    def fit_transform(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        return self.fit(X, y).transform(X)


def evaluate_predictions(y_true: np.ndarray | pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Compute R2, MAE, MSE, and RMSE."""
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
    }


def benchmark_individual_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: Path = OUTPUT_DIR,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Train and compare individual regression models to identify the top 3."""
    candidates: dict[str, Any] = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=10.0, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeRegressor(max_depth=14, min_samples_leaf=5, random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=22,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "Gradient Boosting (GBM)": GradientBoostingRegressor(
            n_estimators=300,
            learning_rate=0.07,
            max_depth=5,
            subsample=0.85,
            random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.5,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }

    records = []
    fitted_models = {}
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        metrics = evaluate_predictions(y_test, preds)
        records.append({"Model": name, **metrics})
        fitted_models[name] = model

    results_df = pd.DataFrame(records).sort_values(by="R2", ascending=False).reset_index(drop=True)

    # Plot benchmark comparison
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    sns.barplot(x="R2", y="Model", data=results_df, ax=axes[0], palette="viridis", hue="Model", legend=False)
    axes[0].set_title("Model Benchmark: R² Score (Higher is Better)")
    axes[0].set_xlim(max(0, results_df["R2"].min() - 0.05), 1.0)

    sns.barplot(x=results_df["RMSE"] / 1e3, y="Model", data=results_df, ax=axes[1], palette="magma", hue="Model", legend=False)
    axes[1].set_title("Model Benchmark: RMSE ($K, Lower is Better)")
    axes[1].set_xlabel("RMSE ($ Thousands)")

    plt.tight_layout()
    plt.savefig(output_dir / "05_model_benchmark_comparison.png", dpi=150)
    plt.close(fig)

    return results_df, fitted_models


def train_and_evaluate_voting_regressor(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: Path = OUTPUT_DIR,
) -> tuple[VotingRegressor, pd.DataFrame, pd.DataFrame]:
    """
    Combine the top 3 individual models (Random Forest, Gradient Boosting, XGBoost)
    into a VotingRegressor, evaluate unweighted vs weighted configurations, and
    generate diagnostic & feature importance plots.
    """
    rf = RandomForestRegressor(
        n_estimators=200,
        max_depth=22,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    gbm = GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.07,
        max_depth=5,
        subsample=0.85,
        random_state=RANDOM_STATE,
    )
    xgb = XGBRegressor(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=1.5,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )

    unweighted_vr = VotingRegressor(
        estimators=[("rf", rf), ("gbm", gbm), ("xgb", xgb)],
        weights=None,
    )
    unweighted_vr.fit(X_train, y_train)
    unweighted_preds = unweighted_vr.predict(X_test)
    unweighted_metrics = evaluate_predictions(y_test, unweighted_preds)

    # Weighted Voting Regressor giving slightly higher weight to boosting models
    weighted_vr = VotingRegressor(
        estimators=[
            ("rf", RandomForestRegressor(n_estimators=200, max_depth=22, min_samples_leaf=2, n_jobs=-1, random_state=RANDOM_STATE)),
            ("gbm", GradientBoostingRegressor(n_estimators=300, learning_rate=0.07, max_depth=5, subsample=0.85, random_state=RANDOM_STATE)),
            ("xgb", XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.85, colsample_bytree=0.85, reg_lambda=1.5, n_jobs=-1, random_state=RANDOM_STATE)),
        ],
        weights=[1, 2, 2],
    )
    weighted_vr.fit(X_train, y_train)
    weighted_preds = weighted_vr.predict(X_test)
    weighted_metrics = evaluate_predictions(y_test, weighted_preds)

    # Select best ensemble
    if weighted_metrics["R2"] >= unweighted_metrics["R2"]:
        best_vr = weighted_vr
        best_preds = weighted_preds
    else:
        best_vr = unweighted_vr
        best_preds = unweighted_preds

    ensemble_comparison = pd.DataFrame([
        {"Model": "Voting Regressor (Unweighted [1,1,1])", **unweighted_metrics},
        {"Model": "Voting Regressor (Weighted [1,2,2])", **weighted_metrics},
    ])

    # Diagnostic Plots: Actual vs Predicted & Residuals
    residuals = y_test.values - best_preds
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    axes[0].scatter(y_test / 1e3, best_preds / 1e3, alpha=0.35, s=12, color="#2b5c8f")
    max_val = max(y_test.max(), best_preds.max()) / 1e3
    axes[0].plot([0, max_val], [0, max_val], "r--", lw=2, label="Ideal Prediction (y = x)")
    axes[0].set_title("Voting Regressor: Actual vs. Predicted Prices ($K)")
    axes[0].set_xlabel("Actual Price ($K)")
    axes[0].set_ylabel("Predicted Price ($K)")
    axes[0].legend()

    sns.histplot(residuals / 1e3, bins=60, kde=True, ax=axes[1], color="#e07a5f")
    axes[1].axvline(0, color="black", linestyle="--", lw=1.5)
    axes[1].set_title("Voting Regressor: Prediction Residuals ($K)")
    axes[1].set_xlabel("Residual = Actual - Predicted ($K)")

    plt.tight_layout()
    plt.savefig(output_dir / "06_voting_regressor_diagnostics.png", dpi=150)
    plt.close(fig)

    # Feature Importances (averaged normalized importances across RF, GBM, XGB)
    feature_names = list(X_train.columns)
    imp_df = pd.DataFrame({"Feature": feature_names})
    for est_name, est in best_vr.named_estimators_.items():
        raw_imp = est.feature_importances_
        imp_df[est_name.upper()] = raw_imp / raw_imp.sum()
    imp_df["Ensemble Mean Importance"] = imp_df[["RF", "GBM", "XGB"]].mean(axis=1)
    imp_df = imp_df.sort_values(by="Ensemble Mean Importance", ascending=False).reset_index(drop=True)

    top_imp = imp_df.head(15)
    fig, ax = plt.subplots(figsize=(11, 7))
    sns.barplot(x="Ensemble Mean Importance", y="Feature", data=top_imp, ax=ax, palette="crest", hue="Feature", legend=False)
    ax.set_title("Top 15 House Price Drivers (Voting Regressor Feature Importances)")
    ax.set_xlabel("Normalized Mean Importance")
    plt.tight_layout()
    plt.savefig(output_dir / "07_feature_importances.png", dpi=150)
    plt.close(fig)

    return best_vr, ensemble_comparison, imp_df


def save_bundle(
    preprocessor: HousePricePreprocessor,
    model: VotingRegressor,
    bundle_path: Path = MODEL_DIR / "voting_regressor_bundle.joblib",
) -> Path:
    """Persist fitted preprocessor and VotingRegressor model together."""
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"preprocessor": preprocessor, "model": model}, bundle_path)
    return bundle_path


def predict_house_price(
    raw_property: dict[str, Any],
    bundle_path: Path = MODEL_DIR / "voting_regressor_bundle.joblib",
) -> float:
    """
    End-to-end inference function for an unpriced sample property.

    Applies all fitted feature engineering and scaling transformations,
    and returns the predicted continuous market value in USD.
    """
    bundle = joblib.load(bundle_path)
    preprocessor: HousePricePreprocessor = bundle["preprocessor"]
    model: VotingRegressor = bundle["model"]

    input_df = pd.DataFrame([raw_property])
    X_processed = preprocessor.transform(input_df)
    predicted_price = float(model.predict(X_processed)[0])
    return predicted_price


def main() -> None:
    print("1. Loading dataset...")
    df = load_dataset("kc_house_data.xlsx")
    print(f"   Dataset loaded: {df.shape[0]:,} rows x {df.shape[1]} columns")

    print("2. Running Exploratory Data Analysis (EDA)...")
    eda_stats = run_eda(df)
    print(f"   Missing values: {eda_stats['missing_values']}")
    print(f"   Price: mean=${eda_stats['price_mean']:,.0f}, median=${eda_stats['price_median']:,.0f}, skew={eda_stats['price_skew']:.2f}")

    print("3. Splitting & preprocessing (leakage-free)...")
    X = df.drop(columns=["price"])
    y = df["price"]
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )
    preprocessor = HousePricePreprocessor()
    X_train = preprocessor.fit_transform(X_train_raw, y_train)
    X_test = preprocessor.transform(X_test_raw)
    print(f"   Engineered feature count: {X_train.shape[1]}")

    print("4. Benchmarking individual regression algorithms...")
    benchmark_df, _ = benchmark_individual_models(X_train, y_train, X_test, y_test)
    print(benchmark_df.to_string(index=False))

    print("\n5. Training & evaluating Voting Regressor (Top 3: RF + GBM + XGBoost)...")
    best_vr, ensemble_df, imp_df = train_and_evaluate_voting_regressor(X_train, y_train, X_test, y_test)
    print(ensemble_df.to_string(index=False))

    print("\n6. Top 10 Feature Importances:")
    print(imp_df[["Feature", "Ensemble Mean Importance"]].head(10).to_string(index=False))

    bundle_path = save_bundle(preprocessor, best_vr)
    print(f"\n7. Saved inference bundle to {bundle_path}")

    sample_home = {
        "date": "20141013T000000",
        "bedrooms": 4,
        "bathrooms": 2.5,
        "sqft_living": 2650,
        "sqft_lot": 7500,
        "floors": 2.0,
        "waterfront": 0,
        "view": 1,
        "condition": 4,
        "grade": 9,
        "sqft_above": 2150,
        "sqft_basement": 500,
        "yr_built": 1998,
        "yr_renovated": 0,
        "zipcode": 98052,
        "lat": 47.684,
        "long": -122.115,
        "sqft_living15": 2480,
        "sqft_lot15": 7800,
    }
    est_price = predict_house_price(sample_home, bundle_path=bundle_path)
    print(f"\n8. Sample Property Estimated Market Value: ${est_price:,.2f}")


if __name__ == "__main__":
    main()
