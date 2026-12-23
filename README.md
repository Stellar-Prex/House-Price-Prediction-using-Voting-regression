<h1 align="center">Team Analytics Avengers</h1>

# House Price Prediction using Voting Regression

An end-to-end supervised continuous regression project that estimates residential property market values (`price`) in King County (`kc_house_data.xlsx`, 21,613 records, 21 columns) using **Exploratory Data Analysis (EDA)**, **leakage-free Feature Engineering**, **Model Benchmarking**, a **Voting Regressor Ensemble** (`RandomForestRegressor` + `GradientBoostingRegressor` + `XGBRegressor`), **Feature Importance Explainability**, and an **End-to-End Inference Pipeline**.

## Project Structure

- `kc_house_data.xlsx` — King County housing dataset (21,613 rows × 21 columns, 0 missing values)
- `house_price_pipeline.py` — Complete, modular Python pipeline (EDA, preprocessing, model benchmarking, Voting Regressor training, explainability, and inference)
- `House_Price_Prediction_Voting_Regression.ipynb` — Interactive Jupyter / Google Colab notebook mirroring the full workflow
- `models/voting_regressor_bundle.joblib` — Persisted `HousePricePreprocessor` + `VotingRegressor` bundle
- `outputs/` — Generated EDA, benchmarking, diagnostic, and feature importance visualizations
- `requirements.txt` — Python dependencies

## Results Summary (80/20 Train/Test Split)

| Model | $R^2$ | MAE | RMSE |
|---|---:|---:|---:|
| **Voting Regressor (Weighted `[1, 2, 2]`)** | **0.8861** | **\$65,973** | **\$131,199** |
| Voting Regressor (Unweighted `[1, 1, 1]`) | 0.8851 | \$66,331 | \$131,819 |
| XGBoost (`XGBRegressor`) | 0.8837 | \$66,308 | \$132,588 |
| Gradient Boosting (`GradientBoostingRegressor`) | 0.8795 | \$67,206 | \$134,995 |
| Random Forest (`RandomForestRegressor`) | 0.8685 | \$71,950 | \$141,011 |
| Linear Regression | 0.7955 | \$101,292 | \$175,844 |
| Ridge Regression | 0.7950 | \$101,279 | \$176,039 |
| Decision Tree | 0.7765 | \$91,776 | \$183,829 |

## Quickstart

```bash
pip install -r requirements.txt
python3 house_price_pipeline.py
```
