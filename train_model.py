"""
=============================================================================
TRAIN MODEL — AI-Powered Cycle Time Optimization for Precast Yards
=============================================================================
Author  : AI Engineer (Prototype)
Purpose : Load UCI Concrete Compressive Strength dataset, preprocess,
          train Linear Regression and Random Forest models, evaluate,
          and save the best model to /models directory.
=============================================================================
"""

import os
import warnings
import pandas as pd
import numpy as np
import joblib
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score
)
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────
DATA_PATH   = "data/concrete_data.csv"
MODEL_DIR   = "models"
ASSET_DIR   = "assets"
RANDOM_SEED = 42

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(ASSET_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# STEP 1 — LOAD DATA
# ─────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    """Load CSV dataset and standardise column names."""
    print(f"\n{'='*60}")
    print("  STEP 1 — Loading Dataset")
    print(f"{'='*60}")

    df = pd.read_csv(path)

    # Rename columns to short, clean names
    df.columns = [
        "cement",          # kg/m³
        "slag",            # kg/m³
        "fly_ash",         # kg/m³
        "water",           # kg/m³
        "superplasticizer",# kg/m³
        "coarse_agg",      # kg/m³
        "fine_agg",        # kg/m³
        "age_days",        # days
        "strength_mpa",    # target — MPa
    ]

    print(f"  → Dataset shape       : {df.shape}")
    print(f"  → Total features      : {df.shape[1] - 1}")
    print(f"  → Target column       : strength_mpa")
    print(f"  → Missing values      : {df.isnull().sum().sum()}")
    print(f"\n  → Descriptive statistics:")
    print(df.describe().to_string())
    return df


# ─────────────────────────────────────────────
# STEP 2 — PREPROCESSING
# ─────────────────────────────────────────────
def preprocess(df: pd.DataFrame):
    """
    Preprocessing pipeline:
      1. Drop duplicates
      2. Handle missing values (median imputation)
      3. Feature engineering — w/c ratio, binder content
      4. Feature / target split
      5. Train-test split (80 / 20)
    """
    print(f"\n{'='*60}")
    print("  STEP 2 — Preprocessing")
    print(f"{'='*60}")

    # 2a. Remove exact duplicates
    before = len(df)
    df = df.drop_duplicates()
    print(f"  → Duplicates removed  : {before - len(df)}")

    # 2b. Impute any residual NaNs with column median
    for col in df.columns:
        if df[col].isnull().any():
            df[col].fillna(df[col].median(), inplace=True)
    print(f"  → Missing after impute: {df.isnull().sum().sum()}")

    # 2c. Feature engineering
    df["wc_ratio"]       = df["water"] / (df["cement"] + 1e-9)  # water-cement ratio
    df["binder_content"] = df["cement"] + df["slag"] + df["fly_ash"]  # total cementitious

    feature_cols = [
        "cement", "slag", "fly_ash", "water",
        "superplasticizer", "coarse_agg", "fine_agg",
        "age_days", "wc_ratio", "binder_content",
    ]

    X = df[feature_cols]
    y = df["strength_mpa"]

    # 2d. Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_SEED
    )

    print(f"  → Train samples       : {X_train.shape[0]}")
    print(f"  → Test  samples       : {X_test.shape[0]}")
    print(f"  → Feature count       : {X_train.shape[1]}")

    return X_train, X_test, y_train, y_test, feature_cols


# ─────────────────────────────────────────────
# STEP 3 — MODEL TRAINING
# ─────────────────────────────────────────────
def evaluate_model(name, pipeline, X_train, X_test, y_train, y_test):
    """Fit a pipeline and return metrics dict."""
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    # Cross-validation R²
    cv_scores = cross_val_score(
        pipeline, X_train, y_train, cv=5, scoring="r2"
    )

    metrics = {
        "R2"       : r2_score(y_test, y_pred),
        "RMSE"     : np.sqrt(mean_squared_error(y_test, y_pred)),
        "MAE"      : mean_absolute_error(y_test, y_pred),
        "CV_R2_mean": cv_scores.mean(),
        "CV_R2_std" : cv_scores.std(),
    }

    print(f"\n  ── {name} ──")
    for k, v in metrics.items():
        print(f"     {k:15s}: {v:.4f}")

    return metrics, y_pred


def train_models(X_train, X_test, y_train, y_test):
    """
    Train three models:
        1. Linear Regression  (baseline)
        2. Random Forest      (ensemble)
        3. Gradient Boosting  (boosting)
    Return best pipeline + results dict.
    """
    print(f"\n{'='*60}")
    print("  STEP 3 — Model Training & Evaluation")
    print(f"{'='*60}")

    # ── Linear Regression (with scaling)
    lr_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model",  LinearRegression()),
    ])

    # ── Random Forest
    rf_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model",  RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_split=4,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=RANDOM_SEED,
        )),
    ])

    # ── Gradient Boosting
    gb_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model",  GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.08,
            max_depth=5,
            random_state=RANDOM_SEED,
        )),
    ])

    candidates = {
        "Linear Regression"   : lr_pipeline,
        "Random Forest"       : rf_pipeline,
        "Gradient Boosting"   : gb_pipeline,
    }

    results = {}
    predictions = {}

    for name, pipeline in candidates.items():
        metrics, y_pred = evaluate_model(
            name, pipeline, X_train, X_test, y_train, y_test
        )
        results[name]     = {"metrics": metrics, "pipeline": pipeline}
        predictions[name] = y_pred

    # ── Select best model by test R²
    best_name = max(results, key=lambda n: results[n]["metrics"]["R2"])
    best_pipeline = results[best_name]["pipeline"]

    print(f"\n  ★ Best Model → {best_name}")
    print(f"    R²  : {results[best_name]['metrics']['R2']:.4f}")
    print(f"    RMSE: {results[best_name]['metrics']['RMSE']:.4f} MPa")
    print(f"    MAE : {results[best_name]['metrics']['MAE']:.4f} MPa")

    return best_name, best_pipeline, results, predictions


# ─────────────────────────────────────────────
# STEP 4 — SAVE ARTIFACTS
# ─────────────────────────────────────────────
def save_artifacts(best_name, best_pipeline, feature_cols, results):
    """Persist model pipeline, feature list, and metrics to /models."""
    print(f"\n{'='*60}")
    print("  STEP 4 — Saving Artifacts")
    print(f"{'='*60}")

    # Save best pipeline
    model_path = os.path.join(MODEL_DIR, "best_model.pkl")
    joblib.dump(best_pipeline, model_path)
    print(f"  → Model saved         : {model_path}")

    # Save feature column list
    feat_path = os.path.join(MODEL_DIR, "feature_cols.json")
    with open(feat_path, "w") as f:
        json.dump(feature_cols, f, indent=2)
    print(f"  → Features saved      : {feat_path}")

    # Save metrics summary
    metrics_summary = {
        name: {k: float(v) for k, v in data["metrics"].items()}
        for name, data in results.items()
    }
    metrics_summary["best_model"] = best_name
    metrics_path = os.path.join(MODEL_DIR, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics_summary, f, indent=2)
    print(f"  → Metrics saved       : {metrics_path}")

    return model_path


# ─────────────────────────────────────────────
# STEP 5 — DIAGNOSTIC PLOTS
# ─────────────────────────────────────────────
def generate_plots(
    best_name, best_pipeline, results, predictions,
    X_test, y_test, df_full, feature_cols
):
    """Generate and save evaluation plots to /assets."""
    print(f"\n{'='*60}")
    print("  STEP 5 — Generating Evaluation Plots")
    print(f"{'='*60}")

    sns.set_theme(style="whitegrid", palette="muted")
    ACCENT = "#1A73E8"

    # ── Plot 1: Actual vs Predicted (Best Model)
    y_pred_best = predictions[best_name]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        f"Model Evaluation — {best_name}",
        fontsize=14, fontweight="bold", color="#222"
    )

    ax = axes[0]
    ax.scatter(y_test, y_pred_best, alpha=0.55, color=ACCENT, s=18, label="Predicted")
    lims = [min(y_test.min(), y_pred_best.min()) - 2,
            max(y_test.max(), y_pred_best.max()) + 2]
    ax.plot(lims, lims, "r--", lw=1.5, label="Perfect fit")
    ax.set_xlabel("Actual Strength (MPa)", fontsize=11)
    ax.set_ylabel("Predicted Strength (MPa)", fontsize=11)
    ax.set_title("Actual vs Predicted", fontsize=12)
    ax.legend()
    r2 = results[best_name]["metrics"]["R2"]
    ax.text(0.05, 0.92, f"R² = {r2:.4f}", transform=ax.transAxes,
            fontsize=11, color="#333",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#EEF5FF"))

    # Residuals
    residuals = y_test - y_pred_best
    ax2 = axes[1]
    ax2.scatter(y_pred_best, residuals, alpha=0.5, color="#FF6B35", s=18)
    ax2.axhline(0, color="black", lw=1.2, linestyle="--")
    ax2.set_xlabel("Predicted Strength (MPa)", fontsize=11)
    ax2.set_ylabel("Residual (MPa)", fontsize=11)
    ax2.set_title("Residual Plot", fontsize=12)

    plt.tight_layout()
    p1 = os.path.join(ASSET_DIR, "eval_actual_vs_predicted.png")
    plt.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {p1}")

    # ── Plot 2: Model Comparison Bar Chart
    model_names = list(results.keys())
    r2_scores   = [results[n]["metrics"]["R2"]   for n in model_names]
    rmse_scores = [results[n]["metrics"]["RMSE"]  for n in model_names]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Model Comparison", fontsize=14, fontweight="bold")

    colors = ["#1A73E8", "#34A853", "#EA4335"]
    axes[0].bar(model_names, r2_scores, color=colors, alpha=0.82, edgecolor="white")
    for i, v in enumerate(r2_scores):
        axes[0].text(i, v + 0.005, f"{v:.3f}", ha="center", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("R² Score", fontsize=11)
    axes[0].set_title("R² Score Comparison", fontsize=12)
    axes[0].set_ylim([0, 1.05])

    axes[1].bar(model_names, rmse_scores, color=colors, alpha=0.82, edgecolor="white")
    for i, v in enumerate(rmse_scores):
        axes[1].text(i, v + 0.1, f"{v:.2f}", ha="center", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("RMSE (MPa)", fontsize=11)
    axes[1].set_title("RMSE Comparison (Lower = Better)", fontsize=12)

    plt.tight_layout()
    p2 = os.path.join(ASSET_DIR, "model_comparison.png")
    plt.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {p2}")

    # ── Plot 3: Feature Importance (Random Forest)
    try:
        rf_pipeline = results["Random Forest"]["pipeline"]
        importances = rf_pipeline.named_steps["model"].feature_importances_
        feat_df = pd.DataFrame({
            "Feature"   : feature_cols,
            "Importance": importances
        }).sort_values("Importance", ascending=True)

        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.barh(
            feat_df["Feature"], feat_df["Importance"],
            color=ACCENT, alpha=0.78, edgecolor="white"
        )
        ax.set_xlabel("Feature Importance (Gini)", fontsize=11)
        ax.set_title("Random Forest — Feature Importance", fontsize=13, fontweight="bold")
        for bar, val in zip(bars, feat_df["Importance"]):
            ax.text(val + 0.002, bar.get_y() + bar.get_height()/2,
                    f"{val:.3f}", va="center", fontsize=9)
        plt.tight_layout()
        p3 = os.path.join(ASSET_DIR, "feature_importance.png")
        plt.savefig(p3, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  → Saved: {p3}")
    except Exception as e:
        print(f"  → Feature importance skipped: {e}")

    # ── Plot 4: Strength vs Age (dataset overview)
    fig, ax = plt.subplots(figsize=(10, 5))
    sc = ax.scatter(
        df_full["age_days"], df_full["strength_mpa"],
        c=df_full["cement"], cmap="Blues", alpha=0.6, s=14
    )
    plt.colorbar(sc, ax=ax, label="Cement content (kg/m³)")
    ax.set_xlabel("Age (days)", fontsize=11)
    ax.set_ylabel("Compressive Strength (MPa)", fontsize=11)
    ax.set_title("Concrete Strength vs Curing Age (UCI Dataset)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    p4 = os.path.join(ASSET_DIR, "strength_vs_age.png")
    plt.savefig(p4, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {p4}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "═"*60)
    print("   AI-POWERED CYCLE TIME OPTIMIZER — Model Training")
    print("   Precast Yard Decision Support System")
    print("═"*60)

    # 1. Load
    df = load_data(DATA_PATH)

    # 2. Preprocess
    X_train, X_test, y_train, y_test, feature_cols = preprocess(df)

    # Create enriched df for plotting (add engineered features)
    df_plot = df.copy()
    df_plot["wc_ratio"]       = df_plot["water"] / (df_plot["cement"] + 1e-9)
    df_plot["binder_content"] = df_plot["cement"] + df_plot["slag"] + df_plot["fly_ash"]

    # 3. Train
    best_name, best_pipeline, results, predictions = train_models(
        X_train, X_test, y_train, y_test
    )

    # 4. Save artifacts
    save_artifacts(best_name, best_pipeline, feature_cols, results)

    # 5. Plots
    generate_plots(
        best_name, best_pipeline, results, predictions,
        X_test, y_test, df_plot, feature_cols
    )

    print(f"\n{'='*60}")
    print("  ✅  Training Complete!")
    print(f"{'='*60}")
    print(f"  Best model   : {best_name}")
    print(f"  R² (test)    : {results[best_name]['metrics']['R2']:.4f}")
    print(f"  RMSE (test)  : {results[best_name]['metrics']['RMSE']:.4f} MPa")
    print(f"  MAE  (test)  : {results[best_name]['metrics']['MAE']:.4f} MPa")
    print(f"\n  Run the dashboard with:")
    print(f"    streamlit run app.py\n")
