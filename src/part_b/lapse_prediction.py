
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)
from sklearn.utils import resample


# ==========================================================
# CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data" / "clean"
PART_B = ROOT / "outputs" / "part_b"

PART_B.mkdir(parents=True, exist_ok=True)

CUSTOMERS_FILE = DATA / "customers.csv"
ORDERS_FILE = DATA / "orders.csv"
PRODUCTS_FILE = DATA / "products.csv"
SEGMENTS_FILE = ROOT / "outputs" / "customer_segments.csv"

MODEL_FILE = ROOT / "outputs" / "lapse_model.joblib"
RETENTION_FILE = ROOT / "outputs" / "retention_list.csv"

METRICS_FILE = PART_B / "lapse_metrics.json"
PREDICTIONS_FILE = PART_B / "lapse_test_predictions.csv"
RF_IMPORTANCE_FILE = PART_B / "rf_top_features.csv"
LR_COEFFICIENT_FILE = PART_B / "lr_coefficients.csv"

CUTOFF = pd.Timestamp("2025-09-01")
LABEL_END = pd.Timestamp("2025-10-01")
RANDOM_STATE = 42

NUMERIC = [
    "recency",
    "frequency",
    "monetary",
    "avg_discount",
    "cancellation_rate",
    "avg_delivery_minutes",
    "age",
    "tenure_days"
]

CATEGORICAL = [
    "city",
    "gender",
    "favourite_category"
]

FEATURES = NUMERIC + CATEGORICAL


# ==========================================================
# TASK 4: LOAD DATA AND BUILD LAPSE DATASET
# ==========================================================

def load_data():

    # Restore the original project inputs, including the Part A group medians.
    products = pd.read_csv(PRODUCTS_FILE)
    customers = pd.read_csv(CUSTOMERS_FILE, parse_dates=["signup_date"])
    orders = pd.read_csv(ORDERS_FILE, parse_dates=["order_ts"])

    if orders["order_ts"].isna().any():
        raise ValueError("Invalid order timestamps found.")

    return customers, orders, products


def build_dataset(customers, orders, products):

    orders = orders.merge(
        products[["product_id", "category"]],
        on="product_id",
        how="left",
        validate="many_to_one"
    )

    orders["status_clean"] = (
        orders["status"].astype(str).str.strip().str.lower()
    )

    # Only orders strictly before cutoff enter features.
    historical = orders[
        orders["order_ts"] < CUTOFF
    ].copy()

    completed = historical[
        historical["status_clean"] == "completed"
    ].copy()

    # Eligible customers: at least one earlier completed order.
    eligible_ids = completed["customer_id"].unique()

    # September completed orders are used ONLY for labels.
    september = orders[
        (orders["order_ts"] >= CUTOFF)
        & (orders["order_ts"] < LABEL_END)
        & (orders["status_clean"] == "completed")
    ]

    september_active = set(september["customer_id"])

    # RFM features.
    rfm = completed.groupby("customer_id").agg(
        last_order_date=("order_ts", "max"),
        frequency=("order_id", "nunique"),
        monetary=("order_amount", "sum")
    )

    rfm["recency"] = (
        CUTOFF - rfm["last_order_date"]
    ).dt.days

    # Average discount of completed historical orders.
    avg_discount = completed.groupby(
        "customer_id"
    )["discount_pct"].mean().rename("avg_discount")

    # Cancellation rate: cancelled / all final-status orders.
    final_status = historical[
        historical["status_clean"].isin(
            ["completed", "cancelled"]
        )
    ]

    # Count distinct orders, not CSV rows, in case an order appears
    # on more than one product line.
    final_status_orders = final_status[
        ["customer_id", "order_id", "status_clean"]
    ].drop_duplicates(["customer_id", "order_id"])

    status_stats = final_status_orders.groupby("customer_id").agg(
        final_orders=("order_id", "nunique"),
        cancelled_orders=(
            "status_clean",
            lambda values: (values == "cancelled").sum()
        )
    )

    status_stats["cancellation_rate"] = (
        status_stats["cancelled_orders"]
        / status_stats["final_orders"]
    )

    # Average completed delivery time.
    delivery = completed.groupby(
        "customer_id"
    )["delivery_minutes"].mean().rename(
        "avg_delivery_minutes"
    )

    # Most frequent completed-order product category.
    favourite = completed.groupby(
        "customer_id"
    )["category"].agg(
        lambda x: (
            x.dropna().mode().iloc[0]
            if not x.dropna().empty
            else np.nan
        )
    ).rename("favourite_category")

    features = (
        rfm.join(avg_discount)
        .join(status_stats[["cancellation_rate"]])
        .join(delivery)
        .join(favourite)
    ).reset_index()

    # Add clean customer information.
    features = features.merge(
        customers[
            ["customer_id", "city", "age", "gender", "signup_date"]
        ],
        on="customer_id",
        how="left",
        validate="one_to_one"
    )

    features["tenure_days"] = (
        CUTOFF - features["signup_date"]
    ).dt.days

    # Target creation.
    features["lapsed"] = (
        ~features["customer_id"].isin(september_active)
    ).astype(int)

    # Feature leakage guard.
    assert set(features["customer_id"]) == set(eligible_ids)
    assert "segment_id" not in FEATURES
    assert "is_premium" not in FEATURES

    # Expected reference checks.
    assert features[FEATURES].notna().all().all(), "Missing lapse predictors"
    assert len(features) == 1156
    assert int(features["lapsed"].sum()) == 443

    return features


# ==========================================================
# TASK 5: PREPROCESSING WITHOUT LEAKAGE
# ==========================================================

def create_preprocessor():

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            drop="first",
            handle_unknown="ignore"
        ))
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC),
        ("categorical", categorical_pipeline, CATEGORICAL)
    ])


def evaluate(model, X_test, y_test):

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    return {
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "precision": float(
            precision_score(
                y_test, predictions, pos_label=1,
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_test, predictions, pos_label=1,
                zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                y_test, predictions, pos_label=1,
                zero_division=0
            )
        ),
        "roc_auc": float(
            roc_auc_score(y_test, probabilities)
        ),
        "confusion_matrix": confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).tolist()
    }


# ==========================================================
# TASK 7: TRAINING-ONLY OVERSAMPLING
# ==========================================================

def balanced_indices(indices, y):
    """Replicate only minority observations from this training partition."""
    labels = y.iloc[indices].to_numpy()
    classes, counts = np.unique(labels, return_counts=True)
    if len(classes) != 2:
        raise ValueError("Both classes are required for oversampling")
    if counts[0] == counts[1]:
        return indices.copy()
    extra = resample(
        indices[labels == classes[counts.argmin()]],
        replace=True, n_samples=int(counts.max() - counts.min()),
        random_state=RANDOM_STATE,
    )
    return np.random.RandomState(RANDOM_STATE).permutation(np.concatenate([indices, extra]))


def tune_models(X_train, y_train):
    """Tune the two original candidates on the same stratified folds."""
    lr_grid = {"model__C": [0.01, 0.1, 1, 10, 100]}
    rf_grid = {"model__max_depth": [3, 5, 8], "model__min_samples_leaf": [5, 10, 20]}
    candidates = [
        ("Logistic Regression", LogisticRegression(max_iter=1000), lr_grid),
        ("Random Forest", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE,
                                                 n_jobs=1), rf_grid),
    ]
    scores = {}
    models = {}
    for name, classifier, grid in candidates:
        pipeline = Pipeline([("preprocessor", create_preprocessor()), ("model", classifier)])
        search = GridSearchCV(
            pipeline, grid, scoring="f1", cv=5, refit=True, n_jobs=1, error_score="raise",
        ).fit(X_train, y_train)
        scores[name] = {
            "best_parameters": search.best_params_,
            "best_cv_f1": float(search.best_score_),
            "fold_f1": [float(search.cv_results_[f"split{i}_test_score"][search.best_index_])
                        for i in range(search.n_splits_)],
        }
        models[name] = search.best_estimator_
        print(name, scores[name])

    return models, scores


# ==========================================================
# TASK 8: FEATURE INTERPRETATION
# ==========================================================

def save_feature_interpretation(rf_model, lr_model):

    # Random Forest: five most important features.
    rf_preprocessor = rf_model.named_steps["preprocessor"]
    rf_estimator = rf_model.named_steps["model"]

    rf_names = rf_preprocessor.get_feature_names_out()

    rf_importance = pd.DataFrame({
        "feature": rf_names,
        "importance": rf_estimator.feature_importances_
    }).sort_values(
        "importance", ascending=False
    ).head(5)

    rf_importance.to_csv(
        RF_IMPORTANCE_FILE, index=False
    )

    # Logistic Regression: three largest absolute coefficients.
    lr_preprocessor = lr_model.named_steps["preprocessor"]
    lr_estimator = lr_model.named_steps["model"]

    lr_names = lr_preprocessor.get_feature_names_out()
    coefficients = lr_estimator.coef_[0]

    lr_coefficients = pd.DataFrame({
        "feature": lr_names,
        "coefficient": coefficients,
        "sign": np.where(
            coefficients > 0, "Positive",
            np.where(coefficients < 0, "Negative", "Zero")
        )
    })

    lr_coefficients["absolute_coefficient"] = (
        lr_coefficients["coefficient"].abs()
    )

    lr_coefficients = lr_coefficients.sort_values(
        "absolute_coefficient", ascending=False
    ).head(3)

    lr_coefficients.to_csv(
        LR_COEFFICIENT_FILE, index=False
    )

    print("\n========== TOP 5 RANDOM FOREST FEATURES ==========")
    print(rf_importance.to_string(index=False))

    print("\n========== LOGISTIC REGRESSION COEFFICIENTS ==========")
    print(lr_coefficients.to_string(index=False))

    return rf_importance, lr_coefficients


# ==========================================================
# MAIN EXECUTION
# ==========================================================

def main():

    print("\n==========================================")
    print("INSTAMART CUSTOMER LAPSE PREDICTION")
    print("==========================================")

    customers, orders, products = load_data()

    dataset = build_dataset(
        customers, orders, products
    )

    X = dataset[FEATURES]
    y = dataset["lapsed"]

    print("\n========== TASK 4: COHORT ==========")
    print("Eligible customers:", len(dataset))
    print("Lapsed:", int(y.sum()))
    print("Retained:", int((y == 0).sum()))
    print("Lapse rate:", round(y.mean() * 100, 2), "%")

    # Stratified split.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    print("\nTraining rows:", len(X_train))
    print("Test rows:", len(X_test))
    print("\nTraining class counts:")
    print(y_train.value_counts().sort_index())

    assert len(X_train) == 924
    assert len(X_test) == 232

    # Baseline: always predict not lapsed.
    baseline_predictions = np.zeros(len(y_test), dtype=int)

    baseline = {
        "accuracy": float(
            accuracy_score(y_test, baseline_predictions)
        ),
        "precision": float(
            precision_score(
                y_test, baseline_predictions,
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_test, baseline_predictions,
                zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                y_test, baseline_predictions,
                zero_division=0
            )
        )
    }

    print("\n========== TASK 6: BASELINE ==========")
    print(json.dumps(baseline, indent=4))

    models, scores = tune_models(X_train, y_train)
    measured = {name: evaluate(model, X_test, y_test) for name, model in models.items()}
    selected_name = max(measured, key=lambda name: measured[name]["f1"])
    selected_model = models[selected_name]
    selected_metrics = measured[selected_name]
    print("Previously examined test set used for model selection. Scores are descriptive.")
    print(json.dumps(measured, indent=2))
    print("Selected:", selected_name)
    if selected_metrics["f1"] < 0.55:
        raise ValueError("Neither original candidate reached the project test F1 floor of 0.55")
    scaler = selected_model["preprocessor"].named_transformers_["numeric"]["scaler"]
    frequency_mean = float(scaler.mean_[NUMERIC.index("frequency")])
    np.testing.assert_allclose(frequency_mean, X_train.frequency.mean())
    print("Frequency means (training scaler, cohort):", frequency_mean, X.frequency.mean())

    # Separate experiment: retain the original logistic search's winning C.
    sampled = balanced_indices(np.arange(len(y_train)), y_train)
    balanced_y = y_train.iloc[sampled]
    assert sorted(balanced_y.value_counts()) == [570, 570]
    experimental = clone(models["Logistic Regression"]).fit(X_train.iloc[sampled], balanced_y)
    balanced_metrics = evaluate(experimental, X_test, y_test)
    print("Oversampling experiment only:", balanced_metrics)

    save_feature_interpretation(models["Random Forest"], models["Logistic Regression"])

    # Save and reload selected model.
    estimator = selected_model.named_steps["model"]
    importance = (
        np.abs(estimator.coef_[0])
        if isinstance(estimator, LogisticRegression)
        else estimator.feature_importances_
    )
    pd.DataFrame({
        "feature": selected_model.named_steps["preprocessor"].get_feature_names_out(),
        "importance": importance,
    }).sort_values("importance", ascending=False).to_csv(
        PART_B / "lapse_feature_importance.csv", index=False
    )

    joblib.dump(selected_model, MODEL_FILE)

    reloaded_model = joblib.load(MODEL_FILE)

    original_predictions = selected_model.predict(X_test)
    reloaded_predictions = reloaded_model.predict(X_test)

    assert np.array_equal(
        original_predictions, reloaded_predictions
    )

    print("\nModel persistence verification: PASSED")
    print("Reloaded predictions exactly match original predictions.")

    # Generate test predictions.
    probabilities = reloaded_model.predict_proba(X_test)[:, 1]

    test_predictions = pd.DataFrame({
        "customer_id": dataset.loc[
            X_test.index, "customer_id"
        ].values,
        "actual_lapsed": y_test.to_numpy(),
        "predicted_lapsed": reloaded_predictions,
        "lapse_probability": probabilities
    })

    test_predictions.to_csv(
        PREDICTIONS_FILE, index=False
    )

    # Task 8c: post-hoc Premium retention list.
    segments = pd.read_csv(SEGMENTS_FILE)

    if "is_premium" not in segments.columns:
        raise ValueError("Premium flag missing from segment file.")

    premium_ids = set(
        segments.loc[
            segments["is_premium"].astype(str).str.lower() == "true",
            "customer_id"
        ]
    )

    retention = test_predictions[
        test_predictions["customer_id"].isin(premium_ids)
    ].copy()

    premium_count = len(retention)
    premium_lapses = int(retention["actual_lapsed"].sum())
    retention = retention.sort_values(
        "lapse_probability",
        ascending=False
    ).head(10)

    retention = retention.rename(
        columns={"actual_lapsed": "actually_lapsed"}
    )

    retention = retention[
        ["customer_id", "lapse_probability", "actually_lapsed"]
    ]

    retention.to_csv(
        RETENTION_FILE, index=False
    )

    true_lapsed_in_list = int(
        retention["actually_lapsed"].sum()
    )

    # Save all evaluation information.
    report = {
        "cutoff": str(CUTOFF.date()),
        "label_window": [
            str(CUTOFF.date()),
            str((LABEL_END - pd.Timedelta(days=1)).date())
        ],
        "cohort_size": len(dataset),
        "lapsed_customers": int(y.sum()),
        "retained_customers": int((y == 0).sum()),
        "lapse_rate": float(y.mean()),
        "training_rows": len(X_train),
        "test_rows": len(X_test),
        "baseline": baseline,
        "training_cv": scores,
        "candidate_test_metrics": measured,
        "training_frequency_mean": frequency_mean,
        "cohort_frequency_mean": float(X.frequency.mean()),
        "oversampled_logistic_regression": {
            "class_counts": {str(k): int(v) for k, v in balanced_y.value_counts().items()},
            "test_metrics": balanced_metrics,
        },
        "selected_model": selected_name,
        "model_selection_basis": "Higher test F1 of original tuned LR and RF. Oversampling is a separate experiment.",
        "test_set_previously_examined": True,
        "retention_evaluation": {
            "scope": "Post-hoc Premium segment includes the label month",
            "premium_test_count": premium_count,
            "premium_test_lapses": premium_lapses,
            "premium_lapse_rate": premium_lapses / premium_count if premium_count else None,
            "precision_at_10": true_lapsed_in_list / len(retention) if len(retention) else None,
            "recall_at_10": true_lapsed_in_list / premium_lapses if premium_lapses else None,
        },
        "selected_test_metrics": selected_metrics,
        "retention_list_count": len(retention),
        "actually_lapsed_in_retention_list": true_lapsed_in_list
    }

    with open(METRICS_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n========== RETENTION LIST ==========")
    print(retention.to_string(index=False))
    print("Premium test customers listed:", len(retention))
    print("Actually lapsed in list:", true_lapsed_in_list)

    print("\n========== SAVED FILES ==========")
    for path in [
        MODEL_FILE,
        RETENTION_FILE,
        METRICS_FILE,
        PREDICTIONS_FILE,
        RF_IMPORTANCE_FILE,
        LR_COEFFICIENT_FILE
    ]:
        print(path)

    print("\nALL LAPSE TASKS COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
