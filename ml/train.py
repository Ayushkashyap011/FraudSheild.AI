"""Train, benchmark, and export production fraud detection artifacts.

Uses the Kaggle Sparkov Credit Card Transactions Fraud Detection dataset
with strict chronological train/validation/test splits and strictly causal
behavioral + geospatial feature engineering.
"""

from __future__ import annotations

import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.download_data import ensure_dataset
from ml.features import (
    CATEGORICAL_FEATURES,
    FEATURE_DISPLAY_NAMES,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    compute_category_baselines,
    engineer_sparkov_features,
)

warnings.filterwarnings("ignore")

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
RANDOM_STATE = 42


def build_preprocessor() -> ColumnTransformer:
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


def build_candidates(scale_pos_weight: float) -> dict[str, Any]:
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            C=1.0,
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=160,
            max_depth=14,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=420,
            max_depth=6,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_weight=3,
            reg_lambda=1.5,
            scale_pos_weight=scale_pos_weight,
            eval_metric="aucpr",
            tree_method="hist",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }


def tune_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, list[dict[str, float]]]:
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    precision = precision[:-1]
    recall = recall[:-1]
    denom = precision + recall
    f1 = np.where(denom > 0, (2.0 * precision * recall) / denom, 0.0)
    best_idx = int(np.argmax(f1))
    best_threshold = float(thresholds[best_idx])

    # Build a clean 39-point sweep curve from 0.05 to 0.95 for UI interactive simulation
    sweep_points: list[dict[str, float]] = []
    for thr in np.linspace(0.05, 0.95, 37):
        preds = (y_prob >= thr).astype(int)
        p = float(precision_score(y_true, preds, zero_division=0))
        r = float(recall_score(y_true, preds, zero_division=0))
        f = float(f1_score(y_true, preds, zero_division=0))
        flagged_rate = float(preds.mean())
        sweep_points.append(
            {
                "threshold": round(float(thr), 3),
                "precision": round(p, 4),
                "recall": round(r, 4),
                "f1": round(f, 4),
                "flagged_rate": round(flagged_rate, 5),
            }
        )
    return best_threshold, sweep_points


def evaluate_model(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "false_positive_rate": round(fp / max(fp + tn, 1), 5),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def extract_global_importance(pipeline: Pipeline) -> list[dict[str, Any]]:
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    raw_names = list(preprocessor.get_feature_names_out())

    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        values = np.abs(np.asarray(model.coef_, dtype=float).ravel())
    else:
        values = np.zeros(len(raw_names), dtype=float)

    # Aggregate one-hot encoded categories back to base feature names for clean readability
    agg: dict[str, float] = {}
    for name, val in zip(raw_names, values):
        clean = name.split("__", 1)[-1]
        if clean.startswith("category_"):
            base = "category"
        elif clean.startswith("gender_"):
            base = "gender"
        else:
            base = clean
        agg[base] = agg.get(base, 0.0) + float(val)

    total = sum(agg.values()) or 1.0
    rows = [
        {
            "feature": feat,
            "label": FEATURE_DISPLAY_NAMES.get(feat, feat),
            "importance": round(score / total, 4),
        }
        for feat, score in agg.items()
    ]
    rows.sort(key=lambda r: r["importance"], reverse=True)
    return rows


def main() -> None:
    print("FraudShield AI v2.0 — Training Pipeline Started")
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    train_csv, test_csv = ensure_dataset()
    print(f"Loading raw datasets:\n  {train_csv}\n  {test_csv}")
    train_raw = pd.read_csv(train_csv)
    test_raw = pd.read_csv(test_csv)

    # Compute category amount baselines strictly on training rows
    category_baselines = compute_category_baselines(train_raw)

    # Tag split origin and engineer strictly causal features chronologically
    train_raw["_split"] = "train"
    test_raw["_split"] = "test"
    combined_raw = pd.concat([train_raw, test_raw], ignore_index=True)

    print("Engineering causal behavioral & geospatial features...")
    combined_feat, category_baselines = engineer_sparkov_features(
        combined_raw, category_baselines=category_baselines
    )

    train_full_df = combined_feat[combined_feat["_split"] == "train"].reset_index(drop=True)
    test_df = combined_feat[combined_feat["_split"] == "test"].reset_index(drop=True)

    # Chronological train/val split (80/20 inside train_full_df)
    train_full_df = train_full_df.sort_values("unix_time", kind="mergesort").reset_index(drop=True)
    val_cut = int(len(train_full_df) * 0.80)
    train_df = train_full_df.iloc[:val_cut].reset_index(drop=True)
    val_df = train_full_df.iloc[val_cut:].reset_index(drop=True)

    X_train, y_train = train_df[MODEL_FEATURES], train_df["is_fraud"].to_numpy(dtype=int)
    X_val, y_val = val_df[MODEL_FEATURES], val_df["is_fraud"].to_numpy(dtype=int)
    X_full, y_full = train_full_df[MODEL_FEATURES], train_full_df["is_fraud"].to_numpy(dtype=int)
    X_test, y_test = test_df[MODEL_FEATURES], test_df["is_fraud"].to_numpy(dtype=int)

    pos_count = max(int(y_train.sum()), 1)
    neg_count = max(int((y_train == 0).sum()), 1)
    scale_pos_weight = neg_count / pos_count

    print(
        f"Split summary:\n"
        f"  Train: {len(X_train):,} rows ({y_train.mean()*100:.3f}% fraud)\n"
        f"  Val  : {len(X_val):,} rows ({y_val.mean()*100:.3f}% fraud)\n"
        f"  Test : {len(X_test):,} rows ({y_test.mean()*100:.3f}% fraud)"
    )

    comparison_rows: list[dict[str, Any]] = []
    best_model_name = ""
    best_pr_auc = -1.0
    best_threshold = 0.50

    for name, estimator in build_candidates(scale_pos_weight).items():
        print(f"\nTraining candidate: {name} ...")
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", estimator),
            ]
        )
        pipe.fit(X_train, y_train)
        val_probs = pipe.predict_proba(X_val)[:, 1]
        tuned_thr, _ = tune_threshold(y_val, val_probs)
        val_metrics = evaluate_model(y_val, val_probs, tuned_thr)

        row = {
            "model": name,
            "roc_auc": val_metrics["roc_auc"],
            "pr_auc": val_metrics["pr_auc"],
            "precision": val_metrics["precision"],
            "recall": val_metrics["recall"],
            "f1": val_metrics["f1"],
            "tuned_threshold": round(tuned_thr, 4),
        }
        comparison_rows.append(row)
        print(
            f"  Val PR-AUC={row['pr_auc']:.4f} | ROC-AUC={row['roc_auc']:.4f} | "
            f"F1={row['f1']:.4f} (P={row['precision']:.4f}, R={row['recall']:.4f}) @ thr={tuned_thr:.3f}"
        )

        if val_metrics["pr_auc"] > best_pr_auc:
            best_pr_auc = val_metrics["pr_auc"]
            best_model_name = name
            best_threshold = tuned_thr

    comparison_rows.sort(key=lambda r: (r["pr_auc"], r["f1"]), reverse=True)
    print(f"\nWinning Model: {best_model_name} (Val PR-AUC={best_pr_auc:.4f})")

    # Retrain winning model on full chronological training window (train + val)
    full_scale_pos_weight = max(int((y_full == 0).sum()), 1) / max(int(y_full.sum()), 1)
    final_estimator = build_candidates(full_scale_pos_weight)[best_model_name]
    final_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", final_estimator),
        ]
    )
    print(f"Refitting {best_model_name} on full training split ({len(X_full):,} rows)...")
    final_pipeline.fit(X_full, y_full)

    test_probs = final_pipeline.predict_proba(X_test)[:, 1]
    test_metrics = evaluate_model(y_test, test_probs, best_threshold)
    _, threshold_curve = tune_threshold(y_test, test_probs)

    print("\nStrict Out-of-Time Hold-Out Test Metrics:")
    print(f"  ROC-AUC  : {test_metrics['roc_auc']:.4f}")
    print(f"  PR-AUC   : {test_metrics['pr_auc']:.4f}")
    print(f"  Precision: {test_metrics['precision']:.4f}")
    print(f"  Recall   : {test_metrics['recall']:.4f}")
    print(f"  F1       : {test_metrics['f1']:.4f}")
    print(f"  Confusion: {test_metrics['confusion_matrix']}")

    trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    background_sample = X_full.sample(n=min(250, len(X_full)), random_state=RANDOM_STATE).reset_index(drop=True)
    global_importance = extract_global_importance(final_pipeline)

    artifact_payload = {
        "pipeline": final_pipeline,
        "model_name": best_model_name,
        "trained_at": trained_at,
        "dataset_source": "Kaggle Sparkov Credit Card Transactions (kartik2112/fraud-detection)",
        "threshold": round(best_threshold, 4),
        "review_threshold": 0.30,
        "block_threshold": round(max(0.70, best_threshold), 4),
        "category_baselines": category_baselines,
        "feature_columns": MODEL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "background_data": background_sample,
        "global_feature_importance": global_importance,
    }
    model_file = ARTIFACTS_DIR / "fraud_model_latest.joblib"
    joblib.dump(artifact_payload, model_file, compress=3)
    print(f"Saved model artifact -> {model_file} ({model_file.stat().st_size / (1024*1024):.2f} MB)")

    metadata = {
        "model_name": best_model_name,
        "trained_at": trained_at,
        "dataset_source": artifact_payload["dataset_source"],
        "threshold": artifact_payload["threshold"],
        "review_threshold": artifact_payload["review_threshold"],
        "block_threshold": artifact_payload["block_threshold"],
        "dataset_stats": {
            "train_rows": int(len(train_full_df)),
            "test_rows": int(len(test_df)),
            "total_rows": int(len(combined_feat)),
            "train_fraud_rate_pct": round(float(y_full.mean() * 100), 3),
            "test_fraud_rate_pct": round(float(y_test.mean() * 100), 3),
            "categories": sorted(train_full_df["category"].dropna().unique().tolist()),
        },
        "test_metrics": test_metrics,
        "comparison_table": comparison_rows,
        "global_feature_importance": global_importance,
        "threshold_curve": threshold_curve,
    }
    metadata_file = ARTIFACTS_DIR / "model_metadata.json"
    metadata_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved metadata -> {metadata_file}")

    # Export 100-row sample CSV for Batch Scoring UX
    fraud_rows = test_df[test_df["is_fraud"] == 1].head(18)
    legit_rows = test_df[test_df["is_fraud"] == 0].sample(n=82, random_state=RANDOM_STATE)
    sample_batch = pd.concat([fraud_rows, legit_rows], ignore_index=True).sample(
        frac=1.0, random_state=RANDOM_STATE
    )
    batch_export_cols = [
        "trans_num",
        "merchant",
        "category",
        "amt",
        "trans_hour",
        "day_of_week",
        "geo_distance_km",
        "city_pop",
        "cardholder_age",
        "gender",
        "tx_count_1h",
        "tx_count_24h",
        "time_since_last_tx_min",
        "amt_to_card_avg_ratio",
        "city",
        "state",
    ]
    sample_batch[batch_export_cols].to_csv(
        ARTIFACTS_DIR / "sample_batch_transactions.csv", index=False
    )

    # Export 36 realistic holdout records for initial SQLite alert queue seeding
    seed_fraud = test_df[test_df["is_fraud"] == 1].head(12)
    seed_legit = test_df[test_df["is_fraud"] == 0].sample(n=24, random_state=RANDOM_STATE)
    seed_df = pd.concat([seed_fraud, seed_legit], ignore_index=True).sample(
        frac=1.0, random_state=RANDOM_STATE
    )
    seed_records = []
    for _, r in seed_df.iterrows():
        seed_records.append(
            {
                "transaction_id": str(r["trans_num"]),
                "merchant_name": str(r["merchant"]).replace("fraud_", ""),
                "category": str(r["category"]),
                "amt": round(float(r["amt"]), 2),
                "trans_hour": int(r["trans_hour"]),
                "day_of_week": int(r["day_of_week"]),
                "geo_distance_km": round(float(r["geo_distance_km"]), 2),
                "city_pop": int(r["city_pop"]),
                "cardholder_age": float(r["cardholder_age"]),
                "gender": str(r["gender"]),
                "tx_count_1h": int(r["tx_count_1h"]),
                "tx_count_24h": int(r["tx_count_24h"]),
                "time_since_last_tx_min": float(r["time_since_last_tx_min"]),
                "amt_to_card_avg_ratio": float(r["amt_to_card_avg_ratio"]),
                "city": str(r["city"]),
                "state": str(r["state"]),
                "actual_label": int(r["is_fraud"]),
            }
        )
    (ARTIFACTS_DIR / "seed_transactions.json").write_text(
        json.dumps(seed_records, indent=2), encoding="utf-8"
    )
    print("Exported sample batch CSV and realistic hold-out seed transactions.")


if __name__ == "__main__":
    main()
