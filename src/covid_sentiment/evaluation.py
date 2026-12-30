"""Scores of a good / bad model, and the metrics file every model notebook writes.

Every notebook saves one csv in results/metrics with one row per (features, model, split):
notebook, features, model, split, the scores below, and best (True for the notebook's best model).
07_results_comparison reads them all.
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, log_loss, precision_score, 
                             recall_score, roc_auc_score, mean_squared_error, mean_absolute_error)

from . import config

BAD = config.LABEL2ID["bad"]
GOOD = config.LABEL2ID["good"]


def good_scores(model, X):
    """Score of the good class for ROC AUC: the probability of good, or the decision value for a
    model without probabilities (Linear SVM, Ridge Classifier). ROC AUC only needs the order of the scores."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def scores(y_true, y_pred, y_prob):
    """Scores of one model on one split. y_prob is the probability (or any score) of good.

    log_loss is the loss of the model on the probabilities. It is NaN for a model without them:
    decision values (Linear SVM) go outside 0 to 1. mse and mae are taken on the 0 / 1 predictions,
    so both equal 1 - accuracy.
    """
    is_prob = np.min(y_prob) >= 0 and np.max(y_prob) <= 1
    cm = confusion_matrix(y_true, y_pred, labels=[BAD, GOOD])
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_bad": f1_score(y_true, y_pred, pos_label=BAD, zero_division=0),
        "f1_good": f1_score(y_true, y_pred, pos_label=GOOD, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "log_loss": log_loss(y_true, y_prob, labels=[BAD, GOOD]) if is_prob else np.nan,
        "mse": mean_squared_error(y_true, y_pred),
        "mae": mean_absolute_error(y_true, y_pred),
        "bad_as_bad": cm[0, 0],
        "bad_as_good": cm[0, 1],
        "good_as_bad": cm[1, 0],
        "good_as_good": cm[1, 1],
    }


def save_metrics(results, notebook):
    """Write the metrics table of one notebook to results/metrics/<notebook>.csv and return the path."""
    os.makedirs(config.METRICS_DIR, exist_ok=True)
    path = os.path.join(config.METRICS_DIR, f"{notebook}.csv")
    results.to_csv(path, index=False)
    return path


def load_metrics():
    """Metrics tables of all the notebooks in one table, in the order of the notebooks."""
    files = sorted(name for name in os.listdir(config.METRICS_DIR) if name.endswith(".csv"))
    return pd.concat([pd.read_csv(os.path.join(config.METRICS_DIR, name)) for name in files], ignore_index=True)
