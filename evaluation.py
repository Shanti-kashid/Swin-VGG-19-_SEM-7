"""
Evaluation Service
Loads stored evaluation reports and metrics for the dashboard/performance pages.
"""

import os
import json
import pandas as pd

BASE_DIR = r"D:\Project\SWIN"
REPORT_DIR = os.path.join(BASE_DIR, "outputs", "reports")
PLOT_DIR = os.path.join(BASE_DIR, "outputs", "plots")
DATA_DIR = os.path.join(BASE_DIR, "data")

CLASS_NAMES = [
    "akiec", "bcc", "bkl", "df",
    "mel", "nv", "normal_skin", "vasc"
]


def get_dataset_stats():
    """Return statistics about the train/val/test dataset splits."""
    stats = {}
    total = 0
    for split in ["train", "val", "test"]:
        csv_path = os.path.join(DATA_DIR, f"{split}.csv")
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            counts = df["label"].value_counts().reindex(CLASS_NAMES, fill_value=0).to_dict()
            stats[split] = {
                "total": len(df),
                "class_distribution": counts
            }
            total += len(df)
    stats["total_images"] = total
    stats["num_classes"] = len(CLASS_NAMES)
    return stats


def get_training_history(label="original"):
    """Load training history CSV."""
    if label == "improved":
        path = os.path.join(REPORT_DIR, "training_history_improved.csv")
    else:
        path = os.path.join(REPORT_DIR, "training_history.csv")

    if not os.path.exists(path):
        return None

    df = pd.read_csv(path)
    return df.to_dict(orient="records")


def get_evaluation_metrics(model_label="baseline_swin_tiny"):
    """Load evaluation metrics for a specific model."""
    metrics_path = os.path.join(REPORT_DIR, f"{model_label}_metrics.csv")
    if os.path.exists(metrics_path):
        df = pd.read_csv(metrics_path)
        return df.iloc[0].to_dict() if len(df) > 0 else None

    # Fallback to original reports
    metrics_path = os.path.join(REPORT_DIR, "final_test_metrics.csv")
    if os.path.exists(metrics_path):
        df = pd.read_csv(metrics_path)
        row = df.iloc[0].to_dict() if len(df) > 0 else None
        return row
    return None


def get_classification_report(model_label="baseline_swin_tiny"):
    """Load per-class classification report."""
    report_path = os.path.join(REPORT_DIR, f"{model_label}_classification_report.csv")
    if not os.path.exists(report_path):
        report_path = os.path.join(REPORT_DIR, "classification_report.csv")

    if os.path.exists(report_path):
        df = pd.read_csv(report_path, index_col=0)
        return df.to_dict(orient="index")
    return None


def get_confusion_matrix(model_label="baseline_swin_tiny"):
    """Load confusion matrix as dict of lists."""
    cm_path = os.path.join(REPORT_DIR, f"{model_label}_confusion_matrix.csv")
    if not os.path.exists(cm_path):
        cm_path = os.path.join(REPORT_DIR, "confusion_matrix.csv")

    if os.path.exists(cm_path):
        df = pd.read_csv(cm_path, index_col=0)
        return {
            "labels": list(df.columns),
            "matrix": df.values.tolist()
        }
    return None


def get_comparison_data():
    """
    Get side-by-side comparison of baseline vs improved model.
    Returns dict with both models' metrics, or None if not available.
    """
    baseline = get_evaluation_metrics("baseline_swin_tiny")
    improved = get_evaluation_metrics("improved_swin_tiny")

    if baseline is None and improved is None:
        # Try fallback
        baseline = get_evaluation_metrics("baseline")

    result = {"baseline": baseline, "improved": improved}
    return result


def get_available_plots():
    """List available plot images."""
    plots = {}
    if os.path.exists(PLOT_DIR):
        for fname in os.listdir(PLOT_DIR):
            if fname.endswith(".png"):
                plots[fname] = os.path.join(PLOT_DIR, fname)
    return plots


def get_plot_base64(plot_name):
    """Return a plot as base64 string."""
    import base64
    plot_path = os.path.join(PLOT_DIR, plot_name)
    if not os.path.exists(plot_path):
        return None
    with open(plot_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

