import os
import sys
import argparse
import numpy as np
import pandas as pd
import torch
import timm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

BASE_DIR = r"D:\Project\SWIN"
TEST_CSV = os.path.join(BASE_DIR, "data", "test.csv")
REPORT_DIR = os.path.join(BASE_DIR, "outputs", "reports")
PLOT_DIR = os.path.join(BASE_DIR, "outputs", "plots")

os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

CLASS_NAMES = [
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "normal_skin",
    "vasc"
]

IMAGE_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

class SkinTestDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        self.data = pd.read_csv(csv_file)
        self.transform = transform
        self.class_to_index = {name: idx for idx, name in enumerate(CLASS_NAMES)}

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        image = Image.open(row["image_path"]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        label = self.class_to_index[row["label"]]
        return image, label, row["image_id"], row["label"], row["image_path"]

def evaluate_model(model_path, model_label="baseline", batch_size=16):
    print(f"\n=======================================================")
    print(f"EVALUATING MODEL: {model_label}")
    print(f"Checkpoint: {model_path}")
    print(f"Device: {DEVICE}")
    print(f"=======================================================")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
    model = timm.create_model(
        checkpoint.get("model_name", "swin_tiny_patch4_window7_224.ms_in22k_ft_in1k"),
        pretrained=False,
        num_classes=len(CLASS_NAMES)
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE)
    model.eval()

    test_dataset = SkinTestDataset(TEST_CSV, transform=test_transform)
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    all_predictions = []
    all_probabilities = []
    all_labels = []
    all_image_ids = []
    all_image_paths = []

    with torch.no_grad():
        for batch_images, batch_labels, batch_ids, _, batch_paths in test_loader:
            batch_images = batch_images.to(DEVICE)
            outputs = model(batch_images)
            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(probs, dim=1)

            all_predictions.extend(preds.cpu().numpy())
            all_probabilities.extend(probs.cpu().numpy())
            all_labels.extend(batch_labels.numpy())
            all_image_ids.extend(batch_ids)
            all_image_paths.extend(batch_paths)

    all_predictions = np.array(all_predictions)
    all_probabilities = np.array(all_probabilities)
    all_labels = np.array(all_labels)

    # Core metrics
    acc = accuracy_score(all_labels, all_predictions)
    macro_prec = precision_score(all_labels, all_predictions, average="macro", zero_division=0)
    macro_rec = recall_score(all_labels, all_predictions, average="macro", zero_division=0)
    macro_f1 = f1_score(all_labels, all_predictions, average="macro", zero_division=0)
    weighted_f1 = f1_score(all_labels, all_predictions, average="weighted", zero_division=0)
    
    correct_count = int(np.sum(all_labels == all_predictions))
    incorrect_count = int(len(all_labels) - correct_count)

    print(f"\n--- Results Summary ({model_label}) ---")
    print(f"Total Test Images: {len(all_labels)}")
    print(f"Correct Predictions: {correct_count}")
    print(f"Incorrect Predictions: {incorrect_count}")
    print(f"Accuracy:        {acc * 100:.2f}%")
    print(f"Macro Precision: {macro_prec * 100:.2f}%")
    print(f"Macro Recall:    {macro_rec * 100:.2f}%")
    print(f"Macro F1:        {macro_f1 * 100:.2f}%")
    print(f"Weighted F1:     {weighted_f1 * 100:.2f}%")

    # Classification report
    cr_dict = classification_report(
        all_labels,
        all_predictions,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )
    cr_df = pd.DataFrame(cr_dict).transpose()
    cr_csv_path = os.path.join(REPORT_DIR, f"{model_label}_classification_report.csv")
    cr_df.to_csv(cr_csv_path)

    # Confusion matrix
    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(len(CLASS_NAMES)))
    )
    cm_df = pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES)
    cm_csv_path = os.path.join(REPORT_DIR, f"{model_label}_confusion_matrix.csv")
    cm_df.to_csv(cm_csv_path)

    # Save summary metrics
    metrics_data = {
        "model": model_label,
        "checkpoint": os.path.basename(model_path),
        "test_images": len(all_labels),
        "correct_predictions": correct_count,
        "incorrect_predictions": incorrect_count,
        "accuracy": acc,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1
    }
    for c in CLASS_NAMES:
        metrics_data[f"{c}_precision"] = cr_dict[c]["precision"]
        metrics_data[f"{c}_recall"] = cr_dict[c]["recall"]
        metrics_data[f"{c}_f1"] = cr_dict[c]["f1-score"]
        metrics_data[f"{c}_support"] = int(cr_dict[c]["support"])

    metrics_df = pd.DataFrame([metrics_data])
    metrics_csv_path = os.path.join(REPORT_DIR, f"{model_label}_metrics.csv")
    metrics_df.to_csv(metrics_csv_path, index=False)

    # Save detailed per-image predictions CSV
    preds_df = pd.DataFrame({
        "image_id": all_image_ids,
        "image_path": all_image_paths,
        "true_label": [CLASS_NAMES[l] for l in all_labels],
        "predicted_label": [CLASS_NAMES[p] for p in all_predictions],
        "confidence": [float(all_probabilities[i][all_predictions[i]]) for i in range(len(all_labels))],
        "is_correct": all_labels == all_predictions
    })
    preds_csv_path = os.path.join(REPORT_DIR, f"{model_label}_test_predictions.csv")
    preds_df.to_csv(preds_csv_path, index=False)

    # Plot Confusion Matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        cbar_kws={'label': 'Sample Count'}
    )
    plt.title(f"Confusion Matrix - {model_label.replace('_', ' ').title()}\n(Test Set: N={len(all_labels)}, Acc={acc*100:.2f}%, Macro F1={macro_f1*100:.2f}%)", fontsize=12, fontweight="bold", pad=12)
    plt.xlabel("Predicted Class", fontsize=11, fontweight="bold")
    plt.ylabel("Actual Ground Truth", fontsize=11, fontweight="bold")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    cm_plot_path = os.path.join(PLOT_DIR, f"{model_label}_confusion_matrix.png")
    plt.savefig(cm_plot_path, dpi=300, bbox_inches="tight")
    plt.close()

    # Plot Per-Class Metrics Bar Chart
    plt.figure(figsize=(12, 6))
    x = np.arange(len(CLASS_NAMES))
    width = 0.25
    recalls = [cr_dict[c]["recall"] * 100 for c in CLASS_NAMES]
    precisions = [cr_dict[c]["precision"] * 100 for c in CLASS_NAMES]
    f1s = [cr_dict[c]["f1-score"] * 100 for c in CLASS_NAMES]

    plt.bar(x - width, precisions, width, label='Precision', color='#3D5184', alpha=0.9)
    plt.bar(x, recalls, width, label='Recall', color='#0DD79A', alpha=0.9)
    plt.bar(x + width, f1s, width, label='F1-Score', color='#243B64', alpha=0.9)

    plt.xlabel("Disease Class", fontweight='bold', fontsize=11)
    plt.ylabel("Score (%)", fontweight='bold', fontsize=11)
    plt.title(f"Per-Class Performance Metrics - {model_label.replace('_', ' ').title()}", fontweight='bold', fontsize=13, pad=12)
    plt.xticks(x, CLASS_NAMES, rotation=30, ha='right', fontsize=10)
    plt.ylim(0, 105)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.legend(frameon=True, facecolor='white', loc='upper right')
    plt.tight_layout()
    bars_plot_path = os.path.join(PLOT_DIR, f"{model_label}_per_class_metrics.png")
    plt.savefig(bars_plot_path, dpi=300, bbox_inches="tight")
    plt.close()

    return metrics_data, cr_df, cm_df

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=os.path.join(BASE_DIR, "outputs", "checkpoints", "best_swin_tiny.pth"))
    parser.add_argument("--label", type=str, default="baseline_model")
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    evaluate_model(args.checkpoint, args.label, args.batch_size)

