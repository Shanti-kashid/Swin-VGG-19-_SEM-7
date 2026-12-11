
import os
import numpy as np
import pandas as pd
import torch
import timm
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


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = r"D:\Project\SWIN"

TEST_CSV = os.path.join(BASE_DIR, "data", "test.csv")

MODEL_PATH = os.path.join(
    BASE_DIR,
    "outputs",
    "checkpoints",
    "best_swin_tiny.pth"
)

REPORT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "reports"
)

PLOT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "plots"
)

os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

BATCH_SIZE = 4
NUM_WORKERS = 0

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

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


# ==========================================
# 2. IMAGE TRANSFORM
# ==========================================

test_transform = transforms.Compose([

    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==========================================
# 3. TEST DATASET
# ==========================================

class SkinTestDataset(Dataset):

    def __init__(self, csv_file, transform=None):

        self.data = pd.read_csv(csv_file)

        self.transform = transform

        self.class_to_index = {
            name: index
            for index, name in enumerate(CLASS_NAMES)
        }

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        image = Image.open(
            row["image_path"]
        ).convert("RGB")

        if self.transform:
            image = self.transform(image)

        label = self.class_to_index[row["label"]]

        return image, label


# ==========================================
# 4. LOAD TEST DATA
# ==========================================

print("\n========== SWIN MODEL EVALUATION ==========")

print("Device:", DEVICE)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Best model not found. Complete training first."
    )

if not os.path.exists(TEST_CSV):
    raise FileNotFoundError(
        f"Test CSV not found: {TEST_CSV}"
    )

test_dataset = SkinTestDataset(
    TEST_CSV,
    transform=test_transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS
)

print("Test images:", len(test_dataset))


# ==========================================
# 5. LOAD TRAINED MODEL
# ==========================================

print("\nLoading trained Swin Transformer...")

# Trusted checkpoint created by our own training script.
# weights_only=False allows loading NumPy scalar metadata.

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

model = timm.create_model(
    checkpoint["model_name"],
    pretrained=False,
    num_classes=len(CLASS_NAMES)
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(DEVICE)
model.eval()

print("Model loaded successfully.")


# ==========================================
# 6. TEST PREDICTIONS
# ==========================================

all_predictions = []
all_labels = []

print("\nEvaluating test dataset...")

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)

        outputs = model(images)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.numpy()
        )


# ==========================================
# 7. PERFORMANCE METRICS
# ==========================================

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

precision = precision_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

recall = recall_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

print("\n========== FINAL TEST RESULTS ==========")

print(f"Accuracy:  {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"Macro F1:  {macro_f1 * 100:.2f}%")


# ==========================================
# 8. CLASSIFICATION REPORT
# ==========================================

report = classification_report(
    all_labels,
    all_predictions,
    labels=list(range(len(CLASS_NAMES))),
    target_names=CLASS_NAMES,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

report_path = os.path.join(
    REPORT_DIR,
    "classification_report.csv"
)

report_df.to_csv(report_path)

print("\n========== CLASS-WISE PERFORMANCE ==========")

print(
    classification_report(
        all_labels,
        all_predictions,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        zero_division=0
    )
)


# ==========================================
# 9. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(len(CLASS_NAMES)))
)

cm_df = pd.DataFrame(
    cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES
)

cm_csv_path = os.path.join(
    REPORT_DIR,
    "confusion_matrix.csv"
)

cm_df.to_csv(cm_csv_path)


# ==========================================
# 10. CONFUSION MATRIX PLOT
# ==========================================

plt.figure(figsize=(11, 9))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES
)

plt.title("Swin Transformer - Confusion Matrix")

plt.xlabel("Predicted Class")

plt.ylabel("Actual Class")

plt.xticks(rotation=45)

plt.yticks(rotation=0)

plt.tight_layout()

plot_path = os.path.join(
    PLOT_DIR,
    "swin_confusion_matrix.png"
)

plt.savefig(
    plot_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 11. SAVE SUMMARY
# ==========================================

summary = pd.DataFrame([{

    "model": "Swin Transformer Tiny",

    "test_images": len(test_dataset),

    "accuracy": accuracy,

    "macro_precision": precision,

    "macro_recall": recall,

    "macro_f1": macro_f1

}])

summary_path = os.path.join(
    REPORT_DIR,
    "final_test_metrics.csv"
)

summary.to_csv(
    summary_path,
    index=False
)


# ==========================================
# 12. COMPLETION
# ==========================================

print("\n========== EVALUATION COMPLETED ==========")

print("Classification Report:", report_path)

print("Confusion Matrix CSV:", cm_csv_path)

print("Confusion Matrix Plot:", plot_path)

print("Final Metrics:", summary_path)
