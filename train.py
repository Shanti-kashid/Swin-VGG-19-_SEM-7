
import os
import random
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

import timm
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = r"D:\Project\SWIN"
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
REPORT_DIR = os.path.join(OUTPUT_DIR, "reports")

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

TRAIN_CSV = os.path.join(DATA_DIR, "train.csv")
VAL_CSV = os.path.join(DATA_DIR, "val.csv")

MODEL_NAME = "swin_tiny_patch4_window7_224.ms_in22k_ft_in1k"

IMAGE_SIZE = 224
BATCH_SIZE = 4
EPOCHS = 10
LEARNING_RATE = 0.0001
NUM_WORKERS = 0
PATIENCE = 3

SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

NUM_CLASSES = len(CLASS_NAMES)

BEST_MODEL_PATH = os.path.join(
    CHECKPOINT_DIR,
    "best_swin_tiny.pth"
)

HISTORY_PATH = os.path.join(
    REPORT_DIR,
    "training_history.csv"
)


# ==========================================
# 2. REPRODUCIBILITY
# ==========================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)


# ==========================================
# 3. DATA TRANSFORMS
# ==========================================

train_transform = transforms.Compose([

    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.RandomHorizontalFlip(),

    transforms.RandomVerticalFlip(),

    transforms.RandomRotation(15),

    transforms.ColorJitter(
        brightness=0.1,
        contrast=0.1,
        saturation=0.1
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


val_transform = transforms.Compose([

    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==========================================
# 4. CUSTOM DATASET
# ==========================================

class SkinDataset(Dataset):

    def __init__(self, csv_file, transform=None):

        self.data = pd.read_csv(csv_file)

        self.transform = transform

        self.class_to_index = {
            name: index
            for index, name in enumerate(CLASS_NAMES)
        }

        unknown_labels = set(self.data["label"]) - set(CLASS_NAMES)

        if unknown_labels:
            raise ValueError(
                f"Unknown labels found: {unknown_labels}"
            )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        image_path = row["image_path"]
        label = row["label"]

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        label_index = self.class_to_index[label]

        return image, label_index


# ==========================================
# 5. LOAD DATASETS
# ==========================================

print("\n========== SWIN TRANSFORMER TRAINING ==========")

print("Device:", DEVICE)
print("Model:", MODEL_NAME)

train_dataset = SkinDataset(
    TRAIN_CSV,
    transform=train_transform
)

val_dataset = SkinDataset(
    VAL_CSV,
    transform=val_transform
)

print("\nTraining images:", len(train_dataset))
print("Validation images:", len(val_dataset))

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=False
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=False
)


# ==========================================
# 6. CLASS IMBALANCE WEIGHTS
# ==========================================

class_counts = (
    train_dataset.data["label"]
    .value_counts()
    .reindex(CLASS_NAMES)
)

if class_counts.isna().any() or (class_counts == 0).any():
    raise ValueError("One or more classes have no training images.")

weights = np.sqrt(
    class_counts.sum() / class_counts.values
)

weights = weights / weights.mean()

class_weights = torch.tensor(
    weights,
    dtype=torch.float32
).to(DEVICE)

print("\nClass weights:")

for name, weight in zip(CLASS_NAMES, weights):
    print(f"{name:15s}: {weight:.4f}")


# ==========================================
# 7. LOAD PRETRAINED SWIN TRANSFORMER
# ==========================================

print("\nLoading pretrained Swin Transformer...")

model = timm.create_model(
    MODEL_NAME,
    pretrained=True,
    num_classes=NUM_CLASSES
)

model = model.to(DEVICE)

print("Swin Transformer loaded successfully.")


# ==========================================
# 8. LOSS AND OPTIMIZER
# ==========================================

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.05
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=1
)


# ==========================================
# 9. TRAINING FUNCTION
# ==========================================

def train_one_epoch(model, loader):

    model.train()

    running_loss = 0.0
    all_predictions = []
    all_labels = []

    progress = tqdm(
        loader,
        desc="Training",
        leave=False
    )

    for images, labels in progress:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        predictions = torch.argmax(outputs, dim=1)

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.cpu().numpy()
        )

        progress.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    epoch_loss = running_loss / len(loader)

    epoch_accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    epoch_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return epoch_loss, epoch_accuracy, epoch_f1


# ==========================================
# 10. VALIDATION FUNCTION
# ==========================================

def validate_one_epoch(model, loader):

    model.eval()

    running_loss = 0.0
    all_predictions = []
    all_labels = []

    with torch.no_grad():

        progress = tqdm(
            loader,
            desc="Validation",
            leave=False
        )

        for images, labels in progress:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item()

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

    val_loss = running_loss / len(loader)

    val_accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    val_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return val_loss, val_accuracy, val_f1


# ==========================================
# 11. MAIN TRAINING LOOP
# ==========================================

best_val_f1 = -1.0
epochs_without_improvement = 0

history = []

for epoch in range(EPOCHS):

    print("\n" + "=" * 55)
    print(f"EPOCH {epoch + 1}/{EPOCHS}")
    print("=" * 55)

    train_loss, train_acc, train_f1 = train_one_epoch(
        model,
        train_loader
    )

    val_loss, val_acc, val_f1 = validate_one_epoch(
        model,
        val_loader
    )

    scheduler.step(val_f1)

    current_lr = optimizer.param_groups[0]["lr"]

    print(f"\nTrain Loss:     {train_loss:.4f}")
    print(f"Train Accuracy: {train_acc * 100:.2f}%")
    print(f"Train Macro F1: {train_f1:.4f}")

    print(f"\nVal Loss:       {val_loss:.4f}")
    print(f"Val Accuracy:  {val_acc * 100:.2f}%")
    print(f"Val Macro F1:  {val_f1:.4f}")

    print(f"Learning Rate:  {current_lr:.7f}")

    history.append({

        "epoch": epoch + 1,

        "train_loss": train_loss,
        "train_accuracy": train_acc,
        "train_macro_f1": train_f1,

        "val_loss": val_loss,
        "val_accuracy": val_acc,
        "val_macro_f1": val_f1,

        "learning_rate": current_lr
    })

    pd.DataFrame(history).to_csv(
        HISTORY_PATH,
        index=False
    )

    # Save best model based on validation macro F1

    if val_f1 > best_val_f1:

        best_val_f1 = val_f1

        epochs_without_improvement = 0

        torch.save({

            "epoch": epoch + 1,

            "model_name": MODEL_NAME,

            "model_state_dict": model.state_dict(),

            "class_names": CLASS_NAMES,

            "image_size": IMAGE_SIZE,

            "best_val_f1": best_val_f1,

            "val_accuracy": val_acc

        }, BEST_MODEL_PATH)

        print("\nBest model checkpoint saved.")

    else:

        epochs_without_improvement += 1

        print(
            f"\nNo improvement: {epochs_without_improvement}/{PATIENCE}"
        )

    # Early stopping

    if epochs_without_improvement >= PATIENCE:

        print("\nEarly stopping triggered.")

        break


# ==========================================
# 12. TRAINING COMPLETED
# ==========================================

print("\n" + "=" * 55)

print("SWIN TRANSFORMER TRAINING COMPLETED")

print("=" * 55)

print(f"Best Validation Macro F1: {best_val_f1:.4f}")

print("\nSaved model:")
print(BEST_MODEL_PATH)

print("\nTraining history:")
print(HISTORY_PATH)

print("\nTest dataset was NOT used during training.")
