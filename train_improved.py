import os
import random
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

import timm
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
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
BATCH_SIZE = 16
EPOCHS = 3
LEARNING_RATE_BACKBONE = 1e-5
LEARNING_RATE_HEAD = 4e-5
WEIGHT_DECAY = 0.01
NUM_WORKERS = 0
PATIENCE = 2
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

# Starting checkpoint: load existing trained Swin-T
INITIAL_CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "best_swin_tiny.pth")

# Output checkpoint: completely separate file, preserving original
IMPROVED_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "best_swin_tiny_improved.pth")
IMPROVED_HISTORY_PATH = os.path.join(REPORT_DIR, "training_history_improved.csv")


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
# 3. DERMOSCOPY-SAFE DATA TRANSFORMS
# ==========================================

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(degrees=30),
    transforms.ColorJitter(
        brightness=0.08,
        contrast=0.08,
        saturation=0.08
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
# 4. DATASET DEFINITION
# ==========================================

class SkinDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        self.data = pd.read_csv(csv_file)
        self.transform = transform
        self.class_to_index = {
            name: index for index, name in enumerate(CLASS_NAMES)
        }

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]
        image = Image.open(row["image_path"]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        label_index = self.class_to_index[row["label"]]
        return image, label_index


# ==========================================
# 5. CLASS IMBALANCE: EFFECTIVE NUMBER WEIGHTS
# ==========================================

def compute_effective_num_weights(train_csv, beta=0.999):
    df = pd.read_csv(train_csv)
    counts = df["label"].value_counts().reindex(CLASS_NAMES).values
    effective_num = 1.0 - np.power(beta, counts)
    weights = (1.0 - beta) / np.array(effective_num)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


# ==========================================
# 6. BALANCED FOCAL LOSS
# ==========================================

class ClassBalancedFocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=1.5, reduction="mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        ce_loss = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_weight = (1.0 - pt) ** self.gamma

        if self.alpha is not None:
            alpha_t = self.alpha[targets].to(logits.device)
            loss = alpha_t * focal_weight * ce_loss
        else:
            loss = focal_weight * ce_loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


# ==========================================
# 7. MAIN FINE-TUNING PIPELINE
# ==========================================

def main():
    print("\n=======================================================")
    print("SWIN TRANSFORMER IMPROVEMENT: CLASS-BALANCED FINE-TUNING")
    print("=======================================================")
    print(f"Device: {DEVICE}")
    print(f"Base Checkpoint: {INITIAL_CHECKPOINT_PATH}")
    print(f"Target Output: {IMPROVED_MODEL_PATH}")

    # Load datasets
    train_dataset = SkinDataset(TRAIN_CSV, transform=train_transform)
    val_dataset = SkinDataset(VAL_CSV, transform=val_transform)

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples:   {len(val_dataset)}")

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

    # Class weights via Effective Number of Samples
    class_weights = compute_effective_num_weights(TRAIN_CSV, beta=0.999).to(DEVICE)
    print("\nComputed Effective-Number Class Weights (beta=0.999):")
    for name, w in zip(CLASS_NAMES, class_weights):
        print(f"  {name:12s}: {w.item():.4f}")

    # Initialize model from existing trained checkpoint
    print(f"\nLoading baseline checkpoint from: {INITIAL_CHECKPOINT_PATH}")
    checkpoint = torch.load(INITIAL_CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
    
    baseline_val_f1 = float(checkpoint.get("best_val_f1", 0.7312))
    print(f"Baseline Validation Macro F1: {baseline_val_f1:.4f}")

    model = timm.create_model(
        checkpoint.get("model_name", MODEL_NAME),
        pretrained=False,
        num_classes=NUM_CLASSES
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE)

    # Selective fine-tuning:
    # Freeze patch_embed, layer 0, and layer 1
    # Fine-tune layer 2, layer 3, norm, and head
    for p in model.patch_embed.parameters():
        p.requires_grad = False
    for p in model.layers[0].parameters():
        p.requires_grad = False
    for p in model.layers[1].parameters():
        p.requires_grad = False

    # Parameter groups with differential learning rates
    backbone_params = []
    head_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "head" in name:
            head_params.append(param)
        else:
            backbone_params.append(param)

    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_count = sum(p.numel() for p in model.parameters())
    print(f"Trainable Parameters: {trainable_count:,} / {total_count:,} ({trainable_count/total_count*100:.1f}%)")

    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": LEARNING_RATE_BACKBONE},
        {"params": head_params, "lr": LEARNING_RATE_HEAD}
    ], weight_decay=WEIGHT_DECAY)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=1
    )

    criterion = ClassBalancedFocalLoss(alpha=class_weights, gamma=1.5)

    best_val_macro_f1 = baseline_val_f1
    epochs_without_improvement = 0
    history = []

    for epoch in range(EPOCHS):
        print("\n" + "=" * 55)
        print(f"EPOCH {epoch + 1}/{EPOCHS}")
        print("=" * 55)

        # Train one epoch
        model.train()
        train_loss = 0.0
        train_preds, train_targets = [], []

        for images, labels in tqdm(train_loader, desc=f"Train Ep {epoch+1}"):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            train_preds.extend(preds.cpu().numpy())
            train_targets.extend(labels.cpu().numpy())

        epoch_train_loss = train_loss / len(train_loader)
        epoch_train_acc = accuracy_score(train_targets, train_preds)
        epoch_train_f1 = f1_score(train_targets, train_preds, average="macro", zero_division=0)

        # Validate one epoch
        model.eval()
        val_loss = 0.0
        val_preds, val_targets = [], []

        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc=f"Val Ep {epoch+1}"):
                images = images.to(DEVICE)
                labels = labels.to(DEVICE)
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                preds = torch.argmax(outputs, dim=1)
                val_preds.extend(preds.cpu().numpy())
                val_targets.extend(labels.cpu().numpy())

        epoch_val_loss = val_loss / len(val_loader)
        epoch_val_acc = accuracy_score(val_targets, val_preds)
        epoch_val_f1 = f1_score(val_targets, val_preds, average="macro", zero_division=0)
        epoch_val_prec = precision_score(val_targets, val_preds, average="macro", zero_division=0)
        epoch_val_rec = recall_score(val_targets, val_preds, average="macro", zero_division=0)

        scheduler.step(epoch_val_f1)
        current_lr = optimizer.param_groups[0]["lr"]

        print(f"\nTrain Loss:     {epoch_train_loss:.4f} | Acc: {epoch_train_acc*100:.2f}% | Macro F1: {epoch_train_f1:.4f}")
        print(f"Val Loss:       {epoch_val_loss:.4f} | Acc: {epoch_val_acc*100:.2f}% | Macro F1: {epoch_val_f1:.4f}")
        print(f"Val Precision:  {epoch_val_prec*100:.2f}% | Val Recall: {epoch_val_rec*100:.2f}%")

        history.append({
            "epoch": epoch + 1,
            "train_loss": epoch_train_loss,
            "train_accuracy": epoch_train_acc,
            "train_macro_f1": epoch_train_f1,
            "val_loss": epoch_val_loss,
            "val_accuracy": epoch_val_acc,
            "val_macro_f1": epoch_val_f1,
            "val_precision": epoch_val_prec,
            "val_recall": epoch_val_rec,
            "learning_rate": current_lr
        })
        pd.DataFrame(history).to_csv(IMPROVED_HISTORY_PATH, index=False)

        # Save improved checkpoint if validation macro F1 improves
        if epoch_val_f1 > best_val_macro_f1:
            best_val_macro_f1 = epoch_val_f1
            epochs_without_improvement = 0
            torch.save({
                "epoch": epoch + 1,
                "model_name": MODEL_NAME,
                "model_state_dict": model.state_dict(),
                "class_names": CLASS_NAMES,
                "image_size": IMAGE_SIZE,
                "best_val_f1": best_val_macro_f1,
                "val_accuracy": epoch_val_acc,
                "note": "Fine-tuned with ClassBalancedFocalLoss and Effective Number weights"
            }, IMPROVED_MODEL_PATH)
            print(f"--> Saved improved checkpoint to {IMPROVED_MODEL_PATH} (Val Macro F1: {best_val_macro_f1:.4f})")
        else:
            epochs_without_improvement += 1
            print(f"No improvement over baseline ({best_val_macro_f1:.4f}): {epochs_without_improvement}/{PATIENCE}")

        if epochs_without_improvement >= PATIENCE:
            print("\nEarly stopping triggered.")
            break

    print("\n=======================================================")
    print("FINE-TUNING COMPLETED")
    print(f"Best Validation Macro F1: {best_val_macro_f1:.4f}")
    print("=======================================================")

if __name__ == "__main__":
    main()

