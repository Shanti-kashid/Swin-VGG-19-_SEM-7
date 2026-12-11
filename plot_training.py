
import os
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = r"D:\Project\SWIN"

HISTORY_PATH = os.path.join(
    BASE_DIR,
    "outputs",
    "reports",
    "training_history.csv"
)

PLOT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "plots"
)

os.makedirs(PLOT_DIR, exist_ok=True)

# ==========================================
# 2. LOAD TRAINING HISTORY
# ==========================================

if not os.path.exists(HISTORY_PATH):
    raise FileNotFoundError(
        "Training history not found. Complete at least one training epoch first."
    )

df = pd.read_csv(HISTORY_PATH)

print("\n========== TRAINING HISTORY ==========")

print(df.to_string(index=False))

# ==========================================
# 3. ACCURACY GRAPH
# ==========================================

plt.figure(figsize=(9, 6))

plt.plot(
    df["epoch"],
    df["train_accuracy"] * 100,
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    df["epoch"],
    df["val_accuracy"] * 100,
    marker="o",
    label="Validation Accuracy"
)

plt.title("Swin Transformer - Accuracy")

plt.xlabel("Epoch")

plt.ylabel("Accuracy (%)")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(PLOT_DIR, "accuracy_curve.png"),
    dpi=300
)

plt.close()

# ==========================================
# 4. LOSS GRAPH
# ==========================================

plt.figure(figsize=(9, 6))

plt.plot(
    df["epoch"],
    df["train_loss"],
    marker="o",
    label="Training Loss"
)

plt.plot(
    df["epoch"],
    df["val_loss"],
    marker="o",
    label="Validation Loss"
)

plt.title("Swin Transformer - Loss")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(PLOT_DIR, "loss_curve.png"),
    dpi=300
)

plt.close()

# ==========================================
# 5. MACRO F1 GRAPH
# ==========================================

plt.figure(figsize=(9, 6))

plt.plot(
    df["epoch"],
    df["train_macro_f1"],
    marker="o",
    label="Training Macro F1"
)

plt.plot(
    df["epoch"],
    df["val_macro_f1"],
    marker="o",
    label="Validation Macro F1"
)

plt.title("Swin Transformer - Macro F1 Score")

plt.xlabel("Epoch")

plt.ylabel("Macro F1 Score")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(PLOT_DIR, "macro_f1_curve.png"),
    dpi=300
)

plt.close()

# ==========================================
# 6. COMPLETION
# ==========================================

print("\n========== GRAPHS GENERATED ==========")

print("Accuracy: accuracy_curve.png")

print("Loss: loss_curve.png")

print("Macro F1: macro_f1_curve.png")

print("\nOutput folder:", PLOT_DIR)