"""
Model Loader Service
Handles loading, caching, and serving the Swin Transformer model.
Prevents re-loading on every prediction request.
"""

import os
import torch
import timm

BASE_DIR = r"D:\Project\SWIN"
CHECKPOINT_DIR = os.path.join(BASE_DIR, "outputs", "checkpoints")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = [
    "akiec", "bcc", "bkl", "df",
    "mel", "nv", "normal_skin", "vasc"
]

DISEASE_FULL_NAMES = {
    "akiec": "Actinic Keratoses / Intraepithelial Carcinoma",
    "bcc": "Basal Cell Carcinoma",
    "bkl": "Benign Keratosis-like Lesion",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic Nevus (Mole)",
    "normal_skin": "Normal Skin",
    "vasc": "Vascular Lesion"
}

NUM_CLASSES = len(CLASS_NAMES)
IMAGE_SIZE = 224

# Module-level model cache — loaded once, reused on every request
_cached_model = None
_cached_model_path = None
_cached_checkpoint_meta = None


def get_available_checkpoints():
    """List available model checkpoint files."""
    checkpoints = []
    for fname in os.listdir(CHECKPOINT_DIR):
        if fname.endswith(".pth"):
            full_path = os.path.join(CHECKPOINT_DIR, fname)
            checkpoints.append({
                "filename": fname,
                "path": full_path,
                "size_mb": round(os.path.getsize(full_path) / (1024 * 1024), 1)
            })
    return checkpoints


def load_model(checkpoint_path=None):
    """
    Load and cache the Swin Transformer model from a checkpoint.
    Returns (model, metadata_dict).
    Only reloads if the checkpoint path changes.
    """
    global _cached_model, _cached_model_path, _cached_checkpoint_meta

    if checkpoint_path is None:
        # Prefer improved model if it exists, otherwise use original
        improved_path = os.path.join(CHECKPOINT_DIR, "best_swin_tiny_improved.pth")
        original_path = os.path.join(CHECKPOINT_DIR, "best_swin_tiny.pth")
        if os.path.exists(improved_path):
            checkpoint_path = improved_path
        else:
            checkpoint_path = original_path

    # Return cached model if same checkpoint was already loaded
    if _cached_model is not None and _cached_model_path == checkpoint_path:
        return _cached_model, _cached_checkpoint_meta

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    # Trusted checkpoint from our own training pipeline
    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False
    )

    model_name = checkpoint.get("model_name", "swin_tiny_patch4_window7_224.ms_in22k_ft_in1k")

    model = timm.create_model(
        model_name,
        pretrained=False,
        num_classes=NUM_CLASSES
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE)
    model.eval()

    meta = {
        "model_name": model_name,
        "checkpoint_file": os.path.basename(checkpoint_path),
        "checkpoint_path": checkpoint_path,
        "epoch": checkpoint.get("epoch", "N/A"),
        "best_val_f1": float(checkpoint.get("best_val_f1", 0)),
        "val_accuracy": float(checkpoint.get("val_accuracy", 0)),
        "image_size": checkpoint.get("image_size", IMAGE_SIZE),
        "class_names": checkpoint.get("class_names", CLASS_NAMES),
        "note": checkpoint.get("note", "Original training"),
        "device": str(DEVICE)
    }

    _cached_model = model
    _cached_model_path = checkpoint_path
    _cached_checkpoint_meta = meta

    return model, meta


def get_model_status():
    """Return status information about the currently loaded model."""
    if _cached_model is not None:
        return {
            "loaded": True,
            "checkpoint": _cached_checkpoint_meta.get("checkpoint_file", "Unknown"),
            "device": str(DEVICE),
            "meta": _cached_checkpoint_meta
        }
    return {
        "loaded": False,
        "checkpoint": None,
        "device": str(DEVICE),
        "meta": None
    }

