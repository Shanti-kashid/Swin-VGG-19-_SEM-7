"""
Prediction Service
Handles image preprocessing, prediction, and result formatting.
"""

import os
import io
import base64
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from webapp.services.model_loader import (
    load_model, CLASS_NAMES, DISEASE_FULL_NAMES, IMAGE_SIZE, DEVICE
)

# Same preprocessing used during validation/test
_inference_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB


def validate_image_file(file_storage):
    """Validate an uploaded file is a valid image."""
    if file_storage is None or file_storage.filename == "":
        return False, "No file selected."

    ext = os.path.splitext(file_storage.filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        return False, f"Invalid file type '{ext}'. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"

    file_storage.seek(0, 2)
    size = file_storage.tell()
    file_storage.seek(0)

    if size > MAX_FILE_SIZE:
        return False, f"File too large ({size / 1024 / 1024:.1f} MB). Max: {MAX_FILE_SIZE / 1024 / 1024:.0f} MB."

    if size == 0:
        return False, "File is empty."

    return True, "OK"


def load_and_preprocess_image(image_source):
    """
    Load an image from a file path or file-like object.
    Returns (pil_image, tensor) or raises ValueError.
    """
    try:
        if isinstance(image_source, str):
            if not os.path.isfile(image_source):
                raise FileNotFoundError(f"Image not found: {image_source}")
            pil_image = Image.open(image_source).convert("RGB")
        else:
            image_source.seek(0)
            pil_image = Image.open(image_source).convert("RGB")
    except Exception as e:
        raise ValueError(f"Cannot open image: {e}")

    tensor = _inference_transform(pil_image).unsqueeze(0).to(DEVICE)
    return pil_image, tensor


def predict_single(image_source, checkpoint_path=None):
    """
    Run prediction on a single image.
    Returns a dict with prediction results.
    """
    model, meta = load_model(checkpoint_path)
    pil_image, tensor = load_and_preprocess_image(image_source)

    with torch.no_grad():
        outputs = model(tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]

    probs_np = probabilities.cpu().numpy()
    predicted_idx = int(np.argmax(probs_np))
    confidence = float(probs_np[predicted_idx]) * 100

    # All class probabilities
    all_probs = {
        CLASS_NAMES[i]: round(float(probs_np[i]) * 100, 2)
        for i in range(len(CLASS_NAMES))
    }

    # Top-3 predictions
    top3_indices = np.argsort(probs_np)[::-1][:3]
    top3 = [
        {
            "class": CLASS_NAMES[idx],
            "full_name": DISEASE_FULL_NAMES[CLASS_NAMES[idx]],
            "probability": round(float(probs_np[idx]) * 100, 2)
        }
        for idx in top3_indices
    ]

    # Generate base64 thumbnail for UI
    thumb = pil_image.copy()
    thumb.thumbnail((300, 300))
    buf = io.BytesIO()
    thumb.save(buf, format="JPEG", quality=85)
    thumb_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    return {
        "predicted_class": CLASS_NAMES[predicted_idx],
        "predicted_full_name": DISEASE_FULL_NAMES[CLASS_NAMES[predicted_idx]],
        "confidence": round(confidence, 2),
        "all_probabilities": all_probs,
        "top3": top3,
        "thumbnail_b64": thumb_b64,
        "model_checkpoint": meta.get("checkpoint_file", "Unknown"),
        "device": str(DEVICE)
    }


def predict_multiple(file_list, checkpoint_path=None):
    """
    Run predictions on multiple images.
    Returns a list of result dicts.
    """
    results = []
    for f in file_list:
        try:
            valid, msg = validate_image_file(f)
            if not valid:
                results.append({
                    "filename": f.filename,
                    "error": msg,
                    "success": False
                })
                continue

            result = predict_single(f, checkpoint_path)
            result["filename"] = f.filename
            result["success"] = True
            results.append(result)
        except Exception as e:
            results.append({
                "filename": getattr(f, "filename", "unknown"),
                "error": str(e),
                "success": False
            })
    return results

