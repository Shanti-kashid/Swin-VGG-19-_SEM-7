"""
Grad-CAM Service
Generates visual explanations for Swin Transformer predictions.
"""

import io
import base64
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms

from webapp.services.model_loader import (
    load_model, CLASS_NAMES, DISEASE_FULL_NAMES, IMAGE_SIZE, DEVICE
)


_inference_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def generate_gradcam(image_source, checkpoint_path=None):
    """
    Generate Grad-CAM heatmap for an image.
    Returns dict with base64-encoded images and prediction info.
    """
    model, meta = load_model(checkpoint_path)

    # Load image
    if isinstance(image_source, str):
        original_image = Image.open(image_source).convert("RGB")
    else:
        image_source.seek(0)
        original_image = Image.open(image_source).convert("RGB")

    input_tensor = _inference_transform(original_image).unsqueeze(0).to(DEVICE)

    # Target: last Swin Transformer block
    target_layer = model.layers[-1].blocks[-1]

    activations = []
    gradients = []

    def forward_hook(module, inputs, output):
        if not isinstance(output, torch.Tensor):
            raise TypeError("Unexpected target layer output type.")
        activations.append(output)
        output.register_hook(lambda grad: gradients.append(grad))

    hook = target_layer.register_forward_hook(forward_hook)

    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            outputs = model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            predicted_idx = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0, predicted_idx].item() * 100
            score = outputs[0, predicted_idx]
            score.backward()
    finally:
        hook.remove()

    if not activations or not gradients:
        raise RuntimeError("Failed to capture activations/gradients from Swin.")

    activation = activations[0].detach()
    gradient = gradients[0].detach()

    if activation.ndim != 4:
        raise ValueError(f"Unexpected activation shape: {activation.shape}")

    # Swin output is NHWC — convert to NCHW
    if activation.shape[-1] > activation.shape[1]:
        activation = activation.permute(0, 3, 1, 2)
        gradient = gradient.permute(0, 3, 1, 2)

    # Grad-CAM computation
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    cam = torch.sum(weights * activation, dim=1)
    cam = torch.relu(cam)
    cam = cam.squeeze().cpu().numpy()

    # Normalize
    cam = cam - cam.min()
    if cam.max() > 0:
        cam = cam / cam.max()

    # Resize heatmap to original image size
    cam_pil = Image.fromarray(np.uint8(cam * 255))
    cam_pil = cam_pil.resize(original_image.size, Image.Resampling.BILINEAR)
    heatmap = np.array(cam_pil) / 255.0

    # Create colored heatmap overlay
    colored_heatmap = plt.get_cmap("jet")(heatmap)[:, :, :3]
    original_array = np.asarray(original_image).astype(np.float32) / 255.0
    overlay = np.clip(0.55 * original_array + 0.45 * colored_heatmap, 0, 1)

    # Generate base64 images
    def array_to_b64(arr, size=(400, 400)):
        img = Image.fromarray(np.uint8(arr * 255))
        img = img.resize(size, Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    original_b64 = array_to_b64(original_array)
    heatmap_colored_b64 = array_to_b64(colored_heatmap)
    overlay_b64 = array_to_b64(overlay)

    return {
        "predicted_class": CLASS_NAMES[predicted_idx],
        "predicted_full_name": DISEASE_FULL_NAMES[CLASS_NAMES[predicted_idx]],
        "confidence": round(confidence, 2),
        "original_b64": original_b64,
        "heatmap_b64": heatmap_colored_b64,
        "overlay_b64": overlay_b64,
        "note": "Grad-CAM highlights regions the model considers relevant. This is NOT a verified medical lesion segmentation."
    }

