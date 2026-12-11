
import os
import sys
import torch
import timm

from PIL import Image
from torchvision import transforms


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = r"D:\Project\SWIN"

MODEL_PATH = os.path.join(
    BASE_DIR,
    "outputs",
    "checkpoints",
    "best_swin_tiny.pth"
)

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
# 2. IMAGE PREPROCESSING
# ==========================================

transform = transforms.Compose([

    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

def load_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    print("\nLoading trained Swin Transformer...")

    # Use weights_only=False only for your own trusted checkpoint.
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

    print("Swin Transformer loaded successfully.")

    return model


# ==========================================
# 4. PREDICT SKIN DISEASE
# ==========================================

def predict_image(model, image_path):

    if not os.path.isfile(image_path):
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    image = Image.open(
        image_path
    ).convert("RGB")

    input_tensor = transform(image)

    input_tensor = input_tensor.unsqueeze(0)

    input_tensor = input_tensor.to(DEVICE)

    with torch.no_grad():

        outputs = model(input_tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        confidence, predicted_class = torch.max(
            probabilities,
            dim=1
        )

    predicted_label = CLASS_NAMES[
        predicted_class.item()
    ]

    confidence_value = confidence.item() * 100

    print("\n========== PREDICTION RESULT ==========")

    print("Image:", image_path)

    print("Predicted Class:", predicted_label)

    print(
        f"Model Confidence: {confidence_value:.2f}%"
    )

    print("\nAll Class Probabilities:")

    for index, class_name in enumerate(CLASS_NAMES):

        probability = (
            probabilities[0][index].item() * 100
        )

        print(
            f"{class_name:15s}: {probability:.2f}%"
        )

    print("\n=======================================")

    return predicted_label, confidence_value


# ==========================================
# 5. MAIN
# ==========================================

if __name__ == "__main__":

    if len(sys.argv) < 2:

        print("\nUsage:")

        print(
            'python .\\src\\predict.py "D:\\path\\to\\skin_image.jpg"'
        )

        sys.exit(1)

    image_path = sys.argv[1]

    try:

        print("Device:", DEVICE)

        model = load_model()

        predict_image(model, image_path)

    except Exception as error:

        print("\nPREDICTION FAILED")
        print("Error:", error)

        sys.exit(1)
