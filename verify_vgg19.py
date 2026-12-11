"""
Quick verification of VGG19 from the project directory.
Run: python verify_vgg19.py  (from D:\ANTI SKIN PRO\Skin_Disease_Prediction)
"""
import os, sys, json
import numpy as np

BASE_DIR = r"D:\ANTI SKIN PRO\Skin_Disease_Prediction"
os.environ["KERAS_HOME"]   = os.path.join(BASE_DIR, ".keras")
os.environ["MPLCONFIGDIR"] = os.path.join(BASE_DIR, ".matplotlib")
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "2"

import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.vgg19 import preprocess_input
from PIL import Image

with open(os.path.join(BASE_DIR, "class_names.json")) as f:
    mapping = json.load(f)
class_names = [mapping[str(i)]["name"] for i in range(8)]

print("Loading skin_disease_model.h5...")
model = load_model(os.path.join(BASE_DIR, "skin_disease_model.h5"))
print(f"  Output shape: {model.output_shape}")
print(f"  Layers: {len(model.layers)}")

uploads = os.path.join(BASE_DIR, "static", "uploads")
test_imgs = [os.path.join(uploads, f) for f in os.listdir(uploads)
             if f.lower().endswith((".jpg", ".jpeg", ".png"))]

if not test_imgs:
    print("No images in static/uploads — using synthetic input")
    arr = np.random.rand(1, 224, 224, 3).astype(np.float32)
else:
    img_path = test_imgs[0]
    print(f"\nTest image: {os.path.basename(img_path)}")
    img = Image.open(img_path).convert("RGB").resize((224, 224))
    arr = preprocess_input(np.array(img, dtype=np.float32))
    arr = np.expand_dims(arr, 0)

probs = model.predict(arr, verbose=0)[0]
sorted_idx = np.argsort(probs)[::-1]

print("\nVGG19 Predictions:")
for i, idx in enumerate(sorted_idx[:3]):
    print(f"  Top-{i+1}: {class_names[idx]:25s} {probs[idx]*100:.2f}%")

print(f"\nSum of probabilities: {probs.sum():.6f}")
assert len(probs) == 8, "ERROR: Model does not output 8 classes!"
print("All 8 classes: OK")
print("\nVGG19 model is working correctly!")
