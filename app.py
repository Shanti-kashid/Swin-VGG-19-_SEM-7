"""
Flask Web Application
Swin Transformer Skin Disease Classification
"""

import os
import sys
import json
import base64
import traceback

from flask import (
    Flask, render_template, request, jsonify,
    send_from_directory, redirect, url_for
)
from flask_cors import CORS

# Ensure the project root is on sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from webapp.services.model_loader import (
    load_model, get_model_status, get_available_checkpoints,
    CLASS_NAMES, DISEASE_FULL_NAMES, IMAGE_SIZE, CHECKPOINT_DIR
)
from webapp.services.prediction import (
    predict_single, predict_multiple, validate_image_file
)
from webapp.services.gradcam_service import generate_gradcam
from webapp.services.evaluation import (
    get_dataset_stats, get_training_history, get_evaluation_metrics,
    get_classification_report, get_confusion_matrix, get_comparison_data,
    get_plot_base64
)

# ==========================================
# APP INIT
# ==========================================

app = Flask(
    __name__,
    template_folder=os.path.join(os.path.dirname(__file__), "templates"),
    static_folder=os.path.join(os.path.dirname(__file__), "static")
)

CORS(app)

UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB

PLOTS_DIR = os.path.join(PROJECT_ROOT, "outputs", "plots")


# ==========================================
# DISEASE INFORMATION DATABASE
# ==========================================

DISEASE_INFO = {
    "akiec": {
        "name": "Actinic Keratoses / Intraepithelial Carcinoma (AKIEC)",
        "short_name": "AKIEC",
        "description": "Actinic keratoses are rough, scaly patches on the skin caused by years of sun exposure. They are considered precancerous as they can potentially develop into squamous cell carcinoma if left untreated.",
        "characteristics": [
            "Rough, dry, or scaly patch of skin, usually less than 2.5 cm in diameter",
            "Flat to slightly raised patch or bump on the top layer of skin",
            "Color varies: pink, red, or brown",
            "Often found on sun-exposed areas: face, lips, ears, scalp, forearms",
            "May itch, burn, or feel tender"
        ],
        "awareness": "Actinic keratoses are very common, especially in fair-skinned people over 40. They are the most common precancerous skin condition. Early detection and treatment by a qualified dermatologist can prevent progression to invasive carcinoma.",
        "risk_level": "Precancerous"
    },
    "bcc": {
        "name": "Basal Cell Carcinoma (BCC)",
        "short_name": "BCC",
        "description": "Basal cell carcinoma is the most common type of skin cancer. It begins in the basal cells, which are found at the bottom of the epidermis. BCCs rarely spread to other parts of the body but can cause significant local damage if untreated.",
        "characteristics": [
            "Pearly or waxy bump, often with visible blood vessels",
            "Flat, flesh-colored or brown scar-like lesion",
            "Bleeding or scabbing sore that heals and returns",
            "Translucent, shiny bump with rolled edges",
            "Commonly found on face, ears, and neck"
        ],
        "awareness": "BCC is the most frequently occurring form of all skin cancers. It grows slowly and is highly treatable when caught early. Sun protection and regular dermatological check-ups are important preventive measures.",
        "risk_level": "Cancerous (Low Metastasis Risk)"
    },
    "bkl": {
        "name": "Benign Keratosis-like Lesion (BKL)",
        "short_name": "BKL",
        "description": "Benign keratosis-like lesions include seborrheic keratoses, solar lentigines, and lichen planus-like keratoses. These are common, non-cancerous growths that appear as waxy, stuck-on patches.",
        "characteristics": [
            "Waxy, stuck-on appearance, as if pasted onto the skin",
            "Range from light tan to dark brown or black",
            "Round or oval-shaped with a flat or slightly elevated surface",
            "Rough, scaly, or waxy texture",
            "Vary from very small to over 2.5 cm in diameter"
        ],
        "awareness": "Benign keratoses are extremely common, especially in older adults. While they are harmless, they can sometimes be confused with melanoma or other skin cancers, so professional dermatological evaluation is recommended for any new or changing skin lesion.",
        "risk_level": "Benign"
    },
    "df": {
        "name": "Dermatofibroma (DF)",
        "short_name": "DF",
        "description": "Dermatofibroma is a common benign skin growth that usually appears on the lower legs. It often develops in response to a minor skin injury such as a bug bite or ingrown hair.",
        "characteristics": [
            "Small, firm, raised bump typically 0.5–1 cm in diameter",
            "Color ranges from pink to light brown, red, or dark brown",
            "Feels like a hard lump under the skin",
            "Dimples inward when pinched from the sides",
            "Usually painless, though may be tender or itchy"
        ],
        "awareness": "Dermatofibromas are benign and usually do not require treatment unless they cause discomfort or cosmetic concern. They are most common in adults, particularly women. If a growth changes rapidly or becomes painful, consult a dermatologist.",
        "risk_level": "Benign"
    },
    "mel": {
        "name": "Melanoma (MEL)",
        "short_name": "MEL",
        "description": "Melanoma is the most serious type of skin cancer. It develops from melanocytes, the cells that produce melanin (skin pigment). Melanoma can spread to other organs if not detected and treated early.",
        "characteristics": [
            "Asymmetry: one half of the mole does not match the other",
            "Border irregularity: ragged, notched, or blurred edges",
            "Color variation: shades of tan, brown, black, sometimes white, red, or blue",
            "Diameter: often larger than 6 mm (pencil eraser size)",
            "Evolving: changes in size, shape, color, or new symptoms"
        ],
        "awareness": "Melanoma is less common than other skin cancers but far more dangerous. The ABCDE rule (Asymmetry, Border, Color, Diameter, Evolution) is a useful guide for early detection. Regular skin self-examinations and annual professional check-ups are strongly recommended, especially for individuals with many moles, fair skin, or a history of sunburn.",
        "risk_level": "Cancerous (High Risk)"
    },
    "nv": {
        "name": "Melanocytic Nevus — Mole (NV)",
        "short_name": "NV (Mole)",
        "description": "A melanocytic nevus is a common benign skin growth, commonly known as a mole. Moles occur when melanocytes grow in clusters rather than spreading throughout the skin.",
        "characteristics": [
            "Round or oval shape with smooth, well-defined borders",
            "Even color: usually one shade of brown, tan, or flesh-colored",
            "Typically smaller than 6 mm in diameter",
            "May be flat or raised, smooth or rough",
            "Usually present from childhood or adolescence"
        ],
        "awareness": "Most moles are harmless and do not require treatment. However, any mole that changes in size, shape, color, or begins to bleed or itch should be evaluated by a dermatologist. People with many moles (more than 50) have a higher risk for melanoma.",
        "risk_level": "Benign"
    },
    "normal_skin": {
        "name": "Normal Skin",
        "short_name": "Normal Skin",
        "description": "Normal, healthy skin without any visible lesions, growths, or abnormalities. The skin serves as the body's primary protective barrier against environmental factors.",
        "characteristics": [
            "Even skin tone consistent with the individual's complexion",
            "Smooth texture without raised bumps or rough patches",
            "No visible lesions, discoloration, or irregular growths",
            "Normal pore size and distribution",
            "Healthy moisture level without excessive dryness or oiliness"
        ],
        "awareness": "Maintaining healthy skin involves regular sun protection (SPF 30+), staying hydrated, eating a balanced diet, and performing monthly self-examinations to detect any new or changing skin features early.",
        "risk_level": "Healthy"
    },
    "vasc": {
        "name": "Vascular Lesion (VASC)",
        "short_name": "VASC",
        "description": "Vascular lesions are abnormalities of blood vessels in the skin. They include angiomas, angiokeratomas, pyogenic granulomas, and hemorrhages. Most are benign but some may require medical evaluation.",
        "characteristics": [
            "Red, purple, or blue coloration due to blood vessel involvement",
            "Cherry angiomas appear as small, bright red dome-shaped bumps",
            "Angiokeratomas are dark red to blue-black, slightly rough bumps",
            "Pyogenic granulomas are rapidly growing, red, moist bumps that bleed easily",
            "May appear anywhere on the body"
        ],
        "awareness": "Most vascular lesions are benign and do not require treatment. However, rapidly growing lesions, those that bleed frequently, or those that change in appearance should be evaluated by a dermatologist to rule out more serious conditions.",
        "risk_level": "Usually Benign"
    }
}


# ==========================================
# PRE-LOAD MODEL ON STARTUP
# ==========================================

def preload_model():
    """Load the model at startup to avoid delay on first prediction."""
    try:
        load_model()
        print("[STARTUP] Model loaded successfully.")
    except Exception as e:
        print(f"[STARTUP] Warning: Could not pre-load model: {e}")


# ==========================================
# TEMPLATE CONTEXT HELPERS
# ==========================================

@app.context_processor
def inject_globals():
    return {
        "project_title": "Swin Transformer Skin Disease Classification",
        "class_names": CLASS_NAMES,
        "disease_full_names": DISEASE_FULL_NAMES,
        "num_classes": len(CLASS_NAMES)
    }


# ==========================================
# ROUTES — PAGES
# ==========================================

@app.route("/")
def dashboard():
    """Dashboard page."""
    stats = get_dataset_stats()
    model_status = get_model_status()
    metrics = get_evaluation_metrics("baseline_swin_tiny")
    if metrics is None:
        metrics = get_evaluation_metrics("baseline")
    improved_metrics = get_evaluation_metrics("improved_swin_tiny")

    cm = get_confusion_matrix("baseline_swin_tiny")
    if cm is None:
        cm = get_confusion_matrix("baseline")

    return render_template(
        "dashboard.html",
        stats=stats,
        model_status=model_status,
        metrics=metrics,
        improved_metrics=improved_metrics,
        confusion_matrix=cm,
        active_page="dashboard"
    )


@app.route("/predict")
def predict_page():
    """Image prediction page."""
    return render_template(
        "predict.html",
        active_page="predict"
    )


@app.route("/performance")
def performance_page():
    """Model performance page."""
    metrics = get_evaluation_metrics("baseline_swin_tiny")
    improved_metrics = get_evaluation_metrics("improved_swin_tiny")
    cr = get_classification_report("baseline_swin_tiny")
    improved_cr = get_classification_report("improved_swin_tiny")
    cm = get_confusion_matrix("baseline_swin_tiny")
    improved_cm = get_confusion_matrix("improved_swin_tiny")

    # Fallbacks
    if metrics is None:
        metrics = get_evaluation_metrics("baseline")
    if cr is None:
        cr = get_classification_report("baseline")
    if cm is None:
        cm = get_confusion_matrix("baseline")

    history_original = get_training_history("original")
    history_improved = get_training_history("improved")

    return render_template(
        "performance.html",
        metrics=metrics,
        improved_metrics=improved_metrics,
        classification_report=cr,
        improved_cr=improved_cr,
        confusion_matrix=cm,
        improved_cm=improved_cm,
        history_original=history_original,
        history_improved=history_improved,
        active_page="performance"
    )


@app.route("/diseases")
def diseases_page():
    """Disease information page."""
    return render_template(
        "diseases.html",
        disease_info=DISEASE_INFO,
        active_page="diseases"
    )


@app.route("/diseases/<disease_key>")
def disease_detail(disease_key):
    """Individual disease information page."""
    if disease_key not in DISEASE_INFO:
        return redirect(url_for("diseases_page"))

    info = DISEASE_INFO[disease_key]
    return render_template(
        "disease_detail.html",
        disease_key=disease_key,
        info=info,
        active_page="diseases"
    )


@app.route("/about")
def about_page():
    """About project page."""
    stats = get_dataset_stats()
    return render_template(
        "about.html",
        stats=stats,
        active_page="about"
    )


# ==========================================
# API ROUTES
# ==========================================

@app.route("/api/predict", methods=["POST"])
def api_predict():
    """API endpoint for single or multiple image prediction."""
    try:
        files = request.files.getlist("images")
        if not files or all(f.filename == "" for f in files):
            return jsonify({"error": "No images uploaded."}), 400

        results = predict_multiple(files)
        return jsonify({"results": results, "count": len(results)})

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/gradcam", methods=["POST"])
def api_gradcam():
    """API endpoint for Grad-CAM visualization."""
    try:
        if "image" not in request.files:
            return jsonify({"error": "No image uploaded."}), 400

        f = request.files["image"]
        valid, msg = validate_image_file(f)
        if not valid:
            return jsonify({"error": msg}), 400

        result = generate_gradcam(f)
        return jsonify(result)

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/model_status")
def api_model_status():
    """Return current model status."""
    return jsonify(get_model_status())


@app.route("/api/dataset_stats")
def api_dataset_stats():
    """Return dataset statistics."""
    return jsonify(get_dataset_stats())


@app.route("/api/metrics/<model_label>")
def api_metrics(model_label):
    """Return evaluation metrics for a specific model."""
    metrics = get_evaluation_metrics(model_label)
    if metrics is None:
        return jsonify({"error": f"No metrics found for '{model_label}'"}), 404
    return jsonify(metrics)


@app.route("/api/confusion_matrix/<model_label>")
def api_confusion_matrix(model_label):
    """Return confusion matrix for a specific model."""
    cm = get_confusion_matrix(model_label)
    if cm is None:
        return jsonify({"error": f"No confusion matrix found for '{model_label}'"}), 404
    return jsonify(cm)


@app.route("/api/training_history/<label>")
def api_training_history(label):
    """Return training history."""
    history = get_training_history(label)
    if history is None:
        return jsonify({"error": f"No training history found for '{label}'"}), 404
    return jsonify(history)


@app.route("/api/plot/<plot_name>")
def api_plot(plot_name):
    """Serve a plot image from the outputs/plots directory."""
    return send_from_directory(PLOTS_DIR, plot_name)


# ==========================================
# ERROR HANDLERS
# ==========================================

@app.errorhandler(404)
def page_not_found(e):
    return render_template("error.html", error_code=404, error_message="Page not found."), 404


@app.errorhandler(500)
def internal_error(e):
    return render_template("error.html", error_code=500, error_message="Internal server error."), 500


@app.errorhandler(413)
def file_too_large(e):
    return jsonify({"error": "File too large. Maximum size: 20 MB."}), 413


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":
    preload_model()
    print("\n==============================================")
    print("  Swin Transformer Skin Disease Classifier")
    print("  Starting Flask Web Application...")
    print("  URL: http://127.0.0.1:5000")
    print("==============================================\n")
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )

