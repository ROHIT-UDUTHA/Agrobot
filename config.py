"""
Centralized configuration for the Plant Disease Classification System.
All paths, hyperparameters, and class metadata are defined here.
"""

import os

# ─── Paths ───────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(BASE_DIR, "train")
TEST_DIR = os.path.join(BASE_DIR, "test")
MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
GRADCAM_DIR = os.path.join(RESULTS_DIR, "gradcam")

MODEL_PATH = os.path.join(MODEL_DIR, "best_model.keras")
HISTORY_PATH = os.path.join(MODEL_DIR, "training_history.json")
CLASS_LABELS_PATH = os.path.join(MODEL_DIR, "class_labels.json")

# Create output directories
for _dir in [MODEL_DIR, RESULTS_DIR, GRADCAM_DIR]:
    os.makedirs(_dir, exist_ok=True)

# ─── Image & Data ────────────────────────────────────────────────────────────
IMG_SIZE = (224, 224)
IMG_SHAPE = (224, 224, 3)
BATCH_SIZE = 32
VALIDATION_SPLIT = 0.20
SEED = 42

# ─── Training — Phase 1 (Feature Extraction) ────────────────────────────────
PHASE1_EPOCHS = 20
PHASE1_LR = 1e-3

# ─── Training — Phase 2 (Fine-Tuning) ───────────────────────────────────────
PHASE2_EPOCHS = 15
PHASE2_LR = 1e-5
FINE_TUNE_AT = 100  # Unfreeze layers from this index onward in EfficientNetB0

# ─── Augmentation ────────────────────────────────────────────────────────────
ROTATION_FACTOR = 0.06          # ±20° expressed as fraction of 2π ≈ 0.055
ZOOM_FACTOR = 0.2
BRIGHTNESS_FACTOR = 0.2
CONTRAST_FACTOR = 0.2

# ─── Callbacks ───────────────────────────────────────────────────────────────
EARLY_STOP_PATIENCE = 5
REDUCE_LR_PATIENCE = 3
REDUCE_LR_FACTOR = 0.5

# ─── Class Labels (auto-discovered, sorted) ─────────────────────────────────
if os.path.exists(CLASS_LABELS_PATH):
    import json
    with open(CLASS_LABELS_PATH, "r", encoding="utf-8") as _f:
        CLASS_NAMES = json.load(_f)
elif os.path.exists(TRAIN_DIR):
    CLASS_NAMES = sorted([
        d for d in os.listdir(TRAIN_DIR)
        if os.path.isdir(os.path.join(TRAIN_DIR, d))
    ])
else:
    CLASS_NAMES = []

NUM_CLASSES = len(CLASS_NAMES)

# ─── Disease Information Database ────────────────────────────────────────────
DISEASE_INFO = {
    "apple leaf healthy": {
        "plant": "Apple",
        "status": "Healthy",
        "description": "The leaf shows no signs of disease. The plant appears to be in good health.",
        "symptoms": "No visible symptoms. Leaves are green, intact, and free of spots or discoloration.",
        "causes": "N/A — Healthy leaf.",
        "prevention": "Continue regular watering, proper fertilization, and periodic inspection.",
        "treatment": "No treatment needed. Maintain good agricultural practices.",
    },
    "apple leaf rust": {
        "plant": "Apple",
        "status": "Diseased",
        "description": "Cedar apple rust is a fungal disease caused by Gymnosporangium juniperi-virginianae.",
        "symptoms": "Bright orange-yellow spots on the upper leaf surface; tube-like projections on the underside.",
        "causes": "Fungal infection (Gymnosporangium juniperi-virginianae). Requires both apple and cedar/juniper hosts.",
        "prevention": "Remove nearby cedar/juniper trees. Apply fungicide sprays in spring. Choose resistant apple varieties.",
        "treatment": "Apply fungicides (myclobutanil or mancozeb) at early infection. Remove heavily infected leaves.",
    },
    "apple leaf scab": {
        "plant": "Apple",
        "status": "Diseased",
        "description": "Apple scab is a common fungal disease caused by Venturia inaequalis.",
        "symptoms": "Olive-green to dark brown velvety spots on leaves. Leaves may curl, yellow, and drop prematurely.",
        "causes": "Fungal infection (Venturia inaequalis). Thrives in cool, wet spring weather.",
        "prevention": "Plant resistant varieties. Ensure good air circulation. Rake and destroy fallen leaves in autumn.",
        "treatment": "Apply fungicides (captan or sulfur-based) during bud break through petal fall. Prune for airflow.",
    },
    "corn gray leaf spot": {
        "plant": "Corn",
        "status": "Diseased",
        "description": "Gray leaf spot is a foliar disease caused by the fungus Cercospora zeae-maydis.",
        "symptoms": "Rectangular, gray to tan lesions running parallel to leaf veins. Lesions may coalesce, causing large dead areas.",
        "causes": "Fungal infection (Cercospora zeae-maydis). Favored by warm, humid conditions and reduced tillage.",
        "prevention": "Rotate crops. Use resistant hybrids. Practice conventional tillage to bury residue.",
        "treatment": "Apply foliar fungicides (strobilurin or triazole) at early lesion development.",
    },
    "corn leaf": {
        "plant": "Corn",
        "status": "Healthy",
        "description": "The corn leaf is healthy with no visible signs of disease.",
        "symptoms": "No visible symptoms. Leaves are green and free from lesions.",
        "causes": "N/A — Healthy leaf.",
        "prevention": "Maintain proper crop rotation, balanced fertilization, and pest management.",
        "treatment": "No treatment needed. Continue good farming practices.",
    },
    "corn leaf blight": {
        "plant": "Corn",
        "status": "Diseased",
        "description": "Northern corn leaf blight is caused by the fungus Exserohilum turcicum.",
        "symptoms": "Long, elliptical, grayish-green to tan lesions (1–6 inches) on leaves. Severe cases cause entire leaves to die.",
        "causes": "Fungal infection (Exserohilum turcicum). Spread by wind and rain. Favored by moderate temperatures and high humidity.",
        "prevention": "Use resistant hybrids. Rotate crops. Practice tillage to reduce inoculum.",
        "treatment": "Apply foliar fungicides at early tassel stage if conditions favor disease spread.",
    },
    "corn leaf rust": {
        "plant": "Corn",
        "status": "Diseased",
        "description": "Common rust of corn is caused by the fungus Puccinia sorghi.",
        "symptoms": "Small, circular to elongated, reddish-brown pustules on both leaf surfaces. Pustules darken with age.",
        "causes": "Fungal infection (Puccinia sorghi). Spores are wind-dispersed. Favored by cool, humid conditions.",
        "prevention": "Plant resistant hybrids. Early planting to avoid peak spore periods.",
        "treatment": "Foliar fungicides (strobilurin-based) if disease pressure is high before tasseling.",
    },
    "potato leaf blight": {
        "plant": "Potato",
        "status": "Diseased",
        "description": "Potato blight (late blight) is caused by the oomycete Phytophthora infestans — the organism behind the Irish Potato Famine.",
        "symptoms": "Dark, water-soaked lesions on leaves that rapidly expand. White mold may appear on the underside in humid conditions.",
        "causes": "Oomycete infection (Phytophthora infestans). Spreads rapidly in cool, wet weather.",
        "prevention": "Use certified disease-free seed. Destroy volunteer plants. Ensure good drainage and airflow.",
        "treatment": "Apply protectant fungicides (chlorothalonil, mancozeb) preventively. Destroy infected plants immediately.",
    },
    "potato leafroll virus": {
        "plant": "Potato",
        "status": "Diseased",
        "description": "Potato leafroll virus (PLRV) is a phloem-limited virus transmitted by green peach aphids.",
        "symptoms": "Upward rolling of upper leaves, pale green to yellow coloring, leathery texture. Reduced tuber yield.",
        "causes": "Viral infection (PLRV) transmitted by aphid vectors (Myzus persicae).",
        "prevention": "Use virus-free seed potatoes. Control aphid populations. Remove infected plants promptly.",
        "treatment": "No cure for viral infection. Control aphid vectors with insecticides. Remove and destroy infected plants.",
    },
    "tomato leaf bacterial spot": {
        "plant": "Tomato",
        "status": "Diseased",
        "description": "Bacterial spot is caused by several species of Xanthomonas.",
        "symptoms": "Small, dark, water-soaked spots on leaves. Spots may have yellow halos. Leaves may turn yellow and drop.",
        "causes": "Bacterial infection (Xanthomonas spp.). Spread by rain splash, contaminated seed, and tools.",
        "prevention": "Use disease-free seed and transplants. Avoid overhead irrigation. Rotate crops.",
        "treatment": "Copper-based bactericides can slow spread. Remove severely affected plants. No cure once established.",
    },
    "tomato leaf early blight": {
        "plant": "Tomato",
        "status": "Diseased",
        "description": "Early blight is caused by the fungus Alternaria solani.",
        "symptoms": "Dark brown spots with concentric rings (target-like pattern) on older leaves. Leaves may yellow and drop.",
        "causes": "Fungal infection (Alternaria solani). Favored by warm, humid weather and poor air circulation.",
        "prevention": "Mulch around plants. Water at base. Rotate crops. Remove lower leaves touching soil.",
        "treatment": "Apply fungicides (chlorothalonil or copper-based) at first sign. Remove infected leaves.",
    },
    "tomato leaf healthy": {
        "plant": "Tomato",
        "status": "Healthy",
        "description": "The tomato leaf is healthy with no visible signs of disease.",
        "symptoms": "No visible symptoms. Leaves are green, firm, and properly shaped.",
        "causes": "N/A — Healthy leaf.",
        "prevention": "Maintain proper watering, fertilization, and pest management practices.",
        "treatment": "No treatment needed. Continue regular care.",
    },
    "tomato leaf late blight": {
        "plant": "Tomato",
        "status": "Diseased",
        "description": "Late blight is caused by the oomycete Phytophthora infestans — the same organism that causes potato blight.",
        "symptoms": "Large, irregular, water-soaked, greenish-gray spots on leaves. White fuzzy growth on undersides in humid conditions.",
        "causes": "Oomycete infection (Phytophthora infestans). Spreads explosively in cool, rainy weather.",
        "prevention": "Ensure good airflow. Avoid overhead watering. Use resistant varieties. Apply preventive fungicide.",
        "treatment": "Remove and destroy infected plants immediately. Apply fungicides (chlorothalonil, mancozeb) to remaining plants.",
    },
    "tomato leaf mold": {
        "plant": "Tomato",
        "status": "Diseased",
        "description": "Tomato leaf mold is caused by the fungus Passalora fulva (formerly Cladosporium fulvum).",
        "symptoms": "Pale green to yellow spots on upper leaf surface. Olive-green to brown velvety mold on underside.",
        "causes": "Fungal infection (Passalora fulva). Thrives in high humidity (>85%) and warm temperatures.",
        "prevention": "Improve greenhouse ventilation. Reduce humidity. Use resistant varieties. Space plants for airflow.",
        "treatment": "Apply fungicides (chlorothalonil). Remove infected leaves. Improve air circulation.",
    },
    "tomato leaf powdery mildew": {
        "plant": "Tomato",
        "status": "Diseased",
        "description": "Powdery mildew on tomato is caused by fungi such as Leveillula taurica or Oidium neolycopersici.",
        "symptoms": "White powdery patches on leaf surfaces. Yellow spots may appear on upper surface. Leaves may dry out and drop.",
        "causes": "Fungal infection. Unlike most fungi, powdery mildew thrives in dry, warm conditions with moderate humidity.",
        "prevention": "Ensure good air circulation. Avoid excessive nitrogen fertilization. Use resistant varieties.",
        "treatment": "Apply sulfur-based or potassium bicarbonate fungicides. Neem oil can be effective for mild cases.",
    },
    "tomato septoria leaf spot": {
        "plant": "Tomato",
        "status": "Diseased",
        "description": "Septoria leaf spot is caused by the fungus Septoria lycopersici.",
        "symptoms": "Numerous small, circular spots (1-3mm) with dark borders and tan/gray centers. Black pycnidia may be visible in centers.",
        "causes": "Fungal infection (Septoria lycopersici). Spread by rain splash from infected debris. Favored by warm, wet weather.",
        "prevention": "Rotate crops (3-year rotation). Mulch around plants. Avoid overhead watering. Remove lower leaves.",
        "treatment": "Apply fungicides (chlorothalonil, mancozeb, or copper-based) at first sign. Remove infected leaves.",
    },
}
