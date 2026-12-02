
from pathlib import Path

import joblib
import pandas as pd


# ============================================================
# PATH CONFIGURATION
# ============================================================

# soil.py is located inside object_detection_app.
APP_DIR = Path(__file__).resolve().parent

# Locate the saved models directory.
MODEL_DIR = (
    APP_DIR.parent
    / "soil data"
    / "my work"
    / "saved_models"
)


# ============================================================
# MODEL FEATURE CONFIGURATION
# Must match the features used during model training.
# ============================================================

FEATURE_SETS = {
    "SQI_Class": [
        "Temperature (℃)",
        "humidity(%)",
        "Fertility(mg/kg)"
    ],

    "PH_Class": [
        "Temperature (℃)",
        "humidity(%)",
        "conductivity(us/cm)",
        "N(mg/kg)",
        "P(mg/kg)",
        "K(mg/kg)",
        "Fertility(mg/kg)"
    ],

    "Soil_Condition": [
        "humidity(%)",
        "conductivity(us/cm)",
        "N(mg/kg)",
        "P(mg/kg)",
        "K(mg/kg)",
        "Fertility(mg/kg)"
    ]
}


# ============================================================
# MODEL LOADING
# ============================================================

MODEL_FILES = {
    "SQI_Class": "SQI_Class_RandomForest.joblib",
    "PH_Class": "PH_Class_RandomForest.joblib",
    "Soil_Condition": "Soil_Condition_RandomForest.joblib"
}


def load_models():
    """Load all three trained Random Forest models."""

    models = {}

    for target, filename in MODEL_FILES.items():

        model_path = MODEL_DIR / filename

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model file not found: {model_path}"
            )

        models[target] = joblib.load(model_path)

    return models


# Load models once when this module is imported.
MODELS = load_models()


# ============================================================
# SENSOR INPUT VALIDATION
# ============================================================

REQUIRED_INPUTS = [
    "Temperature (℃)",
    "humidity(%)",
    "conductivity(us/cm)",
    "PH",
    "N(mg/kg)",
    "P(mg/kg)",
    "K(mg/kg)",
    "Fertility(mg/kg)"
]


def validate_sensor_data(sensor_data):
    """Validate the eight sensor readings."""

    if not isinstance(sensor_data, dict):
        raise TypeError("Sensor data must be provided as a dictionary.")

    missing = [
        feature for feature in REQUIRED_INPUTS
        if feature not in sensor_data
    ]

    if missing:
        raise ValueError(
            f"Missing sensor inputs: {', '.join(missing)}"
        )

    validated_data = {}

    for feature in REQUIRED_INPUTS:

        try:
            value = float(sensor_data[feature])
        except (TypeError, ValueError):
            raise ValueError(
                f"{feature} must be a valid number."
            )

        if not pd.notna(value):
            raise ValueError(
                f"{feature} cannot be NaN."
            )

        validated_data[feature] = value

    return validated_data


# ============================================================
# SOIL PREDICTION
# ============================================================

def predict_soil(sensor_data):
    """
    Generate predictions from all three Random Forest models.

    Returns:
        Dictionary containing predicted class and probability
        for SQI_Class, PH_Class and Soil_Condition.
    """

    sensor_data = validate_sensor_data(sensor_data)

    results = {}

    for target, model in MODELS.items():

        # Prepare only the features required by this model.
        features = FEATURE_SETS[target]

        input_df = pd.DataFrame(
            [[sensor_data[feature] for feature in features]],
            columns=features
        )

        # Predict the class.
        predicted_class = model.predict(input_df)[0]

        # Get probability for the predicted class.
        probabilities = model.predict_proba(input_df)[0]

        predicted_index = list(model.classes_).index(
            predicted_class
        )

        predicted_probability = float(
            probabilities[predicted_index]
        )

        results[target] = {
            "class": str(predicted_class),
            "probability": round(predicted_probability, 4)
        }

    return results
