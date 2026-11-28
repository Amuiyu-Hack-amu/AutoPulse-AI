
import os
import json
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_FILE = os.path.join(
    BASE_DIR,
    "vehicle_data.json"
)

FEATURES = [
    "engine_temperature",
    "vibration",
    "rpm",
    "battery_voltage",
    "speed",
    "fuel_level"
]

MIN_TRAINING_SAMPLES = 30


def load_vehicle_history():

    if not os.path.exists(DATA_FILE):
        return []

    try:
        with open(DATA_FILE, "r") as file:
            data = json.load(file)

        return data if isinstance(data, list) else []

    except (json.JSONDecodeError, OSError):
        return []


def extract_features(event):

    values = []

    for feature in FEATURES:

        try:
            value = float(event[feature])

            if not np.isfinite(value):
                return None

            values.append(value)

        except (KeyError, TypeError, ValueError):
            return None

    return values


def get_risk_level(score):

    if score >= 90:
        return "HIGH"

    elif score >= 70:
        return "MEDIUM"

    return "LOW"


def predict_vehicle_risk(event, history=None):

    if history is None:
        history = load_vehicle_history()

    current_features = extract_features(event)

    if current_features is None:

        return {
            "vehicle_id": event.get("vehicle_id"),
            "status": "INVALID DATA",
            "risk_score": None,
            "risk_level": "UNKNOWN",
            "prediction": "Missing or invalid sensor readings",
            "training_samples": 0
        }

    valid_records = []

    for record in history:

        features = extract_features(record)

        if features is not None:
            valid_records.append(features)

    if not valid_records:

        return {
            "vehicle_id": event.get("vehicle_id"),
            "status": "INSUFFICIENT DATA",
            "risk_score": None,
            "risk_level": "UNKNOWN",
            "prediction": "Collect vehicle sensor history first.",
            "training_samples": 0
        }

    training_data = np.array(
        valid_records,
        dtype=float
    )

    current_array = np.array(
        current_features,
        dtype=float
    ).reshape(1, -1)

    # Exclude the current event from training if it is
    # already stored in the historical dataset.

    matching_rows = np.where(
        np.all(
            np.isclose(
                training_data,
                current_array
            ),
            axis=1
        )
    )[0]

    if len(matching_rows) > 0:

        training_data = np.delete(
            training_data,
            matching_rows[-1],
            axis=0
        )

    sample_count = len(training_data)

    if sample_count < MIN_TRAINING_SAMPLES:

        return {
            "vehicle_id": event.get("vehicle_id"),
            "status": "INSUFFICIENT DATA",
            "risk_score": None,
            "risk_level": "UNKNOWN",
            "prediction": (
                f"Need at least {MIN_TRAINING_SAMPLES} "
                f"previous valid records. "
                f"Currently available: {sample_count}."
            ),
            "training_samples": sample_count
        }

    # Build the machine learning pipeline.

    model = Pipeline([
        (
            "scaler",
            StandardScaler()
        ),
        (
            "detector",
            IsolationForest(
                n_estimators=200,
                contamination=0.05,
                random_state=42
            )
        )
    ])

    # Train the model using historical sensor readings.

    model.fit(training_data)

    # Calculate anomaly scores.

    training_scores = model.decision_function(
        training_data
    )

    current_score = model.decision_function(
        current_array
    )[0]

    # Calculate relative anomaly risk using
    # the historical score distribution.

    risk_score = (
        np.mean(training_scores >= current_score) * 100
    )

    risk_score = round(float(risk_score), 2)

    # Predict whether the current sensor pattern
    # is considered unusual.

    prediction = model.predict(
        current_array
    )[0]

    is_anomaly = prediction == -1

    risk_level = get_risk_level(risk_score)

    if is_anomaly:

        message = (
            "Unusual vehicle sensor pattern detected. "
            "Vehicle inspection is recommended."
        )

    else:

        message = (
            "Vehicle sensor pattern is within "
            "the learned normal range."
        )

    return {
        "vehicle_id": event.get("vehicle_id"),
        "status": "MODEL READY",
        "risk_score": risk_score,
        "risk_level": risk_level,
        "is_anomaly": bool(is_anomaly),
        "prediction": message,
        "training_samples": sample_count
    }


if __name__ == "__main__":

    test_event = {
        "vehicle_id": "vehicle_test",
        "engine_temperature": 115,
        "vibration": 8.5,
        "rpm": 4500,
        "battery_voltage": 12.1,
        "speed": 95,
        "fuel_level": 45
    }

    result = predict_vehicle_risk(test_event)

    print("\n========== AUTOPULSE AI PREDICTION ==========")

    for key, value in result.items():

        print(f"{key}: {value}")

    print("=============================================\n")
