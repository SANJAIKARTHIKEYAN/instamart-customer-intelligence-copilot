"""Fixed, digest-checked inference pipeline. No training or client files."""
from hashlib import sha256
from io import BytesIO
from math import isfinite
from pathlib import Path

import joblib
import pandas as pd

MODEL = Path(__file__).resolve().parents[1] / "outputs/lapse_model.joblib"
DIGEST = "93a7b0ac7f6dddaa56093a94ea23510aacd95f722858f9efd5d7a944057c46b3"
BOUNDS = {
    "recency": ("integer", 0, 151, "days"),
    "frequency": ("integer", 1, 29, "orders"),
    "monetary": ("number", 12, 14487.35, "INR"),
    "avg_discount": ("number", 0, 40, "percentage points"),
    "cancellation_rate": ("number", 0, 2/3, "fraction"),
    "avg_delivery_minutes": ("number", 8, 74, "minutes"),
    "age": ("number", 18, 60, "years"),
    "tenure_days": ("integer", 154, 609, "days"),
}
OPTIONS = {
    "city": ["Bengaluru", "Chennai", "Delhi", "Hyderabad", "Mumbai", "Pune"],
    "gender": ["female", "male", "unknown"],
    "favourite_category": ["Dairy", "Electronics", "Grocery", "Personal Care", "Snacks"],
}
FEATURES = list(BOUNDS) + list(OPTIONS)
SCHEMA = {k: dict(type=t, minimum=a, maximum=b, unit=u)
          for k, (t, a, b, u) in BOUNDS.items()}
SCHEMA.update({k: dict(type="string", enum=v, maxLength=32) for k, v in OPTIONS.items()})


def validate(row):
    if not isinstance(row, dict) or row.keys() != SCHEMA.keys():
        return False
    for key, (kind, low, high, _) in BOUNDS.items():
        value = row[key]
        if type(value) not in (int, float) or (kind == "integer" and type(value) is not int):
            return False
        if not low <= value <= high:
            return False
    return all(isinstance(row[k], str) and len(row[k]) <= 32 and row[k] in allowed
               for k, allowed in OPTIONS.items())


def load_model():
    data = MODEL.read_bytes()
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError
    model = joblib.load(BytesIO(data))
    encoder = model["preprocessor"].named_transformers_["categorical"]["encoder"]
    if (list(model.feature_names_in_) != FEATURES or sorted(model.classes_) != [0, 1]
            or [list(v) for v in encoder.categories_] != list(OPTIONS.values())):
        raise ValueError
    return model


def predict(model, row):
    frame = pd.DataFrame([row], columns=FEATURES)
    label = int(model.predict(frame)[0])
    positive = list(model.classes_).index(1)
    probability = float(model.predict_proba(frame)[0, positive])
    if label not in (0, 1) or not isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError
    return {"predicted_lapsed": label, "lapse_probability": probability}
