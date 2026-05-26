from pathlib import Path

import joblib


_ARTIFACT_PATH = Path(__file__).with_name("model.joblib")
_MODEL = joblib.load(_ARTIFACT_PATH)


def predict(input: dict, labeled: list[dict] | None = None) -> float:
    return float(_MODEL.predict_one(input, labeled=labeled))

