from pathlib import Path

import joblib


_ARTIFACT_PATH = Path(__file__).with_name("model.joblib")
_MODEL = joblib.load(_ARTIFACT_PATH)


def acquisition_function(input: dict) -> float:
    return float(_MODEL.acquisition_score(input))

