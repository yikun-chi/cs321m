import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np


_SPACE_RE = re.compile(r"\s+")


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    return _SPACE_RE.sub(" ", text.casefold())


def normalize_condition(value: Any) -> str:
    text = normalize_text(value)
    if text in {"", "none", "null", "nan", "na", "n/a"}:
        return "none"
    return text


def safe_logit(p: float, eps: float = 1e-6) -> float:
    p = min(1.0 - eps, max(eps, float(p)))
    return math.log(p / (1.0 - p))


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-x))


def clip_probability(p: float, eps: float) -> float:
    return float(min(1.0 - eps, max(eps, p)))


def input_to_text(ex: dict) -> str:
    benchmark = str(ex.get("benchmark", "") or "")
    condition = str(ex.get("condition", "") or "none")
    subject = str(ex.get("subject_content", "") or "")
    item = str(ex.get("item_content", "") or "")
    return (
        f"Benchmark: {benchmark}\n"
        f"Condition: {condition}\n"
        f"Subject: {subject}\n"
        f"Item: {item}"
    )


@dataclass
class PgeLiteModel:
    vectorizer: Any
    classifier: Any
    text_weight: float
    global_logit: float
    subject_effects: dict[str, float]
    subject_display_effects: dict[str, float]
    benchmark_effects: dict[str, float]
    condition_effects: dict[str, float]
    benchmark_condition_effects: dict[str, float]
    clip_eps: float = 1e-5
    calibration_prior_var: float = 0.49
    max_calibration_abs: float = 1.5

    def __post_init__(self) -> None:
        self._display_items = sorted(
            self.subject_display_effects.items(), key=lambda kv: len(kv[0]), reverse=True
        )
        self._last_label_key = None
        self._last_offset = 0.0

    def base_logits(self, inputs: list[dict]) -> np.ndarray:
        texts = [input_to_text(ex) for ex in inputs]
        x = self.vectorizer.transform(texts)
        text_p = self.classifier.predict_proba(x)[:, 1]
        text_logits = np.array([safe_logit(p, self.clip_eps) for p in text_p], dtype=np.float64)
        effect_logits = np.array([self._effect_logit(ex) for ex in inputs], dtype=np.float64)
        return self.text_weight * text_logits + (1.0 - self.text_weight) * effect_logits

    def predict_many(self, inputs: list[dict], labeled: list[dict] | None = None) -> list[float]:
        logits = self.base_logits(inputs)
        offset = self._calibration_offset(labeled)
        probs = sigmoid(logits + offset)
        return [clip_probability(float(p), self.clip_eps) for p in probs]

    def predict_one(self, input: dict, labeled: list[dict] | None = None) -> float:
        return self.predict_many([input], labeled=labeled)[0]

    def acquisition_score(self, input: dict) -> float:
        p = self.predict_one(input, labeled=None)
        return float(p * (1.0 - p))

    def _effect_logit(self, ex: dict) -> float:
        benchmark = normalize_text(ex.get("benchmark", ""))
        condition = normalize_condition(ex.get("condition", "none"))
        subject = normalize_text(ex.get("subject_content", ""))

        value = self.global_logit
        value += self._subject_effect(subject)
        value += self.benchmark_effects.get(benchmark, 0.0)
        value += self.condition_effects.get(condition, 0.0)
        value += self.benchmark_condition_effects.get(f"{benchmark}||{condition}", 0.0)
        return float(value)

    def _subject_effect(self, normalized_subject_content: str) -> float:
        if not normalized_subject_content:
            return 0.0
        exact = self.subject_effects.get(normalized_subject_content)
        if exact is not None:
            return exact
        display_exact = self.subject_display_effects.get(normalized_subject_content)
        if display_exact is not None:
            return display_exact
        for display, effect in self._display_items:
            if display and display in normalized_subject_content:
                return effect
        return 0.0

    def _calibration_offset(self, labeled: list[dict] | None) -> float:
        if not labeled:
            return 0.0

        key = tuple(
            (
                normalize_text(ex.get("benchmark", "")),
                normalize_condition(ex.get("condition", "none")),
                normalize_text(ex.get("subject_content", "")),
                normalize_text(ex.get("item_content", ""))[:512],
                int(ex.get("label", 0)),
            )
            for ex in labeled
        )
        if key == self._last_label_key:
            return self._last_offset

        xs = []
        ys = []
        for ex in labeled:
            try:
                label = int(ex.get("label"))
            except Exception:
                continue
            if label not in {0, 1}:
                continue
            clean = {
                "benchmark": ex.get("benchmark", ""),
                "condition": ex.get("condition", "none"),
                "subject_content": ex.get("subject_content", ""),
                "item_content": ex.get("item_content", ""),
            }
            xs.append(clean)
            ys.append(label)

        if not xs:
            return 0.0

        logits = self.base_logits(xs)
        y = np.asarray(ys, dtype=np.float64)
        offset = 0.0
        inv_prior_var = 1.0 / max(1e-6, self.calibration_prior_var)
        for _ in range(12):
            p = sigmoid(logits + offset)
            grad = float(np.sum(p - y) + offset * inv_prior_var)
            hess = float(np.sum(p * (1.0 - p)) + inv_prior_var)
            if hess <= 0:
                break
            step = grad / hess
            offset -= step
            if abs(step) < 1e-5:
                break

        offset = float(np.clip(offset, -self.max_calibration_abs, self.max_calibration_abs))
        self._last_label_key = key
        self._last_offset = offset
        return offset

