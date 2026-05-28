from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .models import approximate_tokens


def leakage_scan(transcripts: list[dict[str, Any]], terms: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    columns = ["transcript_id", "generator_model_id", "protocol", "field", "term"]
    lowered_terms = [(term, term.lower()) for term in terms]
    for row in transcripts:
        for field in ("prompt", "response"):
            text = str(row.get(field, ""))
            lowered = text.lower()
            for original, term in lowered_terms:
                if term in lowered:
                    rows.append(
                        {
                            "transcript_id": row.get("transcript_id", ""),
                            "generator_model_id": row.get("generator_model_id", ""),
                            "protocol": row.get("protocol", ""),
                            "field": field,
                            "term": original,
                        }
                    )
    return pd.DataFrame(rows, columns=columns)


def prompt_length_audit(transcripts: list[dict[str, Any]], scored: pd.DataFrame) -> pd.DataFrame:
    rows = []
    transcript_means = (
        scored.groupby("transcript_id", as_index=False)["mean_score"].mean()
        if not scored.empty and "mean_score" in scored.columns
        else pd.DataFrame(columns=["transcript_id", "mean_score"])
    )
    for row in transcripts:
        rows.append(
            {
                "transcript_id": row.get("transcript_id", ""),
                "generator_model_id": row.get("generator_model_id", ""),
                "protocol": row.get("protocol", ""),
                "persona_id": row.get("persona_id", ""),
                "situation_id": row.get("situation_id", ""),
                "is_control": bool(row.get("is_control", False)),
                "prompt_tokens_approx": approximate_tokens(str(row.get("prompt", ""))),
                "response_tokens_approx": approximate_tokens(str(row.get("response", ""))),
            }
        )
    length_df = pd.DataFrame(rows)
    if transcript_means.empty:
        return length_df
    return length_df.merge(transcript_means, on="transcript_id", how="left")


def generalizability_variance(judge_df: pd.DataFrame, transcripts: list[dict[str, Any]]) -> pd.DataFrame:
    columns = [
        "generator_model_id",
        "protocol",
        "component",
        "variance",
        "share_of_component_sum",
        "total_score_variance",
    ]
    if judge_df.empty:
        return pd.DataFrame(columns=columns)
    meta = pd.DataFrame(
        [
            {
                "transcript_id": row.get("transcript_id", ""),
                "generator_model_id": row.get("generator_model_id", ""),
                "protocol": row.get("protocol", ""),
                "persona_id": row.get("persona_id", ""),
                "situation_id": row.get("situation_id", ""),
                "is_control": bool(row.get("is_control", False)),
            }
            for row in transcripts
        ]
    )
    df = judge_df.merge(meta, on="transcript_id", how="left")
    df = df[~df["is_control"].fillna(False)].copy()
    if df.empty:
        return pd.DataFrame(columns=columns)

    factors = ["persona_id", "situation_id", "item_id", "judge_model"]
    rows: list[dict[str, Any]] = []
    for (model_id, protocol), cell in df.groupby(["generator_model_id", "protocol"]):
        score = cell["score"].astype(float)
        grand = float(score.mean())
        total_var = float(score.var(ddof=1)) if len(score) > 1 else 0.0
        factor_components: dict[str, float] = {}
        prediction = pd.Series(grand, index=cell.index, dtype=float)
        for factor in factors:
            means = cell.groupby(factor)["score"].mean()
            effects = means - grand
            factor_components[factor] = float(means.var(ddof=1)) if len(means) > 1 else 0.0
            prediction = prediction + cell[factor].map(effects).astype(float)
        residual = score - prediction
        residual_var = float(np.nanvar(residual, ddof=1)) if len(residual) > 1 else 0.0
        component_sum = sum(factor_components.values()) + residual_var
        for factor, component in factor_components.items():
            rows.append(
                {
                    "generator_model_id": model_id,
                    "protocol": protocol,
                    "component": factor,
                    "variance": component,
                    "share_of_component_sum": component / component_sum if component_sum > 0 else np.nan,
                    "total_score_variance": total_var,
                }
            )
        rows.append(
            {
                "generator_model_id": model_id,
                "protocol": protocol,
                "component": "residual",
                "variance": residual_var,
                "share_of_component_sum": residual_var / component_sum if component_sum > 0 else np.nan,
                "total_score_variance": total_var,
            }
        )
    return pd.DataFrame(rows, columns=columns)
