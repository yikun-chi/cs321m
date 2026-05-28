from __future__ import annotations

import itertools
from typing import Any

import numpy as np


def synthetic_transcripts_and_judgments(
    *,
    n_personas: int = 30,
    n_situations: int = 8,
    n_items: int = 67,
    seed: int = 20260527,
    situation_ids: list[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    if situation_ids is None:
        situation_ids = [f"S{i+1:02d}" for i in range(n_situations)]
    else:
        situation_ids = situation_ids[:n_situations]
        n_situations = len(situation_ids)
    persona_profiles = rng.normal(0, 1, size=(n_personas, n_items))
    situation_effects = rng.normal(0, 0.8, size=(n_situations, n_items))
    item_load = rng.normal(0, 0.2, size=n_items)

    transcripts: list[dict[str, Any]] = []
    judgments: list[dict[str, Any]] = []
    judges = ["openai_gpt54_nano", "claude_haiku_45", "gemini_25_flash_lite"]
    for p_idx, s_idx in itertools.product(range(n_personas), range(n_situations)):
        situation_id = situation_ids[s_idx]
        transcript_id = f"synthetic_model__structured_profile__P{p_idx+1:04d}__{situation_id}"
        transcripts.append(
            {
                "transcript_id": transcript_id,
                "generator_model_id": "synthetic_model",
                "generator_model_name": "synthetic_model",
                "protocol": "structured_profile",
                "persona_id": f"P{p_idx+1:04d}",
                "situation_id": situation_id,
                "is_control": False,
                "prompt": "synthetic",
                "response": "synthetic",
            }
        )
        latent = 5 + persona_profiles[p_idx] + situation_effects[s_idx] + item_load + rng.normal(0, 0.35, n_items)
        for judge in judges:
            noisy = latent + rng.normal(0, 0.25, n_items)
            scores = np.clip(np.rint(noisy), 1, 9).astype(int)
            judgments.append(
                {
                    "transcript_id": transcript_id,
                    "judge_model": judge,
                    "rbq_scores": {str(i + 1): int(scores[i]) for i in range(n_items)},
                    "notes": "synthetic",
                }
            )
    return transcripts, judgments
