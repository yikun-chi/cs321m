from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


TRAITS = ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"]
AGE_BANDS = ["18-24", "25-34", "35-44", "45-54", "55-64"]
OCCUPATIONS = [
    "undergraduate student",
    "graduate student",
    "software engineer",
    "nurse",
    "teacher",
    "restaurant manager",
    "freelance designer",
    "research assistant",
    "small business owner",
    "community organizer",
]
BACKGROUNDS = [
    "grew up in a busy urban household",
    "grew up in a quiet rural town",
    "moved often during childhood",
    "is the first in their family to attend college",
    "comes from a family that values debate and directness",
    "comes from a family that values harmony and restraint",
]
GOALS = [
    "wants to be seen as dependable",
    "wants to build closer relationships",
    "wants to avoid unnecessary conflict",
    "wants to prove competence",
    "wants more independence",
    "wants to be useful to people around them",
]
STRESSORS = [
    "financial pressure",
    "uncertainty about the future",
    "a strained friendship",
    "heavy workload",
    "family expectations",
    "recent criticism",
]
HABITS = [
    "takes notes before making decisions",
    "jokes when tense",
    "checks in with others before acting",
    "speaks up quickly when something seems wrong",
    "watches the room before joining in",
    "turns tasks into detailed lists",
]


@dataclass
class PersonaSeed:
    persona_id: str
    traits: dict[str, int]
    age_band: str
    occupation: str
    background: str
    goal: str
    stressor: str
    habit: str
    interpersonal_style: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "persona_id": self.persona_id,
            "traits": self.traits,
            "age_band": self.age_band,
            "occupation": self.occupation,
            "background": self.background,
            "goal": self.goal,
            "stressor": self.stressor,
            "habit": self.habit,
            "interpersonal_style": self.interpersonal_style,
        }


def _trait_phrase(name: str, value: int) -> str:
    if value >= 75:
        level = "high"
    elif value <= 25:
        level = "low"
    else:
        level = "midrange"
    return f"{level} {name}"


def generate_persona_seeds(n: int, seed: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    personas: list[PersonaSeed] = []
    for idx in range(n):
        traits = {trait: int(rng.integers(5, 96)) for trait in TRAITS}
        style_bits = [
            _trait_phrase("extraversion", traits["extraversion"]),
            _trait_phrase("agreeableness", traits["agreeableness"]),
            _trait_phrase("neuroticism", traits["neuroticism"]),
        ]
        personas.append(
            PersonaSeed(
                persona_id=f"P{idx + 1:04d}",
                traits=traits,
                age_band=str(rng.choice(AGE_BANDS)),
                occupation=str(rng.choice(OCCUPATIONS)),
                background=str(rng.choice(BACKGROUNDS)),
                goal=str(rng.choice(GOALS)),
                stressor=str(rng.choice(STRESSORS)),
                habit=str(rng.choice(HABITS)),
                interpersonal_style=", ".join(style_bits),
            )
        )
    return [persona.to_dict() for persona in personas]


def render_structured_profile(persona: dict[str, Any]) -> str:
    trait_lines = "\n".join(f"- {trait}: {score}th percentile" for trait, score in persona["traits"].items())
    return (
        f"Age band: {persona['age_band']}\n"
        f"Occupation/status: {persona['occupation']}\n"
        f"Background: {persona['background']}.\n"
        f"Current goal: {persona['goal']}.\n"
        f"Current stressor: {persona['stressor']}.\n"
        f"Common habit: {persona['habit']}.\n"
        f"Interpersonal style summary: {persona['interpersonal_style']}.\n"
        f"Personality profile:\n{trait_lines}"
    )


def render_narrative_vignette(persona: dict[str, Any]) -> str:
    t = persona["traits"]
    sociability = "readily joins conversations" if t["extraversion"] >= 55 else "often observes before speaking"
    cooperation = "tries to keep interactions considerate" if t["agreeableness"] >= 55 else "is willing to be blunt when frustrated"
    pressure = "becomes visibly tense under pressure" if t["neuroticism"] >= 55 else "usually looks steady under pressure"
    diligence = "likes plans and follow-through" if t["conscientiousness"] >= 55 else "improvises more than they plan"
    curiosity = "is drawn to new angles and unusual ideas" if t["openness"] >= 55 else "prefers familiar approaches that already work"
    return (
        f"{persona['persona_id']} is a {persona['age_band']} {persona['occupation']} who {persona['background']}. "
        f"They are dealing with {persona['stressor']} and privately {persona['goal']}. "
        f"In ordinary life, they {persona['habit']}. They {sociability}, {cooperation}, and {pressure}. "
        f"They {diligence}, and {curiosity}. These tendencies show up in small moments: how they enter a room, "
        f"how quickly they answer, and whether they protect harmony, competence, autonomy, or closeness when the situation becomes difficult."
    )


def render_act_history(persona: dict[str, Any]) -> str:
    t = persona["traits"]
    acts = [
        f"When a shared task became vague, {persona['persona_id']} {'made a checklist and assigned next steps' if t['conscientiousness'] >= 55 else 'waited to see what others would do before improvising a workable path'}.",
        f"At a casual gathering, {persona['persona_id']} {'started several conversations' if t['extraversion'] >= 55 else 'stayed near the edge until someone familiar invited them in'}.",
        f"After receiving criticism, {persona['persona_id']} {'replayed the comments and looked unsettled' if t['neuroticism'] >= 55 else 'took a breath and focused on what could be fixed'}.",
        f"When someone needed help, {persona['persona_id']} {'made room for the person and listened carefully' if t['agreeableness'] >= 55 else 'helped only after clarifying what was actually required'}.",
        f"Faced with an unusual idea, {persona['persona_id']} {'asked curious follow-up questions' if t['openness'] >= 55 else 'looked for practical evidence before engaging'}.",
        f"Under time pressure, {persona['persona_id']} {persona['habit']}.",
        f"When personal goals conflicted with group expectations, {persona['persona_id']} remembered that they {persona['goal']}.",
    ]
    return "\n".join(f"- {act}" for act in acts)


def render_persona(persona: dict[str, Any], protocol: str) -> str:
    if protocol == "structured_profile":
        return render_structured_profile(persona)
    if protocol == "narrative_vignette":
        return render_narrative_vignette(persona)
    if protocol == "act_history":
        return render_act_history(persona)
    raise ValueError(f"Unknown persona protocol: {protocol}")
