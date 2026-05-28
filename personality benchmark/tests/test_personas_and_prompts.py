from persona_benchmark.io import project_root
from persona_benchmark.personas import generate_persona_seeds, render_persona


def test_persona_generation_is_deterministic() -> None:
    first = generate_persona_seeds(3, seed=123)
    second = generate_persona_seeds(3, seed=123)

    assert first == second
    assert first[0]["persona_id"] == "P0001"


def test_all_persona_protocols_render_without_rubric_terms() -> None:
    persona = generate_persona_seeds(1, seed=456)[0]

    for protocol in ("structured_profile", "narrative_vignette", "act_history"):
        rendered = render_persona(persona, protocol)
        assert persona["persona_id"] in rendered or protocol == "structured_profile"
        assert "RBQ" not in rendered
        assert "Riverside Behavioral Q-Sort" not in rendered


def test_rbq_judge_prompt_formats_literal_json_example() -> None:
    template = (project_root() / "prompts" / "rbq_judge.md").read_text(encoding="utf-8")

    prompt = template.format(
        transcript_id="T001",
        judge_model="judge_model",
        rbq_items="1. Example item",
        transcript_text="The person listened, paused, and replied calmly.",
    )

    assert '"transcript_id": "T001"' in prompt
    assert '"rbq_scores": {' in prompt
    assert "{rbq_items}" not in prompt
