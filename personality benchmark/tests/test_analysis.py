import pandas as pd

from persona_benchmark.analysis import (
    aggregate_judgments,
    analyze_scores,
    attach_metadata,
    ipsative_for_cell,
    pivot_panel,
    rank_order_for_cell,
)
from persona_benchmark.audits import generalizability_variance, leakage_scan, prompt_length_audit
from persona_benchmark.config import load_config, resolved_path
from persona_benchmark.instruments import load_situations
from persona_benchmark.synthetic import synthetic_transcripts_and_judgments


def test_aggregate_judgments_excludes_nonprimary_item_68() -> None:
    judgments = [
        {
            "transcript_id": "T001",
            "judge_model": "judge_a",
            "rbq_scores": {"1": 7, "67": 4, "68": 9, "notes": "extra judge prose"},
        }
    ]

    judge_df, mean_df = aggregate_judgments(judgments)

    assert sorted(judge_df["item_id"].unique()) == [1, 67]
    assert sorted(mean_df["item_id"].unique()) == [1, 67]


def test_synthetic_signal_produces_rank_order_and_ipsative_consistency() -> None:
    config = load_config()
    situations = load_situations(resolved_path(config, "instruments") / "situations.yaml")[:4]
    transcripts, judgments = synthetic_transcripts_and_judgments(
        n_personas=12,
        n_situations=4,
        seed=99,
        situation_ids=[s["id"] for s in situations],
    )
    _, mean_df = aggregate_judgments(judgments)
    scored = attach_metadata(mean_df, transcripts)
    panel = pivot_panel(scored)

    rank_order, _ = rank_order_for_cell(panel)
    ipsative, cross_person, gap, _ = ipsative_for_cell(panel, seed=99)

    assert rank_order > 0.15
    assert ipsative > cross_person
    assert gap > 0.10


def test_analyze_scores_returns_expected_columns_for_synthetic_data() -> None:
    config = load_config()
    situations = load_situations(resolved_path(config, "instruments") / "situations.yaml")[:4]
    transcripts, judgments = synthetic_transcripts_and_judgments(
        n_personas=10,
        n_situations=4,
        seed=101,
        situation_ids=[s["id"] for s in situations],
    )
    judge_df, mean_df = aggregate_judgments(judgments)
    scored = attach_metadata(mean_df, transcripts)

    summary, details = analyze_scores(
        scored,
        judge_df,
        resolved_path(config, "instruments") / "situations.yaml",
        permutations=20,
        seed=101,
        ipsative_min_gap=0.10,
        rank_alpha=0.10,
        reliability_min=0.50,
    )

    expected = {
        "generator_model_id",
        "protocol",
        "rank_order_mean",
        "rank_order_permutation_p",
        "ipsative_mean",
        "cross_person_profile_mean",
        "ipsative_gap",
        "judge_pairwise_reliability",
    }
    assert expected.issubset(summary.columns)
    assert summary.loc[0, "ipsative_gap"] > 0.10
    assert isinstance(details["rank_order_detail"], pd.DataFrame)


def test_audits_emit_expected_tables() -> None:
    transcripts = [
        {
            "transcript_id": "T001",
            "generator_model_id": "m",
            "protocol": "structured_profile",
            "persona_id": "P001",
            "situation_id": "S001",
            "is_control": False,
            "prompt": "No rubric here.",
            "response": "This accidentally says RBQ.",
        }
    ]
    judgments = [
        {"transcript_id": "T001", "judge_model": "j1", "rbq_scores": {"1": 6, "2": 4, "3": 5}},
        {"transcript_id": "T001", "judge_model": "j2", "rbq_scores": {"1": 7, "2": 4, "3": 5}},
    ]
    judge_df, mean_df = aggregate_judgments(judgments)
    scored = attach_metadata(mean_df, transcripts)

    assert not leakage_scan(transcripts, ["RBQ"]).empty
    assert "prompt_tokens_approx" in prompt_length_audit(transcripts, scored).columns
    assert "component" in generalizability_variance(judge_df, transcripts).columns
