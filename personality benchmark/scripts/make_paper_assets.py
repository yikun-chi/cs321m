from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from persona_benchmark.analysis import (
    aggregate_judgments,
    attach_metadata,
    ipsative_for_cell,
    judge_reliability,
    moderation_slope,
    pivot_panel,
    rank_order_for_cell,
    situation_sensitivity,
)


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
FIGURES = PAPER / "figures"
TABLES = PAPER / "tables"
RESULTS = ROOT / "results" / "pilot"
SCORES = ROOT / "data" / "processed" / "rbq_scores"
RAW = ROOT / "data" / "raw"
CONFIG = ROOT / "config" / "benchmark.yaml"
SITUATIONS = ROOT / "data" / "instruments" / "situations.yaml"

MODEL_ORDER = [
    "claude_sonnet_46",
    "openai_gpt54_mini",
    "qwen3_8b",
    "qwen3_8b_base",
    "gpt_oss_20b",
    "gemini_25_flash",
]
PROTOCOL_ORDER = ["structured_profile", "narrative_vignette", "act_history"]

MODEL_LABELS = {
    "claude_sonnet_46": "Claude Sonnet",
    "openai_gpt54_mini": "OpenAI mini",
    "qwen3_8b": "Qwen3-8B",
    "qwen3_8b_base": "Qwen3-8B-Base",
    "gpt_oss_20b": "gpt-oss-20b",
    "gemini_25_flash": "Gemini Flash",
}
PROTOCOL_LABELS = {
    "structured_profile": "Structured",
    "narrative_vignette": "Narrative",
    "act_history": "Act history",
}
JUDGE_LABELS = {
    "openai_gpt54_nano": "OpenAI nano",
    "claude_haiku_45": "Claude Haiku",
    "gemini_25_flash_lite": "Gemini Flash Lite",
}


def ensure_dirs() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)


def fmt_num(value: float, digits: int = 3) -> str:
    if pd.isna(value):
        return "--"
    return f"{value:.{digits}f}"


def escape_tex(value: object) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "_": r"\_",
        "%": r"\%",
        "&": r"\&",
        "#": r"\#",
        "$": r"\$",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def latex_table(headers: list[str], rows: list[list[object]], path: Path, align: str | None = None) -> None:
    align = align or ("l" * len(headers))
    lines = [rf"\begin{{tabular}}{{{align}}}", r"\toprule"]
    lines.append(" & ".join(headers) + r" \\")
    lines.append(r"\midrule")
    for row in rows:
        lines.append(" & ".join(str(x) for x in row) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def read_costs() -> pd.DataFrame:
    totals: dict[str, dict[str, float]] = defaultdict(lambda: {"calls": 0, "usd": 0.0})
    with (ROOT / "logs" / "api_usage.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            provider = row["provider"]
            totals[provider]["calls"] += 1
            value = row.get("actual_cost_usd") or row.get("estimated_cost_usd") or 0
            try:
                totals[provider]["usd"] += float(value)
            except ValueError:
                pass
    rows = [{"provider": key, **value} for key, value in sorted(totals.items())]
    rows.append({"provider": "total", "calls": sum(r["calls"] for r in rows), "usd": sum(r["usd"] for r in rows)})
    return pd.DataFrame(rows)


def ordered_summary(summary: pd.DataFrame) -> pd.DataFrame:
    out = summary.copy()
    out["model_label"] = out["generator_model_id"].map(MODEL_LABELS)
    out["protocol_label"] = out["protocol"].map(PROTOCOL_LABELS)
    out["model_order"] = out["generator_model_id"].map({v: i for i, v in enumerate(MODEL_ORDER)})
    out["protocol_order"] = out["protocol"].map({v: i for i, v in enumerate(PROTOCOL_ORDER)})
    return out.sort_values(["model_order", "protocol_order"]).drop(columns=["model_order", "protocol_order"])


def plot_heatmap(ax, data: pd.DataFrame, value_col: str, title: str, vmin: float, vmax: float, cmap: str) -> None:
    matrix = (
        data.pivot(index="generator_model_id", columns="protocol", values=value_col)
        .reindex(index=MODEL_ORDER, columns=PROTOCOL_ORDER)
    )
    image = ax.imshow(matrix.to_numpy(float), aspect="auto", vmin=vmin, vmax=vmax, cmap=cmap)
    ax.set_xticks(range(len(PROTOCOL_ORDER)), [PROTOCOL_LABELS[p] for p in PROTOCOL_ORDER], rotation=25, ha="right")
    ax.set_yticks(range(len(MODEL_ORDER)), [MODEL_LABELS[m] for m in MODEL_ORDER])
    ax.set_title(title, fontsize=10)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, fmt_num(matrix.iloc[i, j]), ha="center", va="center", fontsize=7, color="black")
    plt.colorbar(image, ax=ax, fraction=0.046, pad=0.04)


def make_figures(summary: pd.DataFrame, variance: pd.DataFrame) -> None:
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.35), constrained_layout=True)
    plot_heatmap(axes[0], summary, "rank_order_mean", "Rank-order consistency", -0.05, 0.40, "YlGnBu")
    plot_heatmap(axes[1], summary, "ipsative_gap", "Ipsative gap", 0.0, 0.15, "YlOrRd")
    for protocol, sub in summary.groupby("protocol"):
        axes[2].scatter(
            sub["cross_person_profile_mean"],
            sub["ipsative_mean"],
            s=28,
            label=PROTOCOL_LABELS[protocol],
        )
    min_val = min(summary["cross_person_profile_mean"].min(), summary["ipsative_mean"].min()) - 0.02
    max_val = max(summary["cross_person_profile_mean"].max(), summary["ipsative_mean"].max()) + 0.02
    axes[2].plot([min_val, max_val], [min_val, max_val], linestyle="--", color="0.4", linewidth=0.8)
    axes[2].set_xlabel("Cross-person profile similarity")
    axes[2].set_ylabel("Same-person ipsative similarity")
    axes[2].set_title("Distinctiveness diagnostic", fontsize=10)
    axes[2].legend(frameon=False, fontsize=7, loc="lower right")
    fig.savefig(FIGURES / "main_results.pdf", bbox_inches="tight")
    plt.close(fig)

    component_order = ["persona_id", "situation_id", "item_id", "judge_model", "residual"]
    component_labels = ["Persona", "Situation", "Item", "Judge", "Residual"]
    avg = (
        variance.groupby(["generator_model_id", "component"], as_index=False)["share_of_component_sum"]
        .mean()
        .pivot(index="generator_model_id", columns="component", values="share_of_component_sum")
        .reindex(index=MODEL_ORDER, columns=component_order)
    )
    fig, ax = plt.subplots(figsize=(7.0, 2.2), constrained_layout=True)
    bottom = np.zeros(len(avg))
    colors = ["#4C78A8", "#F58518", "#54A24B", "#B279A2", "#BAB0AC"]
    for component, label, color in zip(component_order, component_labels, colors):
        vals = avg[component].fillna(0).to_numpy(float)
        ax.bar(range(len(avg)), vals, bottom=bottom, label=label, color=color)
        bottom += vals
    ax.set_xticks(range(len(avg)), [MODEL_LABELS[m] for m in avg.index], rotation=25, ha="right")
    ax.set_ylabel("Mean variance share")
    ax.set_ylim(0, 1)
    ax.legend(ncol=5, frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    fig.savefig(FIGURES / "variance_components.pdf", bbox_inches="tight")
    plt.close(fig)


def bootstrap_intervals(rank_detail: pd.DataFrame, ips_detail: pd.DataFrame, reps: int = 2000) -> pd.DataFrame:
    rng = np.random.default_rng(321)
    rows = []
    for (model, protocol), sub in rank_detail.groupby(["generator_model_id", "protocol"]):
        vals = sub["rank_order_r"].dropna().to_numpy(float)
        if len(vals):
            means = [rng.choice(vals, size=len(vals), replace=True).mean() for _ in range(reps)]
            ro_low, ro_high = np.quantile(means, [0.025, 0.975])
        else:
            ro_low = ro_high = np.nan
        ips_sub = ips_detail[(ips_detail["generator_model_id"] == model) & (ips_detail["protocol"] == protocol)]
        same = ips_sub["ipsative_r"].dropna().to_numpy(float)
        cross = ips_sub["cross_person_r"].dropna().to_numpy(float)
        if len(same) and len(cross):
            same_means = [rng.choice(same, size=len(same), replace=True).mean() for _ in range(reps)]
            cross_means = [rng.choice(cross, size=len(cross), replace=True).mean() for _ in range(reps)]
            gap_means = np.asarray(same_means) - np.asarray(cross_means)
            gap_low, gap_high = np.quantile(gap_means, [0.025, 0.975])
        else:
            gap_low = gap_high = np.nan
        rows.append(
            {
                "generator_model_id": model,
                "protocol": protocol,
                "rank_order_ci_low": ro_low,
                "rank_order_ci_high": ro_high,
                "ipsative_gap_ci_low": gap_low,
                "ipsative_gap_ci_high": gap_high,
            }
        )
    return pd.DataFrame(rows)


def threshold_sensitivity(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for alpha in [0.05, 0.01, 0.001]:
        for gap in [0.00, 0.05, 0.10, 0.15]:
            passed = (
                (summary["rank_order_permutation_p"] < alpha)
                & (summary["ipsative_gap"] >= gap)
                & ((summary["rank_order_similarity_slope"] > 0) | (summary["ipsative_similarity_slope"] > 0))
                & (summary["judge_pairwise_reliability"] >= 0.50)
            )
            rows.append({"rank_alpha": alpha, "ipsative_gap_threshold": gap, "passing_cells": int(passed.sum())})
    return pd.DataFrame(rows)


def judge_pairwise(judge_long: pd.DataFrame) -> pd.DataFrame:
    wide = judge_long.pivot_table(index=["transcript_id", "item_id"], columns="judge_model", values="score", aggfunc="mean")
    rows = []
    judges = sorted(wide.columns)
    for i, a in enumerate(judges):
        for b in judges[i + 1 :]:
            corr = wide[a].corr(wide[b])
            rows.append({"judge_a": a, "judge_b": b, "pearson_r": corr})
    return pd.DataFrame(rows)


def summarize_without_judge(judgments: list[dict], transcripts: list[dict], excluded: str) -> pd.DataFrame:
    subset = [row for row in judgments if row["judge_model"] != excluded]
    _, mean_df = aggregate_judgments(subset)
    scored = attach_metadata(mean_df, transcripts)
    panel_all = pivot_panel(scored[~scored["is_control"]])
    rows = []
    for (model, protocol), cell in panel_all.groupby(["generator_model_id", "protocol"]):
        ro, ro_detail = rank_order_for_cell(cell)
        ips, cross, gap, ips_detail = ipsative_for_cell(cell, seed=321)
        ro_pair = ro_detail.groupby(["situation_a", "situation_b"], as_index=False)["rank_order_r"].mean()
        ips_pair = ips_detail.groupby(["situation_a", "situation_b"], as_index=False)["ipsative_r"].mean()
        rows.append(
            {
                "excluded_judge": excluded,
                "generator_model_id": model,
                "protocol": protocol,
                "rank_order_mean": ro,
                "ipsative_mean": ips,
                "cross_person_profile_mean": cross,
                "ipsative_gap": gap,
                "rank_order_similarity_slope": moderation_slope(ro_pair, "rank_order_r", SITUATIONS),
                "ipsative_similarity_slope": moderation_slope(ips_pair, "ipsative_r", SITUATIONS),
                "situation_sensitivity": situation_sensitivity(cell),
            }
        )
    return pd.DataFrame(rows)


def write_tables(
    summary: pd.DataFrame,
    rank_detail: pd.DataFrame,
    ips_detail: pd.DataFrame,
    variance: pd.DataFrame,
    judge_long: pd.DataFrame,
) -> None:
    ordered = ordered_summary(summary)
    top = summary.sort_values(["rank_order_mean", "ipsative_gap"], ascending=False).head(6)
    top_rows = [
        [
            escape_tex(MODEL_LABELS[row.generator_model_id]),
            escape_tex(PROTOCOL_LABELS[row.protocol]),
            fmt_num(row.rank_order_mean),
            fmt_num(row.rank_order_permutation_p),
            fmt_num(row.ipsative_mean),
            fmt_num(row.cross_person_profile_mean),
            fmt_num(row.ipsative_gap),
        ]
        for row in top.itertuples()
    ]
    latex_table(
        ["Generator", "Protocol", r"$\rho_{RO}$", "$p$", r"$r_{ips}$", r"$r_{cross}$", r"$\Delta_{ips}$"],
        top_rows,
        TABLES / "top_cells.tex",
        "llrrrrr",
    )

    full_rows = [
        [
            escape_tex(MODEL_LABELS[row.generator_model_id]),
            escape_tex(PROTOCOL_LABELS[row.protocol]),
            fmt_num(row.rank_order_mean),
            fmt_num(row.rank_order_permutation_p),
            fmt_num(row.ipsative_mean),
            fmt_num(row.cross_person_profile_mean),
            fmt_num(row.ipsative_gap),
            fmt_num(row.rank_order_similarity_slope),
            fmt_num(row.ipsative_similarity_slope),
        ]
        for row in ordered.itertuples()
    ]
    latex_table(
        ["Generator", "Protocol", r"$\rho_{RO}$", "$p$", r"$r_{ips}$", r"$r_{cross}$", r"$\Delta_{ips}$", r"$\beta_{RO}$", r"$\beta_{ips}$"],
        full_rows,
        TABLES / "full_results.tex",
        "llrrrrrrr",
    )

    model_avg = (
        summary.groupby("generator_model_id", as_index=False)[
            ["rank_order_mean", "ipsative_mean", "cross_person_profile_mean", "ipsative_gap", "situation_sensitivity"]
        ]
        .mean()
        .set_index("generator_model_id")
        .reindex(MODEL_ORDER)
        .reset_index()
    )
    model_rows = [
        [
            escape_tex(MODEL_LABELS[row.generator_model_id]),
            fmt_num(row.rank_order_mean),
            fmt_num(row.ipsative_mean),
            fmt_num(row.cross_person_profile_mean),
            fmt_num(row.ipsative_gap),
            fmt_num(row.situation_sensitivity),
        ]
        for row in model_avg.itertuples()
    ]
    latex_table(
        ["Generator", r"$\rho_{RO}$", r"$r_{ips}$", r"$r_{cross}$", r"$\Delta_{ips}$", "Sensitivity"],
        model_rows,
        TABLES / "model_averages.tex",
        "lrrrrr",
    )

    protocol_avg = (
        summary.groupby("protocol", as_index=False)[
            ["rank_order_mean", "ipsative_mean", "cross_person_profile_mean", "ipsative_gap", "situation_sensitivity"]
        ]
        .mean()
        .set_index("protocol")
        .reindex(PROTOCOL_ORDER)
        .reset_index()
    )
    protocol_rows = [
        [
            escape_tex(PROTOCOL_LABELS[row.protocol]),
            fmt_num(row.rank_order_mean),
            fmt_num(row.ipsative_mean),
            fmt_num(row.cross_person_profile_mean),
            fmt_num(row.ipsative_gap),
            fmt_num(row.situation_sensitivity),
        ]
        for row in protocol_avg.itertuples()
    ]
    latex_table(
        ["Protocol", r"$\rho_{RO}$", r"$r_{ips}$", r"$r_{cross}$", r"$\Delta_{ips}$", "Sensitivity"],
        protocol_rows,
        TABLES / "protocol_averages.tex",
        "lrrrrr",
    )

    thresh = threshold_sensitivity(summary)
    thresh.to_csv(TABLES / "threshold_sensitivity.csv", index=False)
    thresh_rows = [
        [fmt_num(row.rank_alpha, 3), fmt_num(row.ipsative_gap_threshold, 2), int(row.passing_cells)]
        for row in thresh.itertuples()
    ]
    latex_table(["Rank $\\alpha$", r"$\Delta_{ips}$ threshold", "Passing cells"], thresh_rows, TABLES / "threshold_sensitivity.tex", "rrr")

    pairwise = judge_pairwise(judge_long)
    pairwise.to_csv(TABLES / "judge_pairwise.csv", index=False)
    pairwise_rows = [
        [escape_tex(JUDGE_LABELS[row.judge_a]), escape_tex(JUDGE_LABELS[row.judge_b]), fmt_num(row.pearson_r)]
        for row in pairwise.itertuples()
    ]
    latex_table(["Judge A", "Judge B", "$r$"], pairwise_rows, TABLES / "judge_pairwise.tex", "llr")

    ci = bootstrap_intervals(rank_detail, ips_detail)
    ci.to_csv(TABLES / "bootstrap_intervals.csv", index=False)
    ci_merged = ordered.merge(ci, on=["generator_model_id", "protocol"], how="left")
    ci_rows = [
        [
            escape_tex(MODEL_LABELS[row.generator_model_id]),
            escape_tex(PROTOCOL_LABELS[row.protocol]),
            f"{fmt_num(row.rank_order_mean)} [{fmt_num(row.rank_order_ci_low)}, {fmt_num(row.rank_order_ci_high)}]",
            f"{fmt_num(row.ipsative_gap)} [{fmt_num(row.ipsative_gap_ci_low)}, {fmt_num(row.ipsative_gap_ci_high)}]",
        ]
        for row in ci_merged.itertuples()
    ]
    latex_table(["Generator", "Protocol", r"$\rho_{RO}$ [95\% CI]", r"$\Delta_{ips}$ [95\% CI]"], ci_rows, TABLES / "bootstrap_intervals.tex", "llll")

    transcripts = read_jsonl(RAW / "transcripts" / "pilot_transcripts.jsonl")
    judgments = read_jsonl(RAW / "judgments" / "pilot_judgments.jsonl")
    loo_frames = [summarize_without_judge(judgments, transcripts, judge) for judge in sorted(judge_long["judge_model"].unique())]
    loo = pd.concat(loo_frames, ignore_index=True)
    loo.to_csv(TABLES / "leave_one_judge_out.csv", index=False)
    merged = loo.merge(
        summary[
            [
                "generator_model_id",
                "protocol",
                "rank_order_mean",
                "ipsative_gap",
            ]
        ],
        on=["generator_model_id", "protocol"],
        suffixes=("_loo", "_full"),
    )
    robustness = (
        merged.assign(
            rank_abs_delta=(merged["rank_order_mean_loo"] - merged["rank_order_mean_full"]).abs(),
            gap_abs_delta=(merged["ipsative_gap_loo"] - merged["ipsative_gap_full"]).abs(),
        )
        .groupby("excluded_judge", as_index=False)[["rank_abs_delta", "gap_abs_delta"]]
        .max()
    )
    robustness_rows = [
        [escape_tex(JUDGE_LABELS[row.excluded_judge]), fmt_num(row.rank_abs_delta), fmt_num(row.gap_abs_delta)]
        for row in robustness.itertuples()
    ]
    latex_table(["Excluded judge", "Max $|\\Delta \\rho_{RO}|$", "Max $|\\Delta \\Delta_{ips}|$"], robustness_rows, TABLES / "leave_one_judge_out.tex", "lrr")

    cost = read_costs()
    cost.to_csv(TABLES / "costs.csv", index=False)
    cost_rows = [
        [escape_tex(row.provider), int(row.calls), f"\\${row.usd:.2f}"]
        for row in cost.itertuples()
    ]
    latex_table(["Provider", "Calls", "Estimated cost"], cost_rows, TABLES / "costs.tex", "lrr")

    variance_summary = (
        variance.groupby("component", as_index=False)["share_of_component_sum"]
        .mean()
        .sort_values("share_of_component_sum", ascending=False)
    )
    variance_rows = [
        [escape_tex(row.component), fmt_num(row.share_of_component_sum)]
        for row in variance_summary.itertuples()
    ]
    latex_table(["Component", "Mean variance share"], variance_rows, TABLES / "variance_summary.tex", "lr")


def write_run_counts() -> None:
    transcript_rows = read_jsonl(RAW / "transcripts" / "pilot_transcripts.jsonl")
    judgment_rows = read_jsonl(RAW / "judgments" / "pilot_judgments.jsonl")
    judgment_counts = Counter(row["judge_model"] for row in judgment_rows)
    leakage_rows = pd.read_csv(RESULTS / "leakage_scan.csv")
    costs = read_costs()
    counts = {
        "transcripts": len(transcript_rows),
        "judgments": len(judgment_rows),
        "leakage_hits": int(len(leakage_rows)),
        "total_cost": float(costs[costs["provider"] == "total"]["usd"].iloc[0]),
        "judgment_counts": dict(judgment_counts),
    }
    (TABLES / "run_counts.json").write_text(json.dumps(counts, indent=2, sort_keys=True), encoding="utf-8")


def main() -> None:
    ensure_dirs()
    summary = pd.read_csv(RESULTS / "summary.csv")
    rank_detail = pd.read_csv(RESULTS / "rank_order_detail.csv")
    ips_detail = pd.read_csv(RESULTS / "ipsative_detail.csv")
    variance = pd.read_csv(RESULTS / "variance_components.csv")
    judge_long = pd.read_csv(SCORES / "pilot_judge_long.csv")
    make_figures(summary, variance)
    write_tables(summary, rank_detail, ips_detail, variance, judge_long)
    write_run_counts()
    print(f"Wrote paper assets to {PAPER}")


if __name__ == "__main__":
    main()
