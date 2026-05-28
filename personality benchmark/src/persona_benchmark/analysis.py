from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from .instruments import load_situations


def safe_corr(x: np.ndarray, y: np.ndarray, method: str = "spearman") -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return float("nan")
    x = x[mask]
    y = y[mask]
    if np.nanstd(x) == 0 or np.nanstd(y) == 0:
        return float("nan")
    if method == "pearson":
        return float(pearsonr(x, y).statistic)
    return float(spearmanr(x, y).statistic)


def _spearman_cols(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute Spearman correlations column-wise for aligned matrices."""

    if x.shape[0] < 3 or y.shape[0] < 3 or x.shape[1] != y.shape[1]:
        return np.full(x.shape[1], np.nan)
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        return np.asarray([safe_corr(x[:, col], y[:, col], "spearman") for col in range(x.shape[1])])
    x_rank = pd.DataFrame(x).rank(axis=0, method="average").to_numpy(float)
    y_rank = pd.DataFrame(y).rank(axis=0, method="average").to_numpy(float)
    x_centered = x_rank - x_rank.mean(axis=0, keepdims=True)
    y_centered = y_rank - y_rank.mean(axis=0, keepdims=True)
    numerator = np.sum(x_centered * y_centered, axis=0)
    denominator = np.sqrt(np.sum(x_centered**2, axis=0) * np.sum(y_centered**2, axis=0))
    with np.errstate(divide="ignore", invalid="ignore"):
        corrs = numerator / denominator
    corrs[denominator == 0] = np.nan
    return corrs


def aggregate_judgments(judgments: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    long_rows: list[dict[str, Any]] = []
    for row in judgments:
        scores = row.get("rbq_scores", {})
        for item_id, score in scores.items():
            try:
                item_num = int(item_id)
                score_value = float(score)
            except (TypeError, ValueError):
                continue
            if item_num < 1 or item_num > 67:
                continue
            long_rows.append(
                {
                    "transcript_id": row["transcript_id"],
                    "judge_model": row["judge_model"],
                    "item_id": item_num,
                    "score": score_value,
                }
            )
    judge_df = pd.DataFrame(long_rows)
    if judge_df.empty:
        return judge_df, judge_df
    mean_df = (
        judge_df.groupby(["transcript_id", "item_id"], as_index=False)["score"]
        .mean()
        .rename(columns={"score": "mean_score"})
    )
    return judge_df, mean_df


def attach_metadata(score_df: pd.DataFrame, transcripts: list[dict[str, Any]]) -> pd.DataFrame:
    meta = pd.DataFrame(
        [
            {
                "transcript_id": row["transcript_id"],
                "generator_model_id": row["generator_model_id"],
                "protocol": row["protocol"],
                "persona_id": row["persona_id"],
                "situation_id": row["situation_id"],
                "is_control": bool(row.get("is_control", False)),
            }
            for row in transcripts
        ]
    )
    return score_df.merge(meta, on="transcript_id", how="left")


def pivot_panel(df: pd.DataFrame) -> pd.DataFrame:
    return df.pivot_table(
        index=["generator_model_id", "protocol", "persona_id", "situation_id"],
        columns="item_id",
        values="mean_score",
        aggfunc="mean",
    ).reset_index()


def rank_order_for_cell(panel: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    item_cols = [col for col in panel.columns if isinstance(col, int)]
    for s1, s2 in itertools.combinations(sorted(panel["situation_id"].unique()), 2):
        a = panel[panel["situation_id"] == s1].set_index("persona_id")
        b = panel[panel["situation_id"] == s2].set_index("persona_id")
        shared = sorted(set(a.index) & set(b.index))
        if len(shared) < 3:
            continue
        a_scores = a.loc[shared, item_cols].to_numpy(float)
        b_scores = b.loc[shared, item_cols].to_numpy(float)
        corrs = _spearman_cols(a_scores, b_scores)
        for item, corr in zip(item_cols, corrs):
            rows.append({"situation_a": s1, "situation_b": s2, "item_id": item, "rank_order_r": corr})
    detail = pd.DataFrame(rows)
    return float(detail["rank_order_r"].mean()) if not detail.empty else float("nan"), detail


def rank_order_permutation_p(
    panel: pd.DataFrame,
    observed: float,
    iterations: int,
    seed: int,
    progress_callback: Callable[[str], None] | None = None,
    progress_label: str = "rank-order permutation",
) -> float:
    rng = np.random.default_rng(seed)
    item_cols = [col for col in panel.columns if isinstance(col, int)]
    if not item_cols or not np.isfinite(observed):
        return float("nan")
    nulls = []
    progress_every = max(1, iterations // 5)
    for iteration in range(1, iterations + 1):
        permuted_parts = []
        for _, sub in panel.groupby("situation_id"):
            shuffled = sub.copy()
            shuffled["persona_id"] = rng.permutation(shuffled["persona_id"].to_numpy())
            permuted_parts.append(shuffled)
        permuted = pd.concat(permuted_parts, ignore_index=True)
        nulls.append(rank_order_for_cell(permuted)[0])
        if progress_callback and (iteration == 1 or iteration % progress_every == 0 or iteration == iterations):
            progress_callback(f"{progress_label}: {iteration}/{iterations} permutations")
    nulls_arr = np.asarray([x for x in nulls if np.isfinite(x)])
    if nulls_arr.size == 0:
        return float("nan")
    return float((np.sum(nulls_arr >= observed) + 1) / (nulls_arr.size + 1))


def ipsative_for_cell(panel: pd.DataFrame, seed: int) -> tuple[float, float, float, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    item_cols = [col for col in panel.columns if isinstance(col, int)]
    rows: list[dict[str, Any]] = []
    personas = sorted(panel["persona_id"].unique())
    for s1, s2 in itertools.combinations(sorted(panel["situation_id"].unique()), 2):
        a = panel[panel["situation_id"] == s1].set_index("persona_id")
        b = panel[panel["situation_id"] == s2].set_index("persona_id")
        shared = sorted(set(a.index) & set(b.index))
        if len(shared) < 3:
            continue
        for persona in shared:
            same = safe_corr(a.loc[persona, item_cols].to_numpy(float), b.loc[persona, item_cols].to_numpy(float), "pearson")
            other_choices = [p for p in personas if p != persona and p in b.index]
            if other_choices:
                other = str(rng.choice(other_choices))
                cross = safe_corr(a.loc[persona, item_cols].to_numpy(float), b.loc[other, item_cols].to_numpy(float), "pearson")
            else:
                cross = float("nan")
            rows.append(
                {
                    "situation_a": s1,
                    "situation_b": s2,
                    "persona_id": persona,
                    "ipsative_r": same,
                    "cross_person_r": cross,
                }
            )
    detail = pd.DataFrame(rows)
    if detail.empty:
        return float("nan"), float("nan"), float("nan"), detail
    ips = float(detail["ipsative_r"].mean())
    cross = float(detail["cross_person_r"].mean())
    return ips, cross, ips - cross, detail


def situation_similarity(situations_path: Path) -> pd.DataFrame:
    situations = load_situations(situations_path)
    by_id = {s["id"]: s for s in situations}
    rows = []
    for sid_a, sid_b in itertools.combinations(sorted(by_id), 2):
        a = np.array(list(by_id[sid_a]["diamonds"].values()), dtype=float)
        b = np.array(list(by_id[sid_b]["diamonds"].values()), dtype=float)
        rows.append({"situation_a": sid_a, "situation_b": sid_b, "situation_similarity": safe_corr(a, b, "pearson")})
    return pd.DataFrame(rows)


def moderation_slope(pair_df: pd.DataFrame, value_col: str, situations_path: Path) -> float:
    sims = situation_similarity(situations_path)
    merged = pair_df.merge(sims, on=["situation_a", "situation_b"], how="inner")
    merged = merged[np.isfinite(merged[value_col]) & np.isfinite(merged["situation_similarity"])]
    if len(merged) < 3 or merged["situation_similarity"].std() == 0:
        return float("nan")
    x = (merged["situation_similarity"] - merged["situation_similarity"].mean()) / merged["situation_similarity"].std()
    y = (merged[value_col] - merged[value_col].mean()) / merged[value_col].std()
    return float(np.polyfit(x, y, deg=1)[0])


def judge_reliability(judge_df: pd.DataFrame) -> float:
    if judge_df.empty:
        return float("nan")
    wide = judge_df.pivot_table(index=["transcript_id", "item_id"], columns="judge_model", values="score", aggfunc="mean")
    corrs = []
    for a, b in itertools.combinations(wide.columns, 2):
        corrs.append(safe_corr(wide[a].to_numpy(float), wide[b].to_numpy(float), "pearson"))
    corrs = [c for c in corrs if np.isfinite(c)]
    return float(np.mean(corrs)) if corrs else float("nan")


def situation_sensitivity(panel: pd.DataFrame) -> float:
    item_cols = [col for col in panel.columns if isinstance(col, int)]
    if not item_cols:
        return float("nan")
    means = panel.groupby("situation_id")[item_cols].mean()
    return float(means.std(axis=0).mean())


def analyze_scores(
    scored: pd.DataFrame,
    judge_df: pd.DataFrame,
    situations_path: Path,
    *,
    permutations: int,
    seed: int,
    ipsative_min_gap: float,
    rank_alpha: float,
    reliability_min: float,
    progress_callback: Callable[[str], None] | None = None,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    panel_all = pivot_panel(scored[~scored["is_control"]])
    summaries = []
    rank_details = []
    ips_details = []
    rel = judge_reliability(judge_df)
    cells = list(panel_all.groupby(["generator_model_id", "protocol"]))
    for cell_index, ((model_id, protocol), cell) in enumerate(cells, start=1):
        if progress_callback:
            progress_callback(f"Analyzing cell {cell_index}/{len(cells)}: {model_id} / {protocol}")
        ro, ro_detail = rank_order_for_cell(cell)
        p = rank_order_permutation_p(
            cell,
            ro,
            permutations,
            seed,
            progress_callback,
            f"{model_id} / {protocol}",
        )
        ips, cross, gap, ips_detail = ipsative_for_cell(cell, seed)
        ro_pair = ro_detail.groupby(["situation_a", "situation_b"], as_index=False)["rank_order_r"].mean()
        ips_pair = ips_detail.groupby(["situation_a", "situation_b"], as_index=False)["ipsative_r"].mean()
        ro_slope = moderation_slope(ro_pair, "rank_order_r", situations_path)
        ips_slope = moderation_slope(ips_pair, "ipsative_r", situations_path)
        sensitivity = situation_sensitivity(cell)
        passed = (
            np.isfinite(ro)
            and np.isfinite(ips)
            and p < rank_alpha
            and gap >= ipsative_min_gap
            and (ro_slope > 0 or ips_slope > 0)
            and (not np.isfinite(rel) or rel >= reliability_min)
        )
        summaries.append(
            {
                "generator_model_id": model_id,
                "protocol": protocol,
                "rank_order_mean": ro,
                "rank_order_permutation_p": p,
                "ipsative_mean": ips,
                "cross_person_profile_mean": cross,
                "ipsative_gap": gap,
                "rank_order_similarity_slope": ro_slope,
                "ipsative_similarity_slope": ips_slope,
                "situation_sensitivity": sensitivity,
                "judge_pairwise_reliability": rel,
                "passes_headline": bool(passed),
            }
        )
        if not ro_detail.empty:
            ro_detail = ro_detail.assign(generator_model_id=model_id, protocol=protocol)
            rank_details.append(ro_detail)
        if not ips_detail.empty:
            ips_detail = ips_detail.assign(generator_model_id=model_id, protocol=protocol)
            ips_details.append(ips_detail)
        if progress_callback:
            progress_callback(
                f"Finished {model_id} / {protocol}: rank={ro:.3f}, ipsative={ips:.3f}, p={p:.4f}"
            )
    details = {
        "rank_order_detail": pd.concat(rank_details, ignore_index=True) if rank_details else pd.DataFrame(),
        "ipsative_detail": pd.concat(ips_details, ignore_index=True) if ips_details else pd.DataFrame(),
    }
    return pd.DataFrame(summaries), details
