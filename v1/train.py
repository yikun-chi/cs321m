import argparse
import json
import math
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pge_lite import PgeLiteModel, input_to_text, normalize_condition, normalize_text, safe_logit, sigmoid


DATASET_ID = "aims-foundations/measurement-db"
REGISTRY_FILES = {"items.parquet", "subjects.parquet", "benchmarks.parquet"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["item", "random"], default="item")
    parser.add_argument("--val-frac", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=100_000)
    parser.add_argument("--n-features", type=int, default=2**20)
    parser.add_argument("--alpha", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=321)
    parser.add_argument("--max-rows", type=int, default=0, help="0 means use all rows")
    parser.add_argument("--output-dir", type=Path, default=SCRIPT_DIR)
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / "data" / "measurement_db")
    parser.add_argument("--refresh-cache", action="store_true")
    return parser.parse_args()


def download_dataset_files() -> list[str]:
    api = HfApi()
    files = api.list_repo_files(DATASET_ID, repo_type="dataset")
    response_files = [
        f
        for f in files
        if f.endswith(".parquet")
        and not f.endswith("_traces.parquet")
        and f not in REGISTRY_FILES
    ]
    return sorted(response_files)


def read_parquet(name: str, columns: list[str] | None = None) -> pd.DataFrame:
    path = hf_hub_download(DATASET_ID, name, repo_type="dataset")
    return pd.read_parquet(path, columns=columns)


def prepare_cache(cache_dir: Path, refresh: bool = False) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    response_cache = cache_dir / "responses_binary.parquet"
    manifest_cache = cache_dir / "manifest.json"

    if response_cache.exists() and not refresh:
        print(f"using existing prepared cache at {cache_dir}", flush=True)
        return

    for name in ["items.parquet", "subjects.parquet", "benchmarks.parquet"]:
        target = cache_dir / name
        if target.exists() and not refresh:
            continue
        df = read_parquet(name)
        df.to_parquet(target, index=False)
        print(f"cached {name}: {len(df):,} rows", flush=True)

    frames = []
    response_files = download_dataset_files()
    for name in response_files:
        df = read_parquet(
            name,
            columns=["subject_id", "item_id", "benchmark_id", "test_condition", "response"],
        )
        df = df[df["response"].isin([0.0, 1.0, 0, 1])].copy()
        df["response"] = df["response"].astype(np.int8)
        df["test_condition"] = df["test_condition"].map(normalize_condition)
        frames.append(df)
        print(f"prepared {name}: {len(df):,} binary rows", flush=True)

    responses = pd.concat(frames, ignore_index=True)
    responses.to_parquet(response_cache, index=False)
    manifest_cache.write_text(
        json.dumps(
            {
                "dataset": DATASET_ID,
                "response_files": response_files,
                "binary_rows": int(len(responses)),
                "registry_files": sorted(REGISTRY_FILES),
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(f"cached binary responses: {len(responses):,} rows at {response_cache}", flush=True)


def read_registry_file(cache_dir: Path, name: str) -> pd.DataFrame:
    local = cache_dir / name
    if local.exists():
        return pd.read_parquet(local)
    return read_parquet(name)


def subject_content(row: pd.Series) -> str:
    parts = [f"Name: {row.get('display_name') or ''}"]
    for key, label in [
        ("provider", "Organization"),
        ("params", "Parameters"),
        ("release_date", "Released"),
    ]:
        value = row.get(key)
        if value is not None and not pd.isna(value):
            text = str(value).strip()
            if text:
                parts.append(f"{label}: {text}")
    raw = row.get("raw_labels_seen")
    if isinstance(raw, (list, tuple, np.ndarray)) and len(raw):
        parts.append("Known labels: " + ", ".join(str(x) for x in raw[:8]))
    return "\n".join(parts)


def benchmark_content(row: pd.Series) -> str:
    parts = [str(row.get("name") or row.get("benchmark_id") or "")]
    desc = row.get("description")
    if desc is not None and not pd.isna(desc) and str(desc).strip():
        parts.append(str(desc).strip())
    domain = row.get("domain")
    if isinstance(domain, (list, tuple, np.ndarray)) and len(domain):
        parts.append("Domain: " + ", ".join(str(x) for x in domain))
    return "\n".join(parts)


def load_registries(cache_dir: Path) -> dict:
    subjects = read_registry_file(cache_dir, "subjects.parquet")
    items = read_registry_file(cache_dir, "items.parquet")
    benchmarks = read_registry_file(cache_dir, "benchmarks.parquet")

    subjects["subject_content"] = subjects.apply(subject_content, axis=1)
    subjects["display_norm"] = subjects["display_name"].map(normalize_text)
    subjects["subject_norm"] = subjects["subject_content"].map(normalize_text)
    benchmarks["benchmark_content"] = benchmarks.apply(benchmark_content, axis=1)

    return {
        "item_content": dict(zip(items["item_id"], items["content"].fillna("").astype(str))),
        "subject_content": dict(zip(subjects["subject_id"], subjects["subject_content"].astype(str))),
        "subject_display_norm": dict(zip(subjects["subject_id"], subjects["display_norm"])),
        "subject_norm": dict(zip(subjects["subject_id"], subjects["subject_norm"])),
        "benchmark_content": dict(zip(benchmarks["benchmark_id"], benchmarks["benchmark_content"].astype(str))),
        "benchmark_runtime": dict(zip(benchmarks["benchmark_id"], benchmarks["benchmark_id"].astype(str))),
    }


def load_responses(max_rows: int, seed: int, cache_dir: Path, refresh_cache: bool) -> pd.DataFrame:
    response_cache = cache_dir / "responses_binary.parquet"
    if response_cache.exists() and not refresh_cache:
        print(f"loading prepared binary responses from {response_cache}", flush=True)
        responses = pd.read_parquet(response_cache)
        if max_rows and len(responses) > max_rows:
            responses = responses.sample(n=max_rows, random_state=seed).reset_index(drop=True)
        return responses

    prepare_cache(cache_dir, refresh=refresh_cache)
    if response_cache.exists():
        responses = pd.read_parquet(response_cache)
        if max_rows and len(responses) > max_rows:
            responses = responses.sample(n=max_rows, random_state=seed).reset_index(drop=True)
        return responses

    frames = []
    for name in download_dataset_files():
        df = read_parquet(
            name,
            columns=["subject_id", "item_id", "benchmark_id", "test_condition", "response"],
        )
        df = df[df["response"].isin([0.0, 1.0, 0, 1])].copy()
        df["response"] = df["response"].astype(np.int8)
        df["test_condition"] = df["test_condition"].map(normalize_condition)
        frames.append(df)
        print(f"loaded {name}: {len(df):,} binary rows", flush=True)

    responses = pd.concat(frames, ignore_index=True)
    if max_rows and len(responses) > max_rows:
        responses = responses.sample(n=max_rows, random_state=seed).reset_index(drop=True)
    return responses


def make_examples(df: pd.DataFrame, maps: dict) -> list[dict]:
    item_map = maps["item_content"]
    subject_map = maps["subject_content"]
    bench_map = maps["benchmark_runtime"]
    return [
        {
            "benchmark": bench_map.get(bench, bench),
            "condition": cond,
            "subject_content": subject_map.get(subject, subject),
            "item_content": item_map.get(item, ""),
        }
        for subject, item, bench, cond in zip(
            df["subject_id"].to_numpy(),
            df["item_id"].to_numpy(),
            df["benchmark_id"].to_numpy(),
            df["test_condition"].to_numpy(),
        )
    ]


def iter_batches(df: pd.DataFrame, maps: dict, indices: np.ndarray, batch_size: int):
    for start in range(0, len(indices), batch_size):
        batch_idx = indices[start : start + batch_size]
        batch = df.iloc[batch_idx]
        examples = make_examples(batch, maps)
        texts = [input_to_text(ex) for ex in examples]
        y = batch["response"].to_numpy(dtype=np.int8)
        yield batch, texts, y


def make_split(df: pd.DataFrame, split: str, val_frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    if split == "random":
        all_idx = np.arange(len(df))
        rng.shuffle(all_idx)
        n_val = int(round(len(all_idx) * val_frac))
        return all_idx[n_val:], all_idx[:n_val]

    item_ids = df["item_id"].drop_duplicates().to_numpy()
    rng.shuffle(item_ids)
    n_val_items = int(round(len(item_ids) * val_frac))
    val_items = set(item_ids[:n_val_items])
    val_mask = df["item_id"].isin(val_items).to_numpy()
    val_idx = np.flatnonzero(val_mask)
    train_idx = np.flatnonzero(~val_mask)
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


def group_effects(
    train_df: pd.DataFrame,
    y_col: str,
    key_col: str,
    key_to_runtime: dict | None,
    global_p: float,
    global_logit: float,
    alpha: float,
) -> dict[str, float]:
    grouped = train_df.groupby(key_col, observed=True)[y_col].agg(["sum", "count"])
    result = {}
    for key, row in grouped.iterrows():
        p = (float(row["sum"]) + alpha * global_p) / (float(row["count"]) + alpha)
        runtime_key = key_to_runtime.get(key, key) if key_to_runtime is not None else key
        norm_key = normalize_text(runtime_key)
        if norm_key:
            result[norm_key] = safe_logit(p) - global_logit
    return result


def build_effect_model(train_df: pd.DataFrame, maps: dict) -> dict:
    y = train_df["response"].astype(float)
    global_p = float(y.mean())
    global_logit = safe_logit(global_p)

    subject_effects = group_effects(
        train_df, "response", "subject_id", maps["subject_norm"], global_p, global_logit, alpha=100.0
    )
    subject_display_effects = group_effects(
        train_df, "response", "subject_id", maps["subject_display_norm"], global_p, global_logit, alpha=100.0
    )
    benchmark_effects = group_effects(
        train_df, "response", "benchmark_id", maps["benchmark_runtime"], global_p, global_logit, alpha=500.0
    )
    condition_effects = group_effects(
        train_df, "response", "test_condition", None, global_p, global_logit, alpha=500.0
    )

    tmp = train_df.copy()
    tmp["benchmark_condition"] = tmp["benchmark_id"].astype(str) + "||" + tmp["test_condition"].astype(str)
    grouped = tmp.groupby("benchmark_condition", observed=True)["response"].agg(["sum", "count"])
    benchmark_condition_effects = {}
    for key, row in grouped.iterrows():
        bench, cond = key.split("||", 1)
        bench_name = normalize_text(maps["benchmark_runtime"].get(bench, bench))
        cond_norm = normalize_condition(cond)
        p = (float(row["sum"]) + 500.0 * global_p) / (float(row["count"]) + 500.0)
        benchmark_condition_effects[f"{bench_name}||{cond_norm}"] = safe_logit(p) - global_logit

    return {
        "global_logit": global_logit,
        "subject_effects": subject_effects,
        "subject_display_effects": subject_display_effects,
        "benchmark_effects": benchmark_effects,
        "condition_effects": condition_effects,
        "benchmark_condition_effects": benchmark_condition_effects,
    }


def train_text_model(
    train_df: pd.DataFrame,
    maps: dict,
    args: argparse.Namespace,
) -> tuple[HashingVectorizer, SGDClassifier]:
    vectorizer = HashingVectorizer(
        n_features=args.n_features,
        alternate_sign=False,
        norm="l2",
        lowercase=True,
        ngram_range=(1, 2),
    )
    classifier = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=args.alpha,
        learning_rate="optimal",
        average=True,
        random_state=args.seed,
        max_iter=1,
        tol=None,
    )

    classes = np.array([0, 1], dtype=np.int8)
    rng = np.random.default_rng(args.seed)
    base_indices = np.arange(len(train_df))
    first = True
    for epoch in range(args.epochs):
        indices = base_indices.copy()
        rng.shuffle(indices)
        print(f"training text model epoch {epoch + 1}/{args.epochs}", flush=True)
        for _, texts, y in iter_batches(train_df, maps, indices, args.batch_size):
            x = vectorizer.transform(texts)
            if first:
                classifier.partial_fit(x, y, classes=classes)
                first = False
            else:
                classifier.partial_fit(x, y)
    return vectorizer, classifier


def logits_for_frame(
    artifact: PgeLiteModel,
    df: pd.DataFrame,
    maps: dict,
    indices: np.ndarray,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    text_logits = []
    effect_logits = []
    for batch, texts, _ in iter_batches(df, maps, indices, batch_size):
        x = artifact.vectorizer.transform(texts)
        p = artifact.classifier.predict_proba(x)[:, 1]
        text_logits.append(np.array([safe_logit(v, artifact.clip_eps) for v in p]))
        examples = make_examples(batch, maps)
        effect_logits.append(np.array([artifact._effect_logit(ex) for ex in examples]))
    return np.concatenate(text_logits), np.concatenate(effect_logits)


def metric_dict(y_true: np.ndarray, p: np.ndarray) -> dict:
    out = {
        "rows": int(len(y_true)),
        "positive_rate": float(np.mean(y_true)),
        "log_loss": float(log_loss(y_true, p, labels=[0, 1])),
        "negative_log_loss": float(-log_loss(y_true, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y_true, p)),
        "accuracy_at_0_5": float(accuracy_score(y_true, p >= 0.5)),
    }
    try:
        auc = float(roc_auc_score(y_true, p))
        out["roc_auc"] = auc if math.isfinite(auc) else None
    except ValueError:
        out["roc_auc"] = None
    return out


def evaluate_split(
    artifact: PgeLiteModel,
    df: pd.DataFrame,
    maps: dict,
    val_idx: np.ndarray,
    batch_size: int,
) -> tuple[dict, float]:
    y = df.iloc[val_idx]["response"].to_numpy(dtype=np.int8)
    text_logits, effect_logits = logits_for_frame(artifact, df, maps, val_idx, batch_size)

    best = None
    for w in np.linspace(0.0, 1.0, 21):
        p = np.clip(sigmoid(w * text_logits + (1.0 - w) * effect_logits), artifact.clip_eps, 1 - artifact.clip_eps)
        score = log_loss(y, p, labels=[0, 1])
        if best is None or score < best[0]:
            best = (score, float(w))

    assert best is not None
    best_w = best[1]
    p = np.clip(sigmoid(best_w * text_logits + (1.0 - best_w) * effect_logits), artifact.clip_eps, 1 - artifact.clip_eps)
    metrics = metric_dict(y, p)
    metrics["selected_text_weight"] = best_w

    val_frame = df.iloc[val_idx].copy()
    val_frame["_pred"] = p
    per_benchmark = {}
    for bench_id, group in val_frame.groupby("benchmark_id", observed=True):
        yy = group["response"].to_numpy(dtype=np.int8)
        pp = group["_pred"].to_numpy(dtype=np.float64)
        per_benchmark[str(maps["benchmark_runtime"].get(bench_id, bench_id))] = metric_dict(yy, pp)
    metrics["per_benchmark"] = dict(sorted(per_benchmark.items()))
    return metrics, best_w


def main() -> None:
    args = parse_args()
    started = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("loading registries", flush=True)
    maps = load_registries(args.cache_dir)
    print("loading responses", flush=True)
    responses = load_responses(args.max_rows, args.seed, args.cache_dir, args.refresh_cache)
    print(f"total binary rows: {len(responses):,}", flush=True)

    train_idx, val_idx = make_split(responses, args.split, args.val_frac, args.seed)
    train_df = responses.iloc[train_idx].reset_index(drop=True)
    val_indices_in_full = val_idx
    print(f"split={args.split}: train rows={len(train_df):,}, val rows={len(val_idx):,}", flush=True)

    print("building effect model on split train", flush=True)
    effects = build_effect_model(train_df, maps)
    print("training text model on split train", flush=True)
    vectorizer, classifier = train_text_model(train_df, maps, args)
    split_artifact = PgeLiteModel(vectorizer=vectorizer, classifier=classifier, text_weight=0.5, **effects)

    print("evaluating validation split", flush=True)
    split_metrics, best_w = evaluate_split(split_artifact, responses, maps, val_indices_in_full, args.batch_size)
    print(json.dumps(split_metrics, indent=2, sort_keys=True), flush=True)

    print("training final artifact on all public rows", flush=True)
    final_effects = build_effect_model(responses, maps)
    final_vectorizer, final_classifier = train_text_model(responses, maps, args)
    final_artifact = PgeLiteModel(
        vectorizer=final_vectorizer,
        classifier=final_classifier,
        text_weight=best_w,
        **final_effects,
    )
    artifact_path = args.output_dir / "model.joblib"
    joblib.dump(final_artifact, artifact_path, compress=3)

    metrics = {
        "version": "v001_pge_lite",
        "dataset": DATASET_ID,
        "split": args.split,
        "val_frac": args.val_frac,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "n_features": args.n_features,
        "alpha": args.alpha,
        "seed": args.seed,
        "max_rows": args.max_rows or None,
        "total_rows": int(len(responses)),
        "split_train_rows": int(len(train_df)),
        "split_val_rows": int(len(val_idx)),
        "validation": split_metrics,
        "artifact_path": str(artifact_path),
        "elapsed_seconds": round(time.time() - started, 2),
    }
    metrics_path = args.output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    print(f"saved {artifact_path}", flush=True)
    print(f"saved {metrics_path}", flush=True)


if __name__ == "__main__":
    main()
