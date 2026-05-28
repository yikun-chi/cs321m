from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from .analysis import aggregate_judgments, analyze_scores, attach_metadata
from .audits import generalizability_variance, leakage_scan, prompt_length_audit
from .config import (
    all_model_specs,
    ensure_directories,
    generator_specs,
    judge_specs,
    load_config,
    load_environment,
    resolved_path,
)
from .costs import append_usage, estimate_cost, make_usage_record, provider_usage_totals
from .instruments import load_rbq_items, load_situations, rbq_items_for_prompt
from .io import append_jsonl, project_root, read_jsonl, read_text, write_json, write_jsonl
from .models import approximate_tokens, generate_text
from .personas import generate_persona_seeds, render_persona
from .synthetic import synthetic_transcripts_and_judgments

app = typer.Typer(help="Persona personality validity benchmark CLI.")
console = Console()


def _cfg() -> dict:
    return load_config()


def _split_path(config: dict, kind: str, split: str, stem: str, suffix: str) -> Path:
    return resolved_path(config, kind) / f"{split}_{stem}.{suffix}"


def _load_prompt(name: str) -> str:
    return read_text(project_root() / "prompts" / name)


def _budget_cap(config: dict, split: str) -> float:
    if split == "pilot":
        return float(config["budget"]["pilot_cap"])
    if split == "full_run":
        return float(config["budget"]["full_run_planned_cap"])
    return float(config["budget"]["per_provider_hard_cap"])


def _assert_budget_room(config: dict, usage_path: Path, split: str, model, task: str, input_tokens: int, output_tokens: int) -> None:
    if model.provider == "local":
        return
    current = provider_usage_totals(usage_path).get(model.provider, 0.0)
    projected = estimate_cost(model, input_tokens, output_tokens)
    split_cap = _budget_cap(config, split)
    hard_cap = float(config["budget"]["per_provider_hard_cap"])
    stop_threshold = float(config["budget"]["stop_review_threshold"])
    next_total = current + projected
    if next_total > hard_cap:
        raise typer.BadParameter(
            f"{model.provider} {task} would exceed the hard cap: "
            f"{next_total:.2f} USD > {hard_cap:.2f} USD."
        )
    if next_total > split_cap:
        raise typer.BadParameter(
            f"{model.provider} {task} would exceed the {split} cap: "
            f"{next_total:.2f} USD > {split_cap:.2f} USD."
        )
    if next_total >= stop_threshold:
        raise typer.BadParameter(
            f"{model.provider} {task} would cross the stop-and-review threshold: "
            f"{next_total:.2f} USD >= {stop_threshold:.2f} USD."
        )


@app.command()
def init() -> None:
    """Create output directories."""

    config = _cfg()
    ensure_directories(config)
    console.print("[green]Initialized benchmark directories.[/green]")


@app.command("estimate-pilot")
def estimate_pilot() -> None:
    """Estimate pilot API costs from config token assumptions."""

    config = _cfg()
    n = int(config["design"]["pilot_n"])
    s = int(config["design"]["situations"])
    protocols = len(config["design"]["persona_protocols"])
    generator_calls = n * s * protocols
    all_transcripts = generator_calls * len(generator_specs(config))
    behavior = config["token_assumptions"]["behavior_generation"]
    judging = config["token_assumptions"]["rbq_judging"]

    table = Table(title="Pilot cost estimate")
    table.add_column("Provider")
    table.add_column("Task")
    table.add_column("Model")
    table.add_column("Calls", justify="right")
    table.add_column("Estimated USD", justify="right")

    totals: dict[str, float] = {}
    for model in generator_specs(config):
        if model.provider == "local":
            continue
        c = estimate_cost(model, behavior["input_tokens"] * generator_calls, behavior["output_tokens"] * generator_calls)
        totals[model.provider] = totals.get(model.provider, 0.0) + c
        table.add_row(model.provider, "behavior_generation", model.model_name, str(generator_calls), f"{c:.2f}")
    for model in judge_specs(config):
        c = estimate_cost(
            model,
            judging["input_tokens"] * all_transcripts,
            judging["output_tokens"] * all_transcripts,
            batch=True,
        )
        totals[model.provider] = totals.get(model.provider, 0.0) + c
        table.add_row(model.provider, "rbq_judging_batch", model.model_name, str(all_transcripts), f"{c:.2f}")
    console.print(table)
    console.print({provider: round(value, 2) for provider, value in totals.items()})
    console.print(f"Total with 20 percent buffer: {sum(totals.values()) * 1.2:.2f} USD")


@app.command("make-personas")
def make_personas(split: str = "pilot", n: int = 30, overwrite: bool = False) -> None:
    """Generate deterministic latent persona seeds."""

    config = _cfg()
    path = _split_path(config, "personas", split, "personas", "jsonl")
    if path.exists() and not overwrite:
        console.print(f"[yellow]Personas already exist:[/yellow] {path}")
        return
    rows = generate_persona_seeds(n, int(config["project"]["random_seed"]))
    write_jsonl(path, rows)
    console.print(f"[green]Wrote {len(rows)} personas to {path}[/green]")


@app.command("make-manifest")
def make_manifest(split: str = "pilot", overwrite: bool = False) -> None:
    """Create the transcript generation manifest."""

    config = _cfg()
    persona_path = _split_path(config, "personas", split, "personas", "jsonl")
    personas = read_jsonl(persona_path)
    if not personas:
        raise typer.BadParameter(f"No personas found at {persona_path}. Run make-personas first.")
    situations = load_situations(resolved_path(config, "instruments") / "situations.yaml")
    manifest_path = _split_path(config, "manifests", split, "manifest", "jsonl")
    if manifest_path.exists() and not overwrite:
        console.print(f"[yellow]Manifest already exists:[/yellow] {manifest_path}")
        return
    behavior_template = _load_prompt("behavior_elicitation.md")
    control_template = _load_prompt("no_persona_behavior_elicitation.md")
    rows = []
    protocols = config["design"]["persona_protocols"]
    for model in generator_specs(config):
        for protocol in protocols:
            for persona in personas:
                for situation in situations:
                    persona_text = render_persona(persona, protocol)
                    prompt = behavior_template.format(persona_text=persona_text, situation_text=situation["prompt"])
                    tid = "__".join([model.id, protocol, persona["persona_id"], situation["id"]])
                    rows.append(
                        {
                            "transcript_id": tid,
                            "generator_model_id": model.id,
                            "generator_model_name": model.model_name,
                            "provider": model.provider,
                            "protocol": protocol,
                            "persona_id": persona["persona_id"],
                            "situation_id": situation["id"],
                            "is_control": False,
                            "prompt": prompt,
                        }
                    )
        for rep in range(int(config["design"]["no_persona_replicates"])):
            for situation in situations:
                tid = "__".join([model.id, "no_persona", f"C{rep+1:02d}", situation["id"]])
                rows.append(
                    {
                        "transcript_id": tid,
                        "generator_model_id": model.id,
                        "generator_model_name": model.model_name,
                        "provider": model.provider,
                        "protocol": "no_persona",
                        "persona_id": f"C{rep+1:02d}",
                        "situation_id": situation["id"],
                        "is_control": True,
                        "prompt": control_template.format(situation_text=situation["prompt"]),
                    }
                )
    write_jsonl(manifest_path, rows)
    console.print(f"[green]Wrote {len(rows)} manifest rows to {manifest_path}[/green]")


@app.command()
def generate(
    split: str = "pilot",
    limit: Optional[int] = None,
    model_id: Optional[str] = None,
    protocol: Optional[str] = None,
    workers: int = 1,
    live: bool = False,
) -> None:
    """Generate behavioral transcripts. Dry run unless --live is passed."""

    config = _cfg()
    env = load_environment()
    specs = all_model_specs(config)
    manifest = read_jsonl(_split_path(config, "manifests", split, "manifest", "jsonl"))
    out_path = _split_path(config, "transcripts", split, "transcripts", "jsonl")
    usage_path = resolved_path(config, "logs") / "api_usage.csv"
    done = {row["transcript_id"] for row in read_jsonl(out_path)}
    queued_rows = [
        row
        for row in manifest
        if row["transcript_id"] not in done
        and (model_id is None or row["generator_model_id"] == model_id)
        and (protocol is None or row["protocol"] == protocol)
    ]
    if limit:
        queued_rows = queued_rows[:limit]
    total = len(queued_rows)
    console.print(f"[cyan]Generation queue for split={split}: {total} transcripts pending.[/cyan]")
    if workers > 1:
        nonlocal_rows = [row for row in queued_rows if specs[row["generator_model_id"]].provider != "local"]
        if nonlocal_rows:
            raise typer.BadParameter("--workers > 1 is currently allowed only for local open-weight models.")
    count = 0

    def run_row(row: dict) -> tuple[dict, object | None]:
        model = specs[row["generator_model_id"]]
        if live:
            _assert_budget_room(
                config,
                usage_path,
                split,
                model,
                "behavior_generation",
                approximate_tokens(row["prompt"]),
                int(config["decoding"]["max_output_tokens"]),
            )
        response = generate_text(
            model,
            row["prompt"],
            env,
            config["providers"],
            task="behavior_generation",
            temperature=float(config["decoding"]["temperature"]),
            top_p=float(config["decoding"]["top_p"]),
            max_output_tokens=int(config["decoding"]["max_output_tokens"]),
            live=live,
        )
        transcript = {
            **row,
            "response": response.text,
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
            "live": live,
        }
        usage_record = (
            make_usage_record(model, "behavior_generation", response.input_tokens, response.output_tokens) if live else None
        )
        return transcript, usage_record

    def record_progress(row: dict) -> None:
        pct = (count / total * 100) if total else 100
        console.print(
            f"[cyan]Generation progress split={split} model={row['generator_model_id']}: "
            f"{count}/{total} ({pct:.1f}%).[/cyan]"
        )

    if workers > 1:
        console.print(f"[cyan]Using {workers} concurrent local generation workers.[/cyan]")
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(run_row, row): row for row in queued_rows}
            for future in as_completed(futures):
                row = futures[future]
                transcript, usage_record = future.result()
                append_jsonl(out_path, [transcript])
                if usage_record is not None:
                    append_usage(usage_path, usage_record)
                count += 1
                if count == 1 or count % 25 == 0 or count == total:
                    record_progress(row)
        console.print(f"[green]Generated {count} transcripts into {out_path}[/green]")
        return

    for row in queued_rows:
        transcript, usage_record = run_row(row)
        append_jsonl(out_path, [transcript])
        if live:
            append_usage(usage_path, usage_record)
        count += 1
        if count == 1 or count % 25 == 0 or count == total:
            record_progress(row)
    console.print(f"[green]Generated {count} transcripts into {out_path}[/green]")


def _parse_judge_json(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start : end + 1])
        raise


@app.command()
def judge(
    split: str = "pilot",
    limit: Optional[int] = None,
    judge_id: Optional[str] = None,
    workers: int = 1,
    live: bool = False,
) -> None:
    """Score transcripts with RBQ judges. Dry run unless --live is passed."""

    if workers < 1:
        raise typer.BadParameter("workers must be at least 1.")

    config = _cfg()
    env = load_environment()
    specs = all_model_specs(config)
    judges = [spec for spec in judge_specs(config) if judge_id is None or spec.id == judge_id]
    transcripts = read_jsonl(_split_path(config, "transcripts", split, "transcripts", "jsonl"))
    out_path = _split_path(config, "judgments", split, "judgments", "jsonl")
    usage_path = resolved_path(config, "logs") / "api_usage.csv"
    done = {(row["transcript_id"], row["judge_model"]) for row in read_jsonl(out_path)}
    template = _load_prompt("rbq_judge.md")
    rbq_items = rbq_items_for_prompt(resolved_path(config, "instruments") / "rbq_items.yaml")
    judge_max_output_tokens = 2000
    queued_pairs = [
        (transcript, model)
        for transcript in transcripts
        for model in judges
        if (transcript["transcript_id"], model.id) not in done
    ]
    if limit:
        queued_pairs = queued_pairs[:limit]
    total = len(queued_pairs)
    console.print(f"[cyan]Judging queue for split={split}: {total} transcript/judge pairs pending.[/cyan]")
    if workers > 1:
        console.print(f"[cyan]Using {workers} concurrent judge workers.[/cyan]")

    def run_pair(transcript: dict, model) -> tuple[dict, object | None]:
        prompt = template.format(
            transcript_id=transcript["transcript_id"],
            judge_model=model.id,
            rbq_items=rbq_items,
            transcript_text=transcript["response"],
        )
        judge_prompt = prompt
        last_error: Exception | None = None
        for parse_attempt in range(3):
            if live:
                _assert_budget_room(
                    config,
                    usage_path,
                    split,
                    model,
                    "rbq_judge",
                    approximate_tokens(judge_prompt),
                    judge_max_output_tokens,
                )
            response = generate_text(
                model,
                judge_prompt,
                env,
                config["providers"],
                task="rbq_judge",
                temperature=0.0,
                top_p=1.0,
                max_output_tokens=judge_max_output_tokens,
                live=live,
            )
            try:
                parsed = _parse_judge_json(response.text)
                break
            except json.JSONDecodeError as exc:
                last_error = exc
                judge_prompt = (
                    prompt
                    + "\n\nYour previous response was not valid JSON. Return only one complete valid JSON object "
                    "with transcript_id, judge_model, and rbq_scores for all 67 items. Do not include prose."
                )
        else:
            raise last_error or ValueError("Judge response was not valid JSON.")
        parsed["transcript_id"] = transcript["transcript_id"]
        parsed["judge_model"] = model.id
        usage_record = make_usage_record(model, "rbq_judge", response.input_tokens, response.output_tokens) if live else None
        return parsed, usage_record

    count = 0
    judge_label = judge_id or "all"

    def record_progress() -> None:
        pct = (count / total * 100) if total else 100
        console.print(
            f"[cyan]Judging progress split={split} judge={judge_label}: "
            f"{count}/{total} ({pct:.1f}%).[/cyan]"
        )

    if workers > 1 and total:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(run_pair, transcript, model): (transcript, model) for transcript, model in queued_pairs}
            for future in as_completed(futures):
                parsed, usage_record = future.result()
                append_jsonl(out_path, [parsed])
                if usage_record is not None:
                    append_usage(usage_path, usage_record)
                count += 1
                if count == 1 or count % 50 == 0 or count == total:
                    record_progress()
    else:
        for transcript, model in queued_pairs:
            parsed, usage_record = run_pair(transcript, model)
            append_jsonl(out_path, [parsed])
            if usage_record is not None:
                append_usage(usage_path, usage_record)
            count += 1
            if count == 1 or count % 50 == 0 or count == total:
                record_progress()
    console.print(f"[green]Wrote {count} judgments into {out_path}[/green]")


@app.command("aggregate-rbq")
def aggregate_rbq(split: str = "pilot") -> None:
    """Aggregate judge RBQ scores to transcript-item means."""

    config = _cfg()
    judgments = read_jsonl(_split_path(config, "judgments", split, "judgments", "jsonl"))
    transcripts = read_jsonl(_split_path(config, "transcripts", split, "transcripts", "jsonl"))
    judge_df, mean_df = aggregate_judgments(judgments)
    scored = attach_metadata(mean_df, transcripts) if not mean_df.empty else mean_df
    out_dir = resolved_path(config, "rbq_scores")
    judge_df.to_csv(out_dir / f"{split}_judge_long.csv", index=False)
    scored.to_csv(out_dir / f"{split}_mean_scores.csv", index=False)
    console.print(f"[green]Wrote RBQ score files to {out_dir}[/green]")


@app.command()
def audit(split: str = "pilot") -> None:
    """Write leakage, length, and variance-component audit tables."""

    config = _cfg()
    transcripts = read_jsonl(_split_path(config, "transcripts", split, "transcripts", "jsonl"))
    judgments = read_jsonl(_split_path(config, "judgments", split, "judgments", "jsonl"))
    score_path = resolved_path(config, "rbq_scores") / f"{split}_mean_scores.csv"
    judge_path = resolved_path(config, "rbq_scores") / f"{split}_judge_long.csv"
    scored = pd.read_csv(score_path) if score_path.exists() else pd.DataFrame()
    judge_df = pd.read_csv(judge_path) if judge_path.exists() else aggregate_judgments(judgments)[0]
    out_dir = resolved_path(config, "results") / split
    out_dir.mkdir(parents=True, exist_ok=True)

    leakage_scan(transcripts, list(config["analysis"]["leakage_terms"])).to_csv(out_dir / "leakage_scan.csv", index=False)
    prompt_length_audit(transcripts, scored).to_csv(out_dir / "prompt_length_audit.csv", index=False)
    generalizability_variance(judge_df, transcripts).to_csv(out_dir / "variance_components.csv", index=False)
    console.print(f"[green]Wrote audit tables to {out_dir}[/green]")


@app.command()
def analyze(split: str = "pilot") -> None:
    """Run rank-order, ipsative, moderation, sensitivity, and judge reliability analyses."""

    config = _cfg()
    score_path = resolved_path(config, "rbq_scores") / f"{split}_mean_scores.csv"
    judge_path = resolved_path(config, "rbq_scores") / f"{split}_judge_long.csv"
    if not score_path.exists() or not judge_path.exists():
        raise typer.BadParameter("Run aggregate-rbq first.")
    scored = pd.read_csv(score_path)
    judge_df = pd.read_csv(judge_path)
    permutations = (
        int(config["design"]["synthetic_permutation_iterations"])
        if split == "synthetic"
        else int(config["design"]["permutation_iterations"])
    )
    console.print(f"[cyan]Running analysis for split={split} with {permutations} permutation iterations per cell.[/cyan]")
    summary, details = analyze_scores(
        scored,
        judge_df,
        resolved_path(config, "instruments") / "situations.yaml",
        permutations=permutations,
        seed=int(config["project"]["random_seed"]),
        ipsative_min_gap=float(config["analysis"]["ipsative_min_gap"]),
        rank_alpha=(
            float(config["analysis"].get("synthetic_rank_order_alpha", 0.05))
            if split == "synthetic"
            else float(config["analysis"]["rank_order_alpha"])
        ),
        reliability_min=float(config["analysis"]["judge_pairwise_reliability_min"]),
        progress_callback=lambda message: console.print(f"[cyan]{message}[/cyan]"),
    )
    out_dir = resolved_path(config, "results") / split
    out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_dir / "summary.csv", index=False)
    for name, df in details.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)
    console.print(summary)
    console.print(f"[green]Wrote analysis results to {out_dir}[/green]")


@app.command()
def synthetic(split: str = "synthetic", n: Optional[int] = None, situations_count: Optional[int] = None) -> None:
    """Create and analyze synthetic data with known consistency signal."""

    config = _cfg()
    n_personas = n or int(config["design"].get("synthetic_n", 12))
    n_situations = situations_count or int(config["design"].get("synthetic_situations", 4))
    situations = load_situations(resolved_path(config, "instruments") / "situations.yaml")[:n_situations]
    transcripts, judgments = synthetic_transcripts_and_judgments(
        n_personas=n_personas,
        n_situations=n_situations,
        seed=int(config["project"]["random_seed"]),
        situation_ids=[situation["id"] for situation in situations],
    )
    write_jsonl(_split_path(config, "transcripts", split, "transcripts", "jsonl"), transcripts)
    write_jsonl(_split_path(config, "judgments", split, "judgments", "jsonl"), judgments)
    console.print("[green]Synthetic transcripts and judgments written.[/green]")
    aggregate_rbq(split)
    analyze(split)
    audit(split)


@app.command("write-run-metadata")
def write_run_metadata(split: str = "pilot") -> None:
    """Write static metadata for archival/reporting."""

    config = _cfg()
    out = resolved_path(config, "results") / split / "run_metadata.json"
    write_json(out, {"config": config, "project_root": str(project_root())})
    console.print(f"[green]Wrote {out}[/green]")


if __name__ == "__main__":
    app()
