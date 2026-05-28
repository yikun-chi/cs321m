from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from .config import ModelSpec


@dataclass
class UsageRecord:
    provider: str
    model_id: str
    model_name: str
    task: str
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    actual_cost_usd: float | None = None
    request_id: str | None = None
    timestamp_utc: str = ""


def estimate_cost(model: ModelSpec, input_tokens: int, output_tokens: int, batch: bool = False) -> float:
    multiplier = model.batch_discount if batch else 1.0
    return multiplier * (
        input_tokens * model.input_price_per_million + output_tokens * model.output_price_per_million
    ) / 1_000_000


def make_usage_record(
    model: ModelSpec,
    task: str,
    input_tokens: int,
    output_tokens: int,
    batch: bool = False,
    request_id: str | None = None,
    actual_cost_usd: float | None = None,
) -> UsageRecord:
    return UsageRecord(
        provider=model.provider,
        model_id=model.id,
        model_name=model.model_name,
        task=task,
        input_tokens=int(input_tokens),
        output_tokens=int(output_tokens),
        estimated_cost_usd=estimate_cost(model, input_tokens, output_tokens, batch=batch),
        actual_cost_usd=actual_cost_usd,
        request_id=request_id,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
    )


def append_usage(path: Path, record: UsageRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(record).keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(asdict(record))


def provider_usage_totals(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}
    totals: dict[str, float] = {}
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            provider = row.get("provider", "")
            if not provider:
                continue
            actual = row.get("actual_cost_usd")
            estimated = row.get("estimated_cost_usd")
            value = actual if actual not in (None, "") else estimated
            try:
                cost = float(value or 0.0)
            except ValueError:
                cost = 0.0
            totals[provider] = totals.get(provider, 0.0) + cost
    return totals
