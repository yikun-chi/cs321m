from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .io import project_root


@dataclass(frozen=True)
class ModelSpec:
    id: str
    provider: str
    model_name: str
    model_role: str
    input_price_per_million: float
    output_price_per_million: float
    batch_discount: float = 1.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelSpec":
        return cls(
            id=data["id"],
            provider=data["provider"],
            model_name=data["model_name"],
            model_role=data.get("model_role", ""),
            input_price_per_million=float(data.get("input_price_per_million", 0.0)),
            output_price_per_million=float(data.get("output_price_per_million", 0.0)),
            batch_discount=float(data.get("batch_discount", 1.0)),
        )


def load_config(path: Path | None = None) -> dict[str, Any]:
    cfg_path = path or project_root() / "config" / "benchmark.yaml"
    with cfg_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def all_model_specs(config: dict[str, Any]) -> dict[str, ModelSpec]:
    specs: dict[str, ModelSpec] = {}
    for section in ("generators", "judges", "backup_local"):
        for item in config["models"].get(section, []):
            spec = ModelSpec.from_dict(item)
            specs[spec.id] = spec
    return specs


def generator_specs(config: dict[str, Any]) -> list[ModelSpec]:
    return [ModelSpec.from_dict(item) for item in config["models"]["generators"]]


def judge_specs(config: dict[str, Any]) -> list[ModelSpec]:
    return [ModelSpec.from_dict(item) for item in config["models"]["judges"]]


def load_environment(path: Path | None = None) -> dict[str, str]:
    """Load local secrets without printing them.

    Supports KEY=value and export KEY=value lines. Process environment values win
    over file values so CI or VM setup can override environment.txt.
    """

    env: dict[str, str] = {}
    env_path = path or project_root() / "environment.txt"
    if env_path.exists():
        pattern = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)\s*$")
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            match = pattern.match(line)
            if not match:
                continue
            key, value = match.groups()
            env[key] = value.strip().strip('"').strip("'")
    for key, value in os.environ.items():
        if value:
            env[key] = value
    return env


def resolved_path(config: dict[str, Any], key: str) -> Path:
    return project_root() / config["paths"][key]


def ensure_directories(config: dict[str, Any]) -> None:
    for key in ("personas", "manifests", "transcripts", "judgments", "rbq_scores", "results", "reports", "logs"):
        resolved_path(config, key).mkdir(parents=True, exist_ok=True)
