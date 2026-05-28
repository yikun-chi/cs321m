from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_rbq_items(path: Path) -> list[dict[str, Any]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [item for item in data["items"] if item.get("primary", True)]


def rbq_items_for_prompt(path: Path) -> str:
    items = load_rbq_items(path)
    return "\n".join(f'{item["id"]}. {item["text"]}' for item in items)


def load_situations(path: Path) -> list[dict[str, Any]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data["situations"]
