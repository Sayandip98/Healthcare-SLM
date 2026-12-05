"""Configuration loading helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file relative to the project root if not absolute."""
    file_path = Path(path)
    if not file_path.is_absolute():
        file_path = PROJECT_ROOT / file_path
    with file_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def load_all_configs(root_config: str | Path = "config.yaml") -> dict[str, Any]:
    """Load root config and all referenced sub-configs."""
    cfg = load_yaml(root_config)
    sub = {}
    for key, rel_path in cfg.get("configs", {}).items():
        sub[key] = load_yaml(rel_path)
    cfg["subconfigs"] = sub
    return cfg
