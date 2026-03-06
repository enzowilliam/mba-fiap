"""Loader utilities for knowledge base JSON files."""

import json
from pathlib import Path
from typing import Any


def _load_json_file(filename: str) -> dict[str, Any]:
    """Load a JSON file from the knowledge directory.

    Args:
        filename: Name of the JSON file to load.

    Returns:
        Parsed JSON content as dictionary.
    """
    knowledge_dir = Path(__file__).parent
    file_path = knowledge_dir / filename

    if not file_path.exists():
        raise FileNotFoundError(f"Knowledge file not found: {file_path}")

    with open(file_path, encoding="utf-8") as f:
        return json.load(f)


def load_threats() -> dict[str, Any]:
    """Load the threats knowledge base.

    Returns:
        Dictionary containing STRIDE threat mappings.
    """
    return _load_json_file("threats.json")


def load_countermeasures() -> dict[str, Any]:
    """Load the countermeasures knowledge base.

    Returns:
        Dictionary containing countermeasures for each threat.
    """
    return _load_json_file("countermeasures.json")
