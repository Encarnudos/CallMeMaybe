from pydantic import ValidationError
from typing import Any
import sys
import json
from .models import FunctionDefinition, Prompt, OutputCall
from pathlib import Path


def reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject JSON objects with duplicate keys (json.load drops them)."""
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate key in JSON object")
    return dict(pairs)


def read_json_file(path: str) -> list[Any]:
    """Open a JSON file and read it, failing gracefully on bad input."""
    try:
        with open(path, encoding="utf-8") as f:
            dados: list[Any] = json.load(
                f, object_pairs_hook=reject_duplicate_keys
            )
    except FileNotFoundError:
        sys.exit(f"Input file not found: {path}")
    except json.JSONDecodeError:
        sys.exit(f"Invalid JSON in {path}")
    except ValueError as e:
        sys.exit(f"Invalid JSON in {path}: {e}")
    return dados


def load_functions(path: str) -> list[FunctionDefinition]:
    """Validate the JSON file and all the functions."""
    raw = read_json_file(path)
    if not isinstance(raw, list):
        sys.exit(f"Expected a JSON array in {path}")
    try:
        functions = [FunctionDefinition.model_validate(item) for item in raw]
    except ValidationError as e:
        sys.exit(f"Wrong type: {e}")
    return functions


def load_prompts(path: str) -> list[Prompt]:
    """Load and validate the prompts file into a list of prompts."""
    raw = read_json_file(path)
    if not isinstance(raw, list):
        sys.exit(f"Expected a JSON array in {path}")
    try:
        prompts = [Prompt.model_validate(item) for item in raw]
    except ValidationError as e:
        sys.exit(f"Wrong type: {e}")
    return prompts


def write_output(path: str, calls: list[OutputCall]) -> None:
    """Write output. model_dump turns each model into a plain dict."""
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump([c.model_dump() for c in calls], f, indent=2)
    except OSError as e:
        sys.exit(f"Could not write output to {path}: {e}")
