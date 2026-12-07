from pydantic import ValidationError
from typing import Any
import sys
import json
from .models import FunctionDefinition, Prompt, OutputCall
from pathlib import Path


def read_json_file(path: str) -> list[Any]:
    """Open json file and use try except block
    to read and check if its valid"""
    try:
        with open(path, encoding="utf-8") as f:
            dados: list[Any] = json.load(f)
    except FileNotFoundError:
        sys.exit(f"Input file not found: {path}")
    except json.JSONDecodeError:
        sys.exit(f"Invalid JSON in {path}")
    return dados


def load_functions(path: str) -> list[FunctionDefinition]:
    """Validate JSON file
    and all the functions"""
    raw = read_json_file(path)
    if not isinstance(raw, list):
        sys.exit(f"Expected a JSON array in {path}")
    try:
        functions = [FunctionDefinition.model_validate(item) for item in raw]
    except ValidationError as e:
        sys.exit(f"Wrong type: {e}")
    return functions


def load_prompts(path: str) -> list[Prompt]:
    """Load and validate the prompts file into a list of prompts"""
    raw = read_json_file(path)
    if not isinstance(raw, list):
        sys.exit(f"Expected a JSON array in {path}")
    try:
        prompts = [Prompt.model_validate(item) for item in raw]
    except ValidationError as e:
        sys.exit(f"Wrong type: {e}")
    return prompts


def write_output(path: str, calls: list[OutputCall]) -> None:
    """Write output
    model_dump turns model to a plain dict"""
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump([c.model_dump() for c in calls], f, indent=2)
    except OSError as e:
        sys.exit(f"Could not write output to {path}: {e}")
