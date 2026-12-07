"""Load config.yaml and resolve its paths against the project root.

    from src.config import CFG, path
    CFG["data"]["development_vintages"]   -> [2005, ..., 2010]
    path("raw_freddie")                    -> absolute Path to the Freddie Mac folder
"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

with open(ROOT / "config.yaml", encoding="utf-8") as fh:
    CFG = yaml.safe_load(fh)


def path(key: str) -> Path:
    return ROOT / CFG["paths"][key]
