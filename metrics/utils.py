
"""
This file contains utility functions for the metrics computation.
"""
from __future__ import annotations
from pathlib import Path
from typing import List, Tuple


def discover_latest_model_jsonls(data_dir: Path) -> List[Tuple[str, Path]]:
    """Find latest completions_*.jsonl inside each model folder under data_dir."""
    pairs: List[Tuple[str, Path]] = []
    if not data_dir.exists():
        return pairs

    for subdir in sorted([p for p in data_dir.iterdir() if p.is_dir()]):
        candidates = sorted(subdir.glob("completions_*.jsonl"))
        if not candidates:
            continue
        pairs.append((subdir.name, candidates[-1]))
    return pairs
