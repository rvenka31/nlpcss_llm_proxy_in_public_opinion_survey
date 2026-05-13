"""
This file contains the data loading and parsing functions for the metrics computation.
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .settings import DEMO_COLS, QUESTION_PREFIXES
from .hedge import HedgeMatcher


# Maps state name (str) → Census region
STATE_REGION: dict[str, str] = {
    # Northeast
    "Connecticut": "Northeast", "Maine": "Northeast", "Massachusetts": "Northeast",
    "New Hampshire": "Northeast", "Rhode Island": "Northeast", "Vermont": "Northeast",
    "New Jersey": "Northeast", "New York": "Northeast", "Pennsylvania": "Northeast",
    # Midwest
    "Illinois": "Midwest", "Indiana": "Midwest", "Michigan": "Midwest",
    "Ohio": "Midwest", "Wisconsin": "Midwest",
    "Iowa": "Midwest", "Kansas": "Midwest", "Minnesota": "Midwest",
    "Missouri": "Midwest", "Nebraska": "Midwest", "North Dakota": "Midwest", "South Dakota": "Midwest",
    # South
    "Delaware": "South", "District of Columbia": "South", "Washington, D.C.": "South", "Florida": "South",
    "Georgia": "South", "Maryland": "South", "North Carolina": "South",
    "South Carolina": "South", "Virginia": "South", "West Virginia": "South",
    "Alabama": "South", "Kentucky": "South", "Mississippi": "South", "Tennessee": "South",
    "Arkansas": "South", "Louisiana": "South", "Oklahoma": "South", "Texas": "South",
    # West
    "Arizona": "West", "Colorado": "West", "Idaho": "West", "Montana": "West",
    "Nevada": "West", "New Mexico": "West", "Utah": "West", "Wyoming": "West",
    "Alaska": "West", "California": "West", "Hawaii": "West", "Oregon": "West", "Washington": "West",
}

def categorize_state_region(state):
    if pd.isna(state):
        return pd.NA
    try:
        return STATE_REGION.get(str(state).strip(), pd.NA)
    except (ValueError, TypeError):
        return pd.NA


def categorize_age(age):
    """
    Convert continuous age to categorical age groups.

    Age groups:
    - 18-29
    - 30-44
    - 45-64
    - 65+
    """
    if pd.isna(age):
        return pd.NA
    if age < 30:
        return "18-29"
    elif age < 45:
        return "30-44"
    elif age < 65:
        return "45-64"
    else:
        return "65+"


def load_human_long(human_csv: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load human data and return:
    - human_long: row_idx/question/score/dimension
    - human_demo: row_idx + demographics
    - human_question_wide: row_idx + question columns
    """
    human_df = pd.read_csv(human_csv)
    human_df = human_df.copy()
    human_df.insert(0, "row_idx", np.arange(len(human_df), dtype=int))

    # Categorize age into groups (since DEMO_COLS uses age_group instead of age)
    if "age" in human_df.columns:
        human_df["age_group"] = human_df["age"].apply(categorize_age)

    # Derive Census region from state name
    if "state" in human_df.columns:
        human_df["region"] = human_df["state"].apply(categorize_state_region)

    missing_demo = [c for c in DEMO_COLS if c not in human_df.columns]
    if missing_demo:
        raise ValueError(f"Missing demographic columns in human CSV: {missing_demo}")

    question_cols = [
        c for c in human_df.columns
        if c.startswith(QUESTION_PREFIXES) and not c.endswith("_q")
    ]
    if not question_cols:
        raise ValueError("No question columns found in human CSV.")

    human_question_wide = human_df[["row_idx", *question_cols]].copy()

    human_long = human_df.melt(
        id_vars=["row_idx"],
        value_vars=question_cols,
        var_name="question",
        value_name="human_score",
    )
    human_long["human_score"] = pd.to_numeric(human_long["human_score"], errors="coerce")
    human_long = human_long.dropna(subset=["human_score"]).copy()
    human_long["dimension"] = human_long["question"].str.split("_", n=1).str[0]

    human_demo = human_df[["row_idx", *DEMO_COLS]].copy()
    return human_long, human_demo, human_question_wide


def _safe_score(value: object) -> float:
    try:
        v = float(value)
    except Exception:
        return np.nan
    if not np.isfinite(v):
        return np.nan
    if v < 0 or v > 10:
        return np.nan
    return v


def iter_prompt_records(
    jsonl_path: Path,
    prompt_type: str,
    hedge_matcher: HedgeMatcher,
    max_rows: Optional[int] = None,
    skip_hedging: bool = False,
) -> pd.DataFrame:
    """
    Parse one prompt_type from model JSONL.

    Returns:
    - run_df with columns: row_idx, question, dimension, run_id, score, has_hedge, hedge_matches, total_tokens
    """
    records: List[Dict[str, object]] = []

    with jsonl_path.open("r", encoding="utf-8") as f:
        for row_num, line in enumerate(f):
            if max_rows is not None and row_num >= max_rows:
                break

            if not line.strip():
                continue
            rec = json.loads(line)

            row_idx = rec.get("row_idx")
            try:
                row_idx_int = int(row_idx)
            except Exception:
                continue

            columns = rec.get("columns") or {}
            if not isinstance(columns, dict):
                continue

            for q_key, q_obj in columns.items():
                if not isinstance(q_obj, dict):
                    continue
                if not q_key.endswith("_q"):
                    continue

                question = q_key[:-2]
                if not question.startswith(QUESTION_PREFIXES):
                    continue

                dimension = question.split("_", 1)[0]

                prompt_obj = q_obj.get(prompt_type) or {}
                runs = prompt_obj.get("runs") or []
                if not isinstance(runs, list):
                    continue

                for idx, run_obj in enumerate(runs, start=1):
                    if not isinstance(run_obj, dict):
                        continue
                    parsed = run_obj.get("parsed") or {}
                    if not isinstance(parsed, dict):
                        parsed = {}

                    score = _safe_score(parsed.get("final_choice"))
                    reasoning = parsed.get("reasoning")

                    records.append({
                        "row_idx": row_idx_int, "question": question, "dimension": dimension,
                        "run_id": idx, "score": score,
                        "has_hedge": False, "hedge_matches": 0, "total_tokens": 0,
                        "matched_hedge_original": "", "matched_hedge_lemmatized": "",
                        "_reasoning": reasoning,
                    })

    # Batch hedge analysis across all records in one nlp.pipe() call
    if not skip_hedging and records:
        batch_results = hedge_matcher.analyze_batch([r.pop("_reasoning") for r in records])
        for rec, (has_hedge, hedge_matches, total_tokens, matched_tokens) in zip(records, batch_results):
            rec["has_hedge"] = has_hedge
            rec["hedge_matches"] = hedge_matches
            rec["total_tokens"] = total_tokens
            if matched_tokens:
                rec["matched_hedge_original"] = "|".join([orig for orig, _ in matched_tokens])
                rec["matched_hedge_lemmatized"] = "|".join([lemma for _, lemma in matched_tokens])
    else:
        for rec in records:
            rec.pop("_reasoning", None)

    df = pd.DataFrame(records)
    return df
