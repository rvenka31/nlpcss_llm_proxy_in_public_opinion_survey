"""
This file contains the EMD analysis logic for the metrics computation.
"""
from __future__ import annotations
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd


def emd_discrete_0_10(model_scores: np.ndarray, human_scores: np.ndarray) -> float:
    """
    1D Earth Mover Distance on discrete support 0..10.
    Equivalent to Wasserstein-1 on equally spaced integer bins.
    """
    if len(model_scores) == 0 or len(human_scores) == 0:
        return np.nan

    model_int = np.clip(np.rint(model_scores).astype(int), 0, 10)
    human_int = np.clip(np.rint(human_scores).astype(int), 0, 10)

    hist_model = np.bincount(model_int, minlength=11).astype(float)
    hist_human = np.bincount(human_int, minlength=11).astype(float)

    p = hist_model / hist_model.sum()
    q = hist_human / hist_human.sum()
    cdf_diff = np.abs(np.cumsum(p) - np.cumsum(q))
    return float(cdf_diff.sum())


def summarize_emd(score_df: pd.DataFrame, human_long: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    clean = score_df.dropna(subset=["score"]).copy()

    human_all = human_long["human_score"].dropna().to_numpy(dtype=float)
    model_all = clean["score"].to_numpy(dtype=float)
    overall_emd = emd_discrete_0_10(model_all, human_all)

    overall = pd.DataFrame([{
        "group_type": "overall",
        "group": "overall",
        "emd_wasserstein": overall_emd,
        "n_model": len(model_all),
        "n_human": len(human_all),
    }])

    by_run_rows: List[Dict[str, object]] = []
    for run_id, sub in clean.groupby("run_id"):
        emd = emd_discrete_0_10(sub["score"].to_numpy(dtype=float), human_all)
        by_run_rows.append({
            "group_type": "run",
            "group": f"run_{run_id}",
            "emd_wasserstein": emd,
            "n_model": int(len(sub)),
            "n_human": int(len(human_all)),
        })
    by_run = pd.DataFrame(by_run_rows).sort_values("group").reset_index(drop=True)

    by_question_rows: List[Dict[str, object]] = []
    human_q = {
        q: sub["human_score"].dropna().to_numpy(dtype=float)
        for q, sub in human_long.groupby("question")
    }
    for question, sub in clean.groupby("question"):
        h = human_q.get(question)
        if h is None or len(h) == 0:
            continue
        emd = emd_discrete_0_10(sub["score"].to_numpy(dtype=float), h)
        by_question_rows.append({
            "group_type": "question",
            "group": question,
            "dimension": sub["dimension"].iloc[0],
            "emd_wasserstein": emd,
            "n_model": int(len(sub)),
            "n_human": int(len(h)),
        })
    by_question = pd.DataFrame(by_question_rows).sort_values(["dimension", "group"]).reset_index(drop=True)

    return overall, by_run, by_question
