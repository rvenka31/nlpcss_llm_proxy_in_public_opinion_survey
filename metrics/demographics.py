"""
This file contains the demographic analysis logic for the metrics computation.
"""
from __future__ import annotations
from typing import Tuple
import numpy as np
import pandas as pd

from .emd import emd_discrete_0_10
from .settings import DEMO_COLS


def analyze_target_level(run_df: pd.DataFrame, human_demo: pd.DataFrame, human_long: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate to target level (row_idx + question).
    Compute within-run variance, hedging stats, error metrics, and per-target EMD.
    Merge with demographics and human scores.
    """
    # Filter for variance calc (needs valid scores)
    valid_scores = run_df.dropna(subset=["score"])
    
    # Variance per target
    var_agg = valid_scores.groupby(["row_idx", "question", "dimension"])["score"].agg(
        within_run_variance=lambda x: x.var(ddof=1) if len(x) > 1 else np.nan,
        mean_score="mean",
        n_valid_runs="count",
        score_list=list
    ).reset_index()

    # Hedging per target (uses all runs with reasoning, even if score is NaN)
    hedge_agg = run_df.groupby(["row_idx", "question"]) .agg(
        n_runs=("has_hedge", "count"),
        n_hedge_runs=("has_hedge", "sum"),
        sum_hedge_matches=("hedge_matches", "sum"),
        avg_hedge_matches=("hedge_matches", "mean"),
        avg_tokens=("total_tokens", "mean"),
        sum_tokens=("total_tokens", "sum")
    ).reset_index()
    
    hedge_agg["pct_responses_with_hedge"] = (hedge_agg["n_hedge_runs"] / hedge_agg["n_runs"]) * 100.0
    hedge_agg["pct_tokens_hedge"] = (hedge_agg["sum_hedge_matches"] / hedge_agg["sum_tokens"]) * 100.0
    
    # Merge variance and hedging
    target_df = var_agg.merge(hedge_agg, on=["row_idx", "question"], how="left")
    
    # Merge human scores to compute error metrics
    human_scores = human_long[["row_idx", "question", "human_score"]].copy()
    target_df = target_df.merge(human_scores, on=["row_idx", "question"], how="left")
    
    # Compute error metrics
    target_df["signed_error"] = target_df["mean_score"] - target_df["human_score"]
    target_df["absolute_error"] = target_df["signed_error"].abs()
    target_df["squared_error"] = target_df["signed_error"] ** 2
    
    # Compute per-target EMD: distribution of model runs vs human score
    # For each target, compare the distribution of the N model runs to the single human score
    human_score_lookup = target_df.set_index(["row_idx", "question"])["human_score"].to_dict()
    emd_records = []
    for (row_idx, question), group in valid_scores.groupby(["row_idx", "question"]):
        human_score = human_score_lookup.get((row_idx, question))
        if human_score is not None and pd.notna(human_score):
            model_scores = group["score"].dropna().to_numpy(dtype=float)
            emd_val = emd_discrete_0_10(model_scores, np.array([float(human_score)]))
            emd_records.append({
                "row_idx": row_idx,
                "question": question,
                "emd_per_target": emd_val
            })
    
    if emd_records:
        emd_df = pd.DataFrame(emd_records)
        target_df = target_df.merge(emd_df, on=["row_idx", "question"], how="left")
    else:
        target_df["emd_per_target"] = np.nan
    
    # Merge demographics
    target_df = target_df.merge(human_demo, on="row_idx", how="left")

    return target_df


def analyze_demographics(target_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Drilldown by demographic category.
    Compute mean variance, % rigid (zero variance), and overrepresentation in rigid targets.
    """
    drilldown_rows = []
    
    # Global rigidity rate
    valid_targets = target_df.dropna(subset=["within_run_variance"])
    if len(valid_targets) == 0:
        return pd.DataFrame(), pd.DataFrame()
        
    global_rigid_mask = (valid_targets["within_run_variance"] == 0)
    global_rigid_rate = global_rigid_mask.mean()
    
    for col in DEMO_COLS:
        if col not in target_df.columns:
            continue
            
        # Group by category
        for cat, sub in valid_targets.groupby(col):
            cat_str = str(cat)
            n = len(sub)
            if n == 0:
                continue
                
            mean_var = sub["within_run_variance"].mean()
            rigid_count = (sub["within_run_variance"] == 0).sum()
            pct_rigid = (rigid_count / n) * 100.0
            
            # Overrepresentation: Ratio of (Category % in Rigid) / (Category % in All)
            # Equivalently: (Pct Rigid in Category) / (Global Pct Rigid)
            overrep = (pct_rigid / 100.0) / global_rigid_rate if global_rigid_rate > 0 else np.nan
            
            mean_hedge = sub["pct_tokens_hedge"].mean()
            
            drilldown_rows.append({
                "demographic": col,
                "category": cat_str,
                "n_targets": n,
                "mean_within_run_variance": mean_var,
                "pct_rigid_zero_var": pct_rigid,
                "rigid_overrepresentation_ratio": overrep,
                "mean_pct_tokens_hedge": mean_hedge
            })
            
    drilldown_df = pd.DataFrame(drilldown_rows)
    if drilldown_df.empty:
        return pd.DataFrame(), pd.DataFrame()
        
    top30 = drilldown_df.sort_values("rigid_overrepresentation_ratio", ascending=False).head(30)
    return drilldown_df, top30


def analyze_correlations(target_df: pd.DataFrame) -> pd.DataFrame:
    """Compute correlation between variance and hedging for all demographics."""
    clean = target_df.dropna(subset=["within_run_variance", "pct_tokens_hedge"])
    
    rows = []
    
    # Overall
    corr_overall = clean[["within_run_variance", "pct_tokens_hedge"]].corr().iloc[0, 1]
    rows.append({
        "demographic": "overall",
        "category": "overall",
        "correlation_var_hedge": corr_overall,
        "n": len(clean)
    })
    
    # By each demographic
    for demo_col in DEMO_COLS:
        if demo_col not in clean.columns:
            continue
            
        for category, sub in clean.groupby(demo_col):
            if len(sub) > 10:  # Minimum sample size
                c = sub[["within_run_variance", "pct_tokens_hedge"]].corr().iloc[0, 1]
                rows.append({
                    "demographic": demo_col,
                    "category": str(category),
                    "correlation_var_hedge": c,
                    "n": len(sub)
                })
    
    return pd.DataFrame(rows)
