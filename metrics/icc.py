"""
This file contains the ICC analysis logic for the metrics computation.
"""
from __future__ import annotations
from typing import Dict, List
import numpy as np
import pandas as pd
from scipy import stats


def compute_icc_1_1_and_1_k(pivot: pd.DataFrame) -> Dict[str, object]:
    """
    Compute one-way random effects ICC(1,1) and ICC(1,k) with significance and CIs.

    Rows are targets; columns are runs/raters.
    
    Returns:
        Dictionary with keys:
        - icc_11: ICC(1,1) value
        - icc_1k: ICC(1,k) value
        - n_targets: number of targets
        - n_raters: number of raters
        - f_stat: F-statistic
        - df_between: degrees of freedom (numerator)
        - df_within: degrees of freedom (denominator)
        - p_value: p-value from F-test
        - ci_90_lower, ci_90_upper: 90% CI bounds
        - ci_95_lower, ci_95_upper: 95% CI bounds
    """
    balanced = pivot.dropna(axis=0, how="any")
    n, k = balanced.shape
    
    result = {
        'icc_11': np.nan,
        'icc_1k': np.nan,
        'n_targets': int(n),
        'n_raters': int(k),
        'f_stat': np.nan,
        'df_between': np.nan,
        'df_within': np.nan,
        'p_value': np.nan,
        'ci_90_lower': np.nan,
        'ci_90_upper': np.nan,
        'ci_95_lower': np.nan,
        'ci_95_upper': np.nan,
        'ci_90_lower_1k': np.nan,
        'ci_90_upper_1k': np.nan,
        'ci_95_lower_1k': np.nan,
        'ci_95_upper_1k': np.nan,
    }
    
    if n < 2 or k < 2:
        return result

    x = balanced.to_numpy(dtype=float)
    grand_mean = x.mean()
    row_means = x.mean(axis=1, keepdims=True)

    ss_between = k * np.sum((row_means - grand_mean) ** 2)
    ss_within = np.sum((x - row_means) ** 2)

    df_between = n - 1
    df_within = n * (k - 1)
    
    ms_between = ss_between / df_between
    ms_within = ss_within / df_within
    
    result['df_between'] = int(df_between)
    result['df_within'] = int(df_within)

    # Compute F-statistic and p-value
    if ms_within > 1e-12:
        f_stat = ms_between / ms_within
    else:
        f_stat = np.inf
    
    p_value = 1 - stats.f.cdf(f_stat, df_between, df_within)
    result['f_stat'] = float(f_stat)
    result['p_value'] = float(p_value)

    # Compute ICC(1,1) and ICC(1,k)
    denom = ms_between + (k - 1) * ms_within
    if denom == 0:
        icc_11 = np.nan
    else:
        icc_11 = (ms_between - ms_within) / denom
        # ICC(1,1) theoretical lower bound is -1/(k-1)
        icc_11 = float(np.clip(icc_11, -1.0 / (k - 1), 1.0))

    if ms_between <= 1e-12:
        icc_1k = np.nan
    else:
        icc_1k = (ms_between - ms_within) / ms_between
        icc_1k = float(np.clip(icc_1k, -1.0, 1.0))
    
    result['icc_11'] = icc_11
    result['icc_1k'] = icc_1k
    
    # Compute confidence intervals at 90% and 95% levels
    if np.isfinite(f_stat) and f_stat > 0:
        for conf_level in [0.90, 0.95]:
            alpha = 1 - conf_level
            
            # Critical values from F-distribution
            f_crit_lower = stats.f.ppf(alpha / 2, df_between, df_within)
            f_crit_upper = stats.f.ppf(1 - alpha / 2, df_between, df_within)
            
            # Confidence bounds on F-ratio
            f_ratio_lower = f_stat / f_crit_upper
            f_ratio_upper = f_stat / f_crit_lower
            
            # Transform F-ratio bounds to ICC(1,1) bounds
            icc_11_lower = (f_ratio_lower - 1) / (f_ratio_lower + k - 1)
            icc_11_upper = (f_ratio_upper - 1) / (f_ratio_upper + k - 1)
            
            # Transform F-ratio bounds to ICC(1,k) bounds
            # ICC(1,k) CI formula: 1 - 1/F
            icc_1k_lower = 1.0 - 1.0 / f_ratio_lower if f_ratio_lower > 0 else np.nan
            icc_1k_upper = 1.0 - 1.0 / f_ratio_upper if f_ratio_upper > 0 else np.nan
            
            # Store in result
            ci_pct = int(conf_level * 100)
            result[f'ci_{ci_pct}_lower'] = float(icc_11_lower)
            result[f'ci_{ci_pct}_upper'] = float(icc_11_upper)
            result[f'ci_{ci_pct}_lower_1k'] = float(icc_1k_lower)
            result[f'ci_{ci_pct}_upper_1k'] = float(icc_1k_upper)
    
    return result


def summarize_icc(score_df: pd.DataFrame) -> pd.DataFrame:
    clean = score_df.dropna(subset=["score"]).copy()
    clean["target_id"] = clean["row_idx"].astype(str) + "::" + clean["question"]

    rows: List[Dict[str, object]] = []

    # Overall
    pivot_all = clean.pivot_table(index="target_id", columns="run_id", values="score", aggfunc="mean")
    icc_result = compute_icc_1_1_and_1_k(pivot_all)
    row_data = {
        "group_type": "overall",
        "group": "overall",
    }
    row_data.update(icc_result)
    rows.append(row_data)

    # By dimension (Liberty, Equality, Progress)
    for dimension in ["Liberty", "Equality", "Progress"]:
        dim_data = clean[clean["dimension"] == dimension]
        if len(dim_data) > 0:
            pivot = dim_data.pivot_table(index="row_idx", columns="run_id", values="score", aggfunc="mean")
            icc_result = compute_icc_1_1_and_1_k(pivot)
            row_data = {
                "group_type": "dimension",
                "group": dimension,
            }
            row_data.update(icc_result)
            rows.append(row_data)

    # By question
    for question, sub in clean.groupby("question"):
        pivot = sub.pivot_table(index="row_idx", columns="run_id", values="score", aggfunc="mean")
        icc_result = compute_icc_1_1_and_1_k(pivot)
        row_data = {
            "group_type": "question",
            "group": question,
        }
        row_data.update(icc_result)
        rows.append(row_data)

    return pd.DataFrame(rows)
