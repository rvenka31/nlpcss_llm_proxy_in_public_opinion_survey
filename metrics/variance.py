"""
This file contains the variance analysis logic for the metrics computation.
"""
from __future__ import annotations
from typing import Optional, Sequence, Tuple
import numpy as np
import pandas as pd

try:
    import statsmodels.api as sm
    from statsmodels.regression.linear_model import OLS
except ImportError:
    sm = None
    OLS = None


def summarize_variance(score_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    clean = score_df.dropna(subset=["score"]).copy()

    overall = pd.DataFrame(
        [{
            "metric": "overall_score_variance",
            "value": float(clean["score"].var(ddof=1)) if len(clean) > 1 else np.nan,
            "n": int(len(clean)),
        }]
    )

    # Add dimension-level variance (Liberty, Equality, Progress)
    dimension_rows = []
    for dimension in ["Liberty", "Equality", "Progress"]:
        dim_data = clean[clean["dimension"] == dimension]
        dimension_rows.append({
            "metric": f"{dimension}_score_variance",
            "value": float(dim_data["score"].var(ddof=1)) if len(dim_data) > 1 else np.nan,
            "n": int(len(dim_data)),
        })
    
    overall = pd.concat([overall, pd.DataFrame(dimension_rows)], ignore_index=True)

    by_question = (
        clean.groupby(["dimension", "question"], as_index=False)["score"]
        .agg(question_variance=lambda s: float(s.var(ddof=1)) if len(s) > 1 else np.nan,
             mean_score="mean",
             n="count")
    )

    within_target = (
        clean.groupby(["row_idx", "question"], as_index=False)["score"]
        .agg(within_run_variance=lambda s: float(s.var(ddof=1)) if len(s) > 1 else np.nan,
             unique_scores="nunique",
             n_runs="count")
    )

    summary = pd.DataFrame(
        [{
            "metric": "within_target_variance_mean",
            "value": float(within_target["within_run_variance"].mean()),
            "n_targets": int(len(within_target)),
            "pct_zero_variance": float((within_target["within_run_variance"] == 0).mean() * 100.0),
            "mean_unique_scores_per_target": float(within_target["unique_scores"].mean()),
        }]
    )

    overall = pd.concat([overall, summary], ignore_index=True)
    return overall, by_question, within_target


def variance_partitioning(
    df: pd.DataFrame,
    predictors: Sequence[str],
    y_col: str,
    control_cols: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """
    Partial eta-squared using Type II Sum of Squares.
    Each predictor's contribution is computed controlling for all other predictors.
    
    partial_eta2_j = SS_j / (SS_j + SS_error)
    
    If control_cols are passed, they are included in the model.
    """
    if sm is None or OLS is None:
        print("     Warning: statsmodels not available, skipping variance partitioning")
        return pd.DataFrame()
    
    control_cols = list(control_cols or [])

    clean_cols = [y_col, *predictors, *control_cols]
    work = df[clean_cols].copy()
    work[y_col] = pd.to_numeric(work[y_col], errors="coerce")
    work = work.dropna(subset=[y_col])

    if len(work) < 10:
        return pd.DataFrame()

    # Prepare predictors and controls
    X_parts = []
    predictor_names_map = {}  # Maps original predictor to its column names in X
    
    for pred in predictors:
        if pred not in work.columns:
            continue
        
        try:
            is_numeric = np.issubdtype(work[pred].dtype, np.number)
        except (TypeError, AttributeError):
            is_numeric = False
        
        if is_numeric:
            numeric_col = pd.to_numeric(work[pred], errors='coerce').astype(float)
            work[pred] = numeric_col
            X_parts.append(work[[pred]])
            predictor_names_map[pred] = [pred]
        else:
            categorical_col = work[pred].fillna("__MISSING__").astype(str)
            dummies = pd.get_dummies(categorical_col, prefix=pred, drop_first=True, dummy_na=False)
            if not dummies.empty:
                X_parts.append(dummies)
                predictor_names_map[pred] = dummies.columns.tolist()
    
    # Add controls
    for ctrl in control_cols:
        if ctrl in work.columns:
            ctrl_col = work[ctrl].fillna("__MISSING__").astype(str)
            ctrl_dummies = pd.get_dummies(ctrl_col, prefix=ctrl, drop_first=True, dummy_na=False)
            if not ctrl_dummies.empty:
                X_parts.append(ctrl_dummies)
    
    if not X_parts:
        return pd.DataFrame()
    
    # Combine and clean
    X_full = pd.concat(X_parts, axis=1)
    X_full = X_full.dropna()
    y = work[y_col].loc[X_full.index].astype(float)
    X_full = X_full.astype(float)
    
    if len(X_full) < 10:
        return pd.DataFrame()
    
    # Fit full model with intercept
    X_full = sm.add_constant(X_full)
    try:
        full_model = OLS(y, X_full).fit()
    except Exception as e:
        print(f"     Warning: Full model fit failed for variance partitioning: {e}")
        return pd.DataFrame()
    
    ss_error_full = full_model.ssr  # Sum of squared residuals
    
    # Compute partial eta-squared for each predictor using Type II SS
    rows: List[Dict[str, object]] = []
    
    for pred in predictors:
        if pred not in predictor_names_map:
            continue
        
        # Get columns for this predictor
        pred_cols = predictor_names_map[pred]
        
        # Create reduced model without this predictor
        X_reduced = X_full.drop(columns=pred_cols)
        
        if X_reduced.shape[1] <= 1:  # Only intercept left
            # Can't compute if no other predictors besides intercept
            continue
        
        try:
            reduced_model = OLS(y, X_reduced).fit()
            ss_error_reduced = reduced_model.ssr
            
            # Type II SS: difference in SSR when removing this predictor
            ss_predictor = ss_error_reduced - ss_error_full
            
            # Partial eta-squared
            partial_eta2 = ss_predictor / (ss_predictor + ss_error_full)
            
            rows.append({
                "predictor": pred,
                "partial_eta2": partial_eta2,
                "pct_total_variance": partial_eta2 * 100.0,
                "ss_predictor": ss_predictor,
                "ss_error": ss_error_full
            })
        except Exception:
            continue
    
    if not rows:
        return pd.DataFrame()
    
    out = pd.DataFrame(rows).sort_values("partial_eta2", ascending=False).reset_index(drop=True)
    eta_sum = out["partial_eta2"].sum()
    out["pct_of_partial_sum"] = np.where(eta_sum > 0, out["partial_eta2"] / eta_sum * 100.0, np.nan)
    return out
