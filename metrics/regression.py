"""
This file contains the OLS regression analysis logic for the metrics computation.
"""
from __future__ import annotations
from typing import Optional, Sequence
import numpy as np
import pandas as pd

try:
    import statsmodels.api as sm
    from statsmodels.regression.linear_model import OLS
except ImportError:
    sm = None
    OLS = None

# Explicit reference categories for categorical predictors.
# region uses the 4-bucket Census mapping applied in data.py (Northeast/Midwest/South/West).
# age_group uses the buckets from categorize_age() in data.py.
# race/educ/employme/gender/partyid values come directly from the survey data.
REFERENCE_CATEGORIES: dict[str, str] = {
    "partyid":  "Democrat",
    "gender":   "Female",
    "race":     "Caucasian/White",
    "educ":     "Bachelors' degree",
    "employme": "Employed full-time",
    "age_group": "18-29",
    "region":   "Midwest",
}


def ols_regression_analysis(
    df: pd.DataFrame,
    predictors: Sequence[str],
    y_col: str,
    control_cols: Optional[Sequence[str]] = None,
    analysis_name: str = "OLS"
) -> pd.DataFrame:
    """
    Run OLS regression with demographic predictors.
    Returns coefficients, p-values, R-squared, and partial R-squared.

    Partial R-squared measures the increment in explained variance from adding
    demographic predictors on top of any control fixed effects (e.g. question
    dummies). When control_cols is empty it equals the overall R-squared.

    Args:
        df: DataFrame with target variable and predictors
        predictors: List of demographic predictor columns
        y_col: Target variable column name
        control_cols: Optional control variables (e.g., question fixed effects)
        analysis_name: Name for this analysis (for display purposes)

    Returns:
        DataFrame with coefficients and statistics for each predictor
    """
    if sm is None or OLS is None:
        print(f"     Warning: statsmodels not available, skipping {analysis_name}")
        return pd.DataFrame()

    control_cols = list(control_cols or [])

    # ------------------------------------------------------------------ #
    # Issue 2 fix: drop all NaN rows upfront in a single pass so that     #
    # every X_part is built from the same aligned rows.                   #
    # ------------------------------------------------------------------ #
    clean_cols = [y_col, *predictors, *control_cols]
    work = df[[c for c in clean_cols if c in df.columns]].copy()
    work[y_col] = pd.to_numeric(work[y_col], errors="coerce")
    # Make numeric predictors numeric before the joint dropna
    for pred in predictors:
        if pred in work.columns:
            try:
                if np.issubdtype(work[pred].dtype, np.number):
                    work[pred] = pd.to_numeric(work[pred], errors="coerce")
            except (TypeError, AttributeError):
                pass
    work = work.dropna(subset=[y_col, *[c for c in clean_cols if c != y_col and c in work.columns]])

    if len(work) < 10:
        print(f"     Warning: Insufficient data for {analysis_name} ({len(work)} rows)")
        return pd.DataFrame()

    # ------------------------------------------------------------------ #
    # Build predictor matrix                                               #
    # ------------------------------------------------------------------ #
    X_parts = []
    predictor_info = []

    for pred in predictors:
        if pred not in work.columns:
            continue

        try:
            is_numeric = np.issubdtype(work[pred].dtype, np.number)
        except (TypeError, AttributeError):
            is_numeric = False

        if is_numeric:
            X_parts.append(work[[pred]])
            predictor_info.append((pred, pred, "numeric"))
        else:
            # Issue 3 fix: use explicit reference category when defined,
            # falling back to drop_first=True for unlisted predictors.
            categorical_col = work[pred].astype(str)
            if pred in REFERENCE_CATEGORIES:
                ref = REFERENCE_CATEGORIES[pred]
                dummies = pd.get_dummies(categorical_col, prefix=pred, dummy_na=False)
                ref_col = f"{pred}_{ref}"
                if ref_col in dummies.columns:
                    dummies = dummies.drop(columns=[ref_col])
                else:
                    # Reference value absent in this subset — fall back
                    dummies = dummies.iloc[:, 1:]
            else:
                dummies = pd.get_dummies(categorical_col, prefix=pred,
                                         drop_first=True, dummy_na=False)
            if not dummies.empty:
                X_parts.append(dummies)
                for col in dummies.columns:
                    predictor_info.append((pred, col, "categorical"))

    # Add controls as dummies and track their column names for partial r²
    ctrl_col_names: list[str] = []
    for ctrl in control_cols:
        if ctrl in work.columns:
            ctrl_col = work[ctrl].astype(str)
            ctrl_dummies = pd.get_dummies(ctrl_col, prefix=ctrl,
                                          drop_first=True, dummy_na=False)
            if not ctrl_dummies.empty:
                X_parts.append(ctrl_dummies)
                ctrl_col_names.extend(ctrl_dummies.columns.tolist())

    if not X_parts:
        print(f"     Warning: No valid predictors for {analysis_name}")
        return pd.DataFrame()

    # Combine all predictors (all parts share the same index after upfront dropna)
    X = pd.concat(X_parts, axis=1)
    X = X.dropna()
    y = work[y_col].loc[X.index]

    if len(X) < 10:
        print(f"     Warning: Insufficient data after cleaning for {analysis_name} ({len(X)} rows)")
        return pd.DataFrame()

    X = sm.add_constant(X)
    X = X.astype(float)
    y = y.astype(float)

    # Run full model
    try:
        model = OLS(y, X).fit()
    except Exception as e:
        print(f"     Warning: OLS fit failed for {analysis_name}: {e}")
        return pd.DataFrame()

    # ------------------------------------------------------------------ #
    # Issue 1 fix: compute partial r² — increment from demographics only  #
    # ------------------------------------------------------------------ #
    partial_r2: Optional[float] = None
    if ctrl_col_names:
        baseline_cols = ["const"] + ctrl_col_names
        baseline_cols = [c for c in baseline_cols if c in X.columns]
        try:
            baseline_model = OLS(y, X[baseline_cols]).fit()
            partial_r2 = float(model.rsquared - baseline_model.rsquared)
        except Exception:
            partial_r2 = None
    else:
        # No controls — partial r² equals overall r²
        partial_r2 = float(model.rsquared)

    # Extract per-coefficient results
    results = []
    for original_pred, coef_name, pred_type in predictor_info:
        if coef_name in model.params.index:
            results.append({
                "predictor": original_pred,
                "coefficient_name": coef_name,
                "coefficient": float(model.params[coef_name]),
                "std_err": float(model.bse[coef_name]),
                "t_stat": float(model.tvalues[coef_name]),
                "p_value": float(model.pvalues[coef_name]),
                "predictor_type": pred_type,
            })

    results_df = pd.DataFrame(results)

    if not results_df.empty:
        results_df["r_squared"] = float(model.rsquared)
        results_df["adj_r_squared"] = float(model.rsquared_adj)
        results_df["partial_r_squared"] = float(partial_r2) if partial_r2 is not None else np.nan
        results_df["n_obs"] = int(model.nobs)

    return results_df
