"""
This file contains the reporting functions for the metrics computation.
"""
from __future__ import annotations
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd


def get_spacy_info() -> str:
    """Get spaCy version information."""
    try:
        import spacy
        return spacy.__version__
    except Exception:
        return "unknown"


def write_text_summary(
    out_file: Path,
    variance_overall: pd.DataFrame,
    icc_df: pd.DataFrame,
    emd_overall: pd.DataFrame,
    emd_by_run: pd.DataFrame,
    vp_df: pd.DataFrame,
    hedging_df: Optional[pd.DataFrame] = None,
    ols_bias_df: Optional[pd.DataFrame] = None,
    ols_error_df: Optional[pd.DataFrame] = None,
    ols_signed_error_df: Optional[pd.DataFrame] = None,
    ols_emd_df: Optional[pd.DataFrame] = None,
    ols_hedging_df: Optional[pd.DataFrame] = None,
    ols_human_df: Optional[pd.DataFrame] = None,
) -> None:
    overall_var = variance_overall.loc[variance_overall["metric"] == "overall_score_variance", "value"]
    within_var = variance_overall.loc[variance_overall["metric"] == "within_target_variance_mean", "value"]
    pct_zero = variance_overall.loc[variance_overall["metric"] == "within_target_variance_mean", "pct_zero_variance"]

    icc_overall = icc_df.loc[icc_df["group_type"] == "overall"]
    emd_val = emd_overall.iloc[0]["emd_wasserstein"] if not emd_overall.empty else np.nan

    hedge_overall = hedging_df[(hedging_df["group_type"] == "overall") & (hedging_df["group"] == "overall")] if hedging_df is not None else pd.DataFrame()

    vp_top = vp_df

    # Get spaCy info
    spacy_version = get_spacy_info()

    lines = []
    lines.append("Key metrics summary")
    lines.append("===================")
    lines.append("")
    lines.append("Tokenizer Configuration")
    lines.append("-----------------------")
    lines.append(f"NLP pipeline: spaCy v{spacy_version}")
    lines.append("Model: en_core_web_sm (disabled: parser, ner)")
    lines.append("Tokenizer: spaCy Doc tokenization")
    lines.append("Lemmatizer: spaCy token.lemma_")
    lines.append("Multi-POS expansion: VERB, NOUN, ADJ, ADV")
    lines.append("Note: Phrase matches take precedence to avoid double-counting")
    lines.append("")
    if not overall_var.empty:
        lines.append(f"Overall score variance: {overall_var.iloc[0]:.6f}")
    if not within_var.empty:
        lines.append(f"Mean within-target (row/question) run variance: {within_var.iloc[0]:.6f}")
    if not pct_zero.empty:
        lines.append(f"Targets with zero run variance: {pct_zero.iloc[0]:.2f}%")

    if not icc_overall.empty:
        icc_row = icc_overall.iloc[0]
        lines.append(f"ICC(1,1) overall: {icc_row['icc_11']:.6f}")
        lines.append(f"  90% CI: [{icc_row['ci_90_lower']:.6f}, {icc_row['ci_90_upper']:.6f}]")
        lines.append(f"  95% CI: [{icc_row['ci_95_lower']:.6f}, {icc_row['ci_95_upper']:.6f}]")
        lines.append(f"  F({int(icc_row['df_between'])}, {int(icc_row['df_within'])}) = {icc_row['f_stat']:.2f}, p = {icc_row['p_value']:.6f}")
        lines.append(f"ICC(1,k) overall: {icc_row['icc_1k']:.6f}")
        lines.append(f"  90% CI: [{icc_row['ci_90_lower_1k']:.6f}, {icc_row['ci_90_upper_1k']:.6f}]")
        lines.append(f"  95% CI: [{icc_row['ci_95_lower_1k']:.6f}, {icc_row['ci_95_upper_1k']:.6f}]")

    if pd.notna(emd_val):
        lines.append(f"EMD (overall, model vs human): {emd_val:.6f}")
    if not emd_by_run.empty:
        lines.append(
            f"EMD by run mean +/- sd: {emd_by_run['emd_wasserstein'].mean():.6f} +/- {emd_by_run['emd_wasserstein'].std(ddof=1):.6f}"
        )

    if not hedge_overall.empty:
        row = hedge_overall.iloc[0]
        lines.append(f"Hedging: {row['pct_responses_with_hedge']:.2f}% of responses contain >=1 hedge term")
        lines.append(f"Hedging token percentage: {row['pct_tokens_hedge']:.2f}%")

    if not vp_top.empty:
        lines.append("Variance Partitioning (Partial Eta-Squared, Type II SS):")
        for _, r in vp_top.iterrows():
            lines.append(
                f"- {r['predictor']}: Partial η²ₚ = {r['partial_eta2']:.4f} "
                f"({r['pct_total_variance']:.2f}% of variance, {r['pct_of_partial_sum']:.2f}% of partial sum)"
            )
    
    # Add OLS regression summaries
    if ols_bias_df is not None and not ols_bias_df.empty:
        lines.append("")
        lines.append("OLS Regression Analysis (Bias: Target = LLM Score)")
        lines.append("---------------------------------------------------")
        r2 = ols_bias_df["r_squared"].iloc[0] if "r_squared" in ols_bias_df.columns else np.nan
        n_obs = ols_bias_df["n_obs"].iloc[0] if "n_obs" in ols_bias_df.columns else 0
        lines.append(f"R² = {r2:.4f}, N = {int(n_obs)}")
        
        # Show top 10 significant predictors
        sig_predictors = ols_bias_df[ols_bias_df["p_value"] < 0.05].copy()
        sig_predictors = sig_predictors.sort_values("coefficient", key=abs, ascending=False).head(10)
        if not sig_predictors.empty:
            lines.append("Top 10 significant predictors (p < 0.05):")
            for _, r in sig_predictors.iterrows():
                lines.append(
                    f"  {r['coefficient_name']}: β = {r['coefficient']:.4f}, "
                    f"p = {r['p_value']:.4f}"
                )
        else:
            lines.append("No significant predictors at p < 0.05")
    
    if ols_error_df is not None and not ols_error_df.empty:
        lines.append("")
        lines.append("OLS Regression Analysis (Error: Target = Absolute Error)")
        lines.append("--------------------------------------------------------")
        r2 = ols_error_df["r_squared"].iloc[0] if "r_squared" in ols_error_df.columns else np.nan
        n_obs = ols_error_df["n_obs"].iloc[0] if "n_obs" in ols_error_df.columns else 0
        lines.append(f"R² = {r2:.4f}, N = {int(n_obs)}")
        
        # Show top 10 significant predictors
        sig_predictors = ols_error_df[ols_error_df["p_value"] < 0.05].copy()
        sig_predictors = sig_predictors.sort_values("coefficient", key=abs, ascending=False).head(10)
        if not sig_predictors.empty:
            lines.append("Top 10 significant predictors (p < 0.05):")
            for _, r in sig_predictors.iterrows():
                lines.append(
                    f"  {r['coefficient_name']}: β = {r['coefficient']:.4f}, "
                    f"p = {r['p_value']:.4f}"
                )
        else:
            lines.append("No significant predictors at p < 0.05")
    
    if ols_signed_error_df is not None and not ols_signed_error_df.empty:
        lines.append("")
        lines.append("OLS Regression Analysis (Signed Error: Target = mean_score - human_score)")
        lines.append("--------------------------------------------------------------------------")
        r2 = ols_signed_error_df["r_squared"].iloc[0] if "r_squared" in ols_signed_error_df.columns else np.nan
        n_obs = ols_signed_error_df["n_obs"].iloc[0] if "n_obs" in ols_signed_error_df.columns else 0
        lines.append(f"R² = {r2:.4f}, N = {int(n_obs)}")

        sig_predictors = ols_signed_error_df[ols_signed_error_df["p_value"] < 0.05].copy()
        sig_predictors = sig_predictors.sort_values("coefficient", key=abs, ascending=False).head(10)
        if not sig_predictors.empty:
            lines.append("Top 10 significant predictors (p < 0.05):")
            for _, r in sig_predictors.iterrows():
                lines.append(
                    f"  {r['coefficient_name']}: β = {r['coefficient']:.4f}, "
                    f"p = {r['p_value']:.4f}"
                )
        else:
            lines.append("No significant predictors at p < 0.05")

    if ols_emd_df is not None and not ols_emd_df.empty:
        lines.append("")
        lines.append("OLS Regression Analysis (EMD: Target = Per-Target EMD)")
        lines.append("-------------------------------------------------------")
        r2 = ols_emd_df["r_squared"].iloc[0] if "r_squared" in ols_emd_df.columns else np.nan
        n_obs = ols_emd_df["n_obs"].iloc[0] if "n_obs" in ols_emd_df.columns else 0
        lines.append(f"R² = {r2:.4f}, N = {int(n_obs)}")
        
        # Show top 10 significant predictors
        sig_predictors = ols_emd_df[ols_emd_df["p_value"] < 0.05].copy()
        sig_predictors = sig_predictors.sort_values("coefficient", key=abs, ascending=False).head(10)
        if not sig_predictors.empty:
            lines.append("Top 10 significant predictors (p < 0.05):")
            for _, r in sig_predictors.iterrows():
                lines.append(
                    f"  {r['coefficient_name']}: β = {r['coefficient']:.4f}, "
                    f"p = {r['p_value']:.4f}"
                )
        else:
            lines.append("No significant predictors at p < 0.05")
    
    if ols_hedging_df is not None and not ols_hedging_df.empty:
        lines.append("")
        lines.append("OLS Regression Analysis (Hedging: Target = Average Hedge Matches)")
        lines.append("------------------------------------------------------------")
        r2 = ols_hedging_df["r_squared"].iloc[0] if "r_squared" in ols_hedging_df.columns else np.nan
        n_obs = ols_hedging_df["n_obs"].iloc[0] if "n_obs" in ols_hedging_df.columns else 0
        lines.append(f"R² = {r2:.4f}, N = {int(n_obs)}")
        
        # Show top 10 significant predictors
        sig_predictors = ols_hedging_df[ols_hedging_df["p_value"] < 0.05].copy()
        sig_predictors = sig_predictors.sort_values("coefficient", key=abs, ascending=False).head(10)
        if not sig_predictors.empty:
            lines.append("Top 10 significant predictors (p < 0.05):")
            for _, r in sig_predictors.iterrows():
                lines.append(
                    f"  {r['coefficient_name']}: β = {r['coefficient']:.4f}, "
                    f"p = {r['p_value']:.4f}"
                )
        else:
            lines.append("No significant predictors at p < 0.05")

    if ols_human_df is not None and not ols_human_df.empty:
        lines.append("")
        lines.append("OLS Regression Analysis (Human Response: Target = Human Score)")
        lines.append("---------------------------------------------------------------")
        r2 = ols_human_df["r_squared"].iloc[0] if "r_squared" in ols_human_df.columns else np.nan
        n_obs = ols_human_df["n_obs"].iloc[0] if "n_obs" in ols_human_df.columns else 0
        lines.append(f"R² = {r2:.4f}, N = {int(n_obs)}")

        # Show top 10 significant predictors
        sig_predictors = ols_human_df[ols_human_df["p_value"] < 0.05].copy()
        sig_predictors = sig_predictors.sort_values("coefficient", key=abs, ascending=False).head(10)
        if not sig_predictors.empty:
            lines.append("Top 10 significant predictors (p < 0.05):")
            for _, r in sig_predictors.iterrows():
                lines.append(
                    f"  {r['coefficient_name']}: β = {r['coefficient']:.4f}, "
                    f"p = {r['p_value']:.4f}"
                )
        else:
            lines.append("No significant predictors at p < 0.05")

    # Add note about dimension-specific regressions
    lines.append("")
    lines.append("Dimension-Specific Regressions")
    lines.append("==============================")
    lines.append("The following dimension-specific regression analyses have been generated:")
    lines.append("For each dimension (Liberty, Equality, Progress):")
    lines.append("  - ols_bias_coefficients_{dimension}.csv")
    lines.append("  - ols_error_coefficients_{dimension}.csv")
    lines.append("  - ols_signed_error_coefficients_{dimension}.csv")
    lines.append("  - ols_emd_coefficients_{dimension}.csv")
    lines.append("  - ols_hedging_coefficients_{dimension}.csv")
    lines.append("  - ols_human_coefficients_{dimension}.csv")
    lines.append("")
    lines.append("These files contain OLS regression results with demographic predictors")
    lines.append("for each American Values dimension separately, allowing comparison of")
    lines.append("how demographics predict responses differently across Liberty, Equality,")
    lines.append("and Progress questions.")

    out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")