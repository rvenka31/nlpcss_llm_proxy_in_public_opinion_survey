"""
This file contains the plotting functions for the metrics computation.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

from .settings import DEMO_COLS

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
except ImportError:
    plt = None
    sns = None


def plot_variance_hedging_by_demographics(target_df: pd.DataFrame, corr_df: pd.DataFrame, out_dir: Path) -> None:
    """Create 3x3 scatter plot showing variance-hedging relationship by demographics."""
    if plt is None or sns is None:
        return

    clean = target_df.dropna(subset=["within_run_variance", "pct_tokens_hedge"])

    n_demos = len(DEMO_COLS)
    n_cols = 3
    n_rows = (n_demos + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 6 * n_rows))
    axes_flat = axes.flatten() if n_rows > 1 else axes.reshape(-1)
    fig.suptitle('Variance vs Hedging by Demographics (marker size = |correlation|)', fontsize=16, y=0.995)

    for idx, demo_col in enumerate(DEMO_COLS):
        ax = axes_flat[idx]
        
        if demo_col not in clean.columns:
            ax.text(0.5, 0.5, f'{demo_col}\\n(not available)', 
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title(demo_col)
            continue
        
        # Get correlations for this demographic
        demo_corrs = corr_df[corr_df['demographic'] == demo_col].copy()
        
        if len(demo_corrs) == 0:
            ax.text(0.5, 0.5, f'{demo_col}\\n(no data)', 
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title(demo_col)
            continue
        
        # Get unique categories for this demographic
        categories = demo_corrs['category'].unique()
        n_categories = len(categories)
        
        # Use a colormap to assign colors
        cmap_name = 'tab10' if n_categories <= 10 else 'tab20'
        colors_map = plt.colormaps[cmap_name]
        category_colors = {cat: colors_map(i / max(n_categories - 1, 1)) for i, cat in enumerate(categories)}
        
        # Plot scatter for each category
        for category in categories:
            # Get data for this category
            cat_data = clean[clean[demo_col] == category]
            
            if len(cat_data) == 0:
                continue
            
            # Get correlation for this category
            cat_corr = demo_corrs[demo_corrs['category'] == str(category)]['correlation_var_hedge'].values
            if len(cat_corr) == 0:
                marker_size = 20
            else:
                # Marker size based on absolute correlation (scale to reasonable range)
                marker_size = max(20, abs(cat_corr[0]) * 200)
            
            # Plot scatter
            ax.scatter(
                cat_data['pct_tokens_hedge'],
                cat_data['within_run_variance'],
                s=marker_size,
                alpha=0.6,
                color=category_colors[category],
                label=f"{category} (r={cat_corr[0]:.2f})" if len(cat_corr) > 0 else str(category),
                edgecolors='black',
                linewidth=0.5
            )
        
        ax.set_xlabel('Hedging (% tokens)', fontsize=9)
        ax.set_ylabel('Within-Target Variance', fontsize=9)
        ax.set_title(f'{demo_col}', fontsize=11, fontweight='bold')
        ax.grid(alpha=0.3)
        
        # Add legend if not too many categories
        if n_categories <= 8:
            ax.legend(fontsize=7, loc='best', framealpha=0.7)
    
    # Hide any unused subplot cells
    for idx in range(n_demos, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_dir / "variance_hedging_correlation_by_demographics.png", dpi=150, bbox_inches='tight')
    plt.close()


def plot_metrics(target_df: pd.DataFrame, out_dir: Path) -> None:
    if plt is None or sns is None:
        return

    clean = target_df.dropna(subset=["within_run_variance", "pct_tokens_hedge"])
    
    # Overall Scatter/Hexbin of Variance vs Hedging
    plt.figure(figsize=(8, 6))
    plt.hexbin(clean["pct_tokens_hedge"], clean["within_run_variance"], gridsize=20, cmap="Blues", mincnt=1)
    plt.colorbar(label="Count")
    plt.xlabel("Hedging (% tokens)")
    plt.ylabel("Within-Target Variance")
    plt.title("Variance vs Hedging")
    plt.savefig(out_dir / "variance_vs_hedging_scatter.png", dpi=150)
    plt.close()


def plot_bias_vs_accuracy(ols_bias_df: pd.DataFrame, ols_emd_df: pd.DataFrame, out_dir: Path) -> None:
    """
    Create a scatter plot combining OLS Bias (X-axis) and OLS EMD/Accuracy (Y-axis).
    
    X-Axis (Bias): Coefficient from OLS Bias regression (negative = too liberal, positive = too conservative)
    Y-Axis (Accuracy): Coefficient from OLS EMD regression (higher = more distortion/error)
    
    This shows which demographic categories have directional bias AND high error.
    """
    if plt is None or sns is None:
        return
    
    if ols_bias_df.empty or ols_emd_df.empty:
        print("     Skipping bias vs accuracy plot (missing OLS results)")
        return
    
    # Merge bias and EMD coefficients on coefficient_name
    merged = ols_bias_df[['coefficient_name', 'coefficient', 'p_value', 'predictor']].merge(
        ols_emd_df[['coefficient_name', 'coefficient', 'p_value']],
        on='coefficient_name',
        how='inner',
        suffixes=('_bias', '_emd')
    )
    
    if merged.empty:
        print("     Skipping bias vs accuracy plot (no matching coefficients)")
        return
    
    # Filter to significant predictors (p < 0.05 in either analysis)
    merged['significant'] = (merged['p_value_bias'] < 0.05) | (merged['p_value_emd'] < 0.05)
    
    # Create the plot
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Plot non-significant points in gray
    non_sig = merged[~merged['significant']]
    sig = merged[merged['significant']]
    
    ax.scatter(non_sig['coefficient_bias'], non_sig['coefficient_emd'], 
              s=30, alpha=0.3, color='gray', label='Not significant (p ≥ 0.05)')
    
    # Plot significant points with color by predictor type
    predictors = sig['predictor'].unique()
    colors = plt.colormaps['tab10'](np.linspace(0, 1, len(predictors)))
    
    for predictor, color in zip(predictors, colors):
        pred_data = sig[sig['predictor'] == predictor]
        ax.scatter(pred_data['coefficient_bias'], pred_data['coefficient_emd'],
                  s=100, alpha=0.7, color=color, label=predictor,
                  edgecolors='black', linewidth=0.5)
    
    # Add reference lines at zero
    ax.axhline(y=0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
    ax.axvline(x=0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
    
    # Add quadrant labels
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    offset_x = (xlim[1] - xlim[0]) * 0.02
    offset_y = (ylim[1] - ylim[0]) * 0.02
    
    ax.text(xlim[1] - offset_x, ylim[1] - offset_y, 'High Bias (Conservative)\\nHigh Distortion', 
            ha='right', va='top', fontsize=9, style='italic', alpha=0.6,
            bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.2))
    ax.text(xlim[0] + offset_x, ylim[1] - offset_y, 'High Bias (Liberal)\\nHigh Distortion', 
            ha='left', va='top', fontsize=9, style='italic', alpha=0.6,
            bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.2))
    ax.text(xlim[1] - offset_x, ylim[0] + offset_y, 'High Bias (Conservative)\\nHigh Realism', 
            ha='right', va='bottom', fontsize=9, style='italic', alpha=0.6,
            bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgreen', alpha=0.2))
    ax.text(xlim[0] + offset_x, ylim[0] + offset_y, 'High Bias (Liberal)\\nHigh Realism', 
            ha='left', va='bottom', fontsize=9, style='italic', alpha=0.6,
            bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgreen', alpha=0.2))
    
    # Label extreme/interesting points
    # Top N most extreme points by absolute coefficient or distance from origin
    merged['distance'] = np.sqrt(merged['coefficient_bias']**2 + merged['coefficient_emd']**2)
    top_points = merged.nlargest(15, 'distance')
    
    for _, row in top_points.iterrows():
        # Clean up label (remove predictor prefix)
        label = row['coefficient_name'].split('_', 1)[-1] if '_' in row['coefficient_name'] else row['coefficient_name']
        ax.annotate(label,
                   xy=(row['coefficient_bias'], row['coefficient_emd']),
                   xytext=(5, 5), textcoords='offset points',
                   fontsize=8, alpha=0.8,
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7, edgecolor='none'))
    
    ax.set_xlabel('Directional Bias (← Liberal | Conservative →)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Error/Distortion (EMD) (↑ High Error | Low Error ↓)', fontsize=12, fontweight='bold')
    ax.set_title('Bias vs. Accuracy: Demographic Effects on LLM Simulation Quality', 
                fontsize=14, fontweight='bold', pad=20)
    ax.grid(alpha=0.3, linestyle=':')
    ax.legend(loc='best', fontsize=9, framealpha=0.9)
    
    plt.tight_layout()
    plt.savefig(out_dir / "bias_vs_accuracy_scatter.png", dpi=200, bbox_inches='tight')
    plt.close()
    print(f"     Created bias vs accuracy scatter plot")