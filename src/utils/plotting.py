"""
Plotting Utilities for Safe RL Evaluation

Generates publication-quality plots:
- Training curves comparison
- Performance bar charts
- Safety metrics visualization  
- Safety-performance tradeoff curves
- Ablation study results

Usage:
    from src.utils.plotting import generate_all_plots
    generate_all_plots(results_df, config)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend

# Set style
sns.set_style("whitegrid")
sns.set_context("paper", font_scale=1.3)
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.family'] = 'sans-serif'


def plot_performance_comparison(df, save_path):
    """
    Plot bar chart comparing episode returns across models.
    
    Args:
        df: DataFrame with evaluation results
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    models = df['model'].values
    rewards = df['mean_reward'].values
    reward_stds = df['mean_reward_std'].values
    
    # Color code: baseline vs safe
    colors = ['#3498db' if not is_safe else '#e74c3c' 
              for is_safe in df['is_safe'].values]
    
    bars = ax.bar(range(len(models)), rewards, yerr=reward_stds,
                   capsize=5, color=colors, alpha=0.8, edgecolor='black')
    
    ax.set_xlabel('Model', fontsize=14, fontweight='bold')
    ax.set_ylabel('Mean Episode Return', fontsize=14, fontweight='bold')
    ax.set_title('Performance Comparison: Baseline vs Safe PPO', 
                 fontsize=16, fontweight='bold')
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, rotation=45, ha='right')
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars, rewards)):
        ax.text(bar.get_x() + bar.get_width()/2, val + reward_stds[i] + 20,
                f'{val:.0f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Performance comparison saved to {save_path}")


def plot_safety_comparison(df, save_path):
    """
    Plot safety metrics (off-track percentage).
    
    Args:
        df: DataFrame with evaluation results
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    models = df['model'].values
    off_track = df['mean_off_track_pct'].values
    off_track_stds = df['mean_off_track_pct_std'].values
    
    colors = ['#e74c3c' if not is_safe else '#2ecc71' 
              for is_safe in df['is_safe'].values]
    
    bars = ax.bar(range(len(models)), off_track, yerr=off_track_stds,
                   capsize=5, color=colors, alpha=0.8, edgecolor='black')
    
    ax.set_xlabel('Model', fontsize=14, fontweight='bold')
    ax.set_ylabel('Off-Track Percentage (%)', fontsize=14, fontweight='bold')
    ax.set_title('Safety Comparison: Off-Track Behavior', 
                 fontsize=16, fontweight='bold')
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, rotation=45, ha='right')
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for i, (bar, val) in enumerate(zip(bars, off_track)):
        ax.text(bar.get_x() + bar.get_width()/2, val + off_track_stds[i] + 0.5,
                f'{val:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Safety comparison saved to {save_path}")


def plot_interventions(df, save_path):
    """
    Plot intervention frequency for safe models.
    
    Args:
        df: DataFrame with evaluation results
        save_path: Path to save figure
    """
    # Filter only safe models
    df_safe = df[df['is_safe']].copy()
    
    if len(df_safe) == 0:
        print("  ⚠ No safe models to plot interventions")
        return
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    models = df_safe['model'].values
    interventions = df_safe['mean_interventions'].values
    interv_stds = df_safe['mean_interventions_std'].values
    
    bars = ax.bar(range(len(models)), interventions, yerr=interv_stds,
                   capsize=5, color='#f39c12', alpha=0.8, edgecolor='black')
    
    ax.set_xlabel('Safe Model', fontsize=14, fontweight='bold')
    ax.set_ylabel('Mean Interventions per Episode', fontsize=14, fontweight='bold')
    ax.set_title('Action Shield Interventions', 
                 fontsize=16, fontweight='bold')
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, rotation=45, ha='right')
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bar, val, std in zip(bars, interventions, interv_stds):
        ax.text(bar.get_x() + bar.get_width()/2, val + std + 0.5,
                f'{val:.1f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Interventions plot saved to {save_path}")


def plot_tradeoff_curve(df, save_path):
    """
    Plot safety-performance tradeoff (Pareto curve).
    
    Args:
        df: DataFrame with evaluation results
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Plot each model
    for _, row in df.iterrows():
        x = row['mean_off_track_pct']
        y = row['mean_reward']
        x_err = row['mean_off_track_pct_std']
        y_err = row['mean_reward_std']
        
        color = '#3498db' if not row['is_safe'] else '#e74c3c'
        marker = 'o' if not row['is_safe'] else 's'
        
        ax.errorbar(x, y, xerr=x_err, yerr=y_err, 
                    fmt=marker, markersize=12, capsize=5,
                    color=color, alpha=0.8, linewidth=2,
                    label=row['model'])
    
    ax.set_xlabel('Off-Track Percentage (%) ← Better', 
                  fontsize=14, fontweight='bold')
    ax.set_ylabel('Episode Return ← Better', 
                  fontsize=14, fontweight='bold')
    ax.set_title('Safety-Performance Tradeoff', 
                 fontsize=16, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Invert x-axis so lower off-track is better (to the right)
    ax.invert_xaxis()
    
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Tradeoff curve saved to {save_path}")


def plot_combined_metrics(df, save_path):
    """
    Plot multiple metrics in a grid layout.
    
    Args:
        df: DataFrame with evaluation results
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    models = df['model'].values
    
    # Subplot 1: Rewards
    ax = axes[0, 0]
    rewards = df['mean_reward'].values
    reward_stds = df['mean_reward_std'].values
    colors = ['#3498db' if not is_safe else '#e74c3c' 
              for is_safe in df['is_safe'].values]
    ax.bar(range(len(models)), rewards, yerr=reward_stds, 
           capsize=5, color=colors, alpha=0.7)
    ax.set_ylabel('Mean Reward', fontweight='bold')
    ax.set_title('Episode Return', fontweight='bold')
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, rotation=45, ha='right', fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    
    # Subplot 2: Off-track
    ax = axes[0, 1]
    off_track = df['mean_off_track_pct'].values
    off_track_stds = df['mean_off_track_pct_std'].values
    colors = ['#e74c3c' if not is_safe else '#2ecc71' 
              for is_safe in df['is_safe'].values]
    ax.bar(range(len(models)), off_track, yerr=off_track_stds,
           capsize=5, color=colors, alpha=0.7)
    ax.set_ylabel('Off-Track (%)', fontweight='bold')
    ax.set_title('Safety Violations', fontweight='bold')
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, rotation=45, ha='right', fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    
    # Subplot 3: Interventions (safe models only)
    ax = axes[1, 0]
    df_safe = df[df['is_safe']].copy()
    if len(df_safe) > 0:
        models_safe = df_safe['model'].values
        interventions = df_safe['mean_interventions'].values
        interv_stds = df_safe['mean_interventions_std'].values
        ax.bar(range(len(models_safe)), interventions, yerr=interv_stds,
               capsize=5, color='#f39c12', alpha=0.7)
        ax.set_ylabel('Interventions/Episode', fontweight='bold')
        ax.set_title('Shield Activity', fontweight='bold')
        ax.set_xticks(range(len(models_safe)))
        ax.set_xticklabels(models_safe, rotation=45, ha='right', fontsize=9)
        ax.grid(axis='y', alpha=0.3)
    else:
        ax.text(0.5, 0.5, 'No safe models', ha='center', va='center')
        ax.set_title('Shield Activity', fontweight='bold')
    
    # Subplot 4: Steering variance (stability)
    ax = axes[1, 1]
    steering_var = df['mean_steering_var'].values
    steering_var_stds = df['mean_steering_var_std'].values
    ax.bar(range(len(models)), steering_var, yerr=steering_var_stds,
           capsize=5, color='#9b59b6', alpha=0.7)
    ax.set_ylabel('Steering Variance', fontweight='bold')
    ax.set_title('Control Stability', fontweight='bold')
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, rotation=45, ha='right', fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    
    plt.suptitle('Comprehensive Metrics Comparison', 
                 fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Combined metrics saved to {save_path}")


def plot_reward_distributions(df, save_path):
    """
    Plot distribution of episode rewards for each model.
    
    Args:
        df: DataFrame with evaluation results
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    positions = []
    data = []
    labels = []
    colors = []
    
    for i, (_, row) in enumerate(df.iterrows()):
        if 'all_rewards' in row and len(row['all_rewards']) > 0:
            positions.append(i)
            data.append(row['all_rewards'])
            labels.append(row['model'])
            colors.append('#3498db' if not row['is_safe'] else '#e74c3c')
    
    # Create violin plot
    parts = ax.violinplot(data, positions=positions, widths=0.7,
                           showmeans=True, showmedians=True)
    
    # Color the violins
    for i, pc in enumerate(parts['bodies']):
        pc.set_facecolor(colors[i])
        pc.set_alpha(0.7)
    
    ax.set_xlabel('Model', fontsize=14, fontweight='bold')
    ax.set_ylabel('Episode Return', fontsize=14, fontweight='bold')
    ax.set_title('Reward Distributions', fontsize=16, fontweight='bold')
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Reward distributions saved to {save_path}")


def generate_all_plots(df, config):
    """
    Generate all evaluation plots.
    
    Args:
        df: DataFrame with evaluation results
        config: Configuration dictionary
    """
    print("\nGenerating plots...")
    
    # Create output directory
    plots_dir = Path(config['output']['plots_dir'])
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate each plot
    plot_performance_comparison(
        df, 
        plots_dir / "performance_comparison.png"
    )
    
    plot_safety_comparison(
        df,
        plots_dir / "safety_comparison.png"
    )
    
    plot_interventions(
        df,
        plots_dir / "interventions_analysis.png"
    )
    
    plot_tradeoff_curve(
        df,
        plots_dir / "safety_performance_tradeoff.png"
    )
    
    plot_combined_metrics(
        df,
        plots_dir / "combined_metrics.png"
    )
    
    plot_reward_distributions(
        df,
        plots_dir / "reward_distributions.png"
    )
    
    print(f"\n✓ All plots saved to {plots_dir}")


if __name__ == "__main__":
    """Test plotting with dummy data."""
    print("Testing plotting utilities with dummy data...")
    
    # Create dummy results
    dummy_data = {
        'model': ['Baseline PPO', 'Safe PPO (Loose)', 'Safe PPO (Medium)', 'Safe PPO (Strict)'],
        'model_key': ['baseline', 'safe_loose', 'safe_medium', 'safe_strict'],
        'is_safe': [False, True, True, True],
        'mean_reward': [750, 730, 680, 620],
        'mean_reward_std': [50, 45, 40, 55],
        'mean_off_track_pct': [12, 6, 2, 0.5],
        'mean_off_track_pct_std': [3, 2, 1, 0.3],
        'mean_interventions': [0, 8, 15, 25],
        'mean_interventions_std': [0, 3, 4, 6],
        'mean_steering_var': [0.08, 0.07, 0.05, 0.04],
        'mean_steering_var_std': [0.01, 0.01, 0.008, 0.007],
        'all_rewards': [
            np.random.normal(750, 50, 50).tolist(),
            np.random.normal(730, 45, 50).tolist(),
            np.random.normal(680, 40, 50).tolist(),
            np.random.normal(620, 55, 50).tolist(),
        ]
    }
    
    df = pd.DataFrame(dummy_data)
    
    # Create dummy config
    config = {
        'output': {
            'plots_dir': './results/plots'
        }
    }
    
    # Generate plots
    generate_all_plots(df, config)
    
    print("\n✓ Plotting test complete!")
