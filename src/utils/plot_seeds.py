import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def plot_per_seed_results(csv_path='results/metrics.csv'):
    """Plot per-seed breakdown to show consistency."""
    
    # Load your detailed results (you'll need to save seed info)
    # For now, simulate from your existing data
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    models = ['Baseline', 'Medium']
    colors = ['#3498db', '#e74c3c']
    
    # Plot each seed as a dot
    for i, model in enumerate(models):
        # You'll need to track which episodes came from which seed
        # For now, we split the 50 episodes into 5 groups of 10
        seed_means = []  # Calculate mean for each seed
        
        x_positions = [i + 0.8 + j*0.04 for j in range(5)]
        ax.scatter(x_positions, seed_means, 
                  color=colors[i], s=100, alpha=0.7, zorder=3)
    
    plt.savefig('results/plots/per_seed_consistency.png', dpi=300)
    print("✓ Per-seed plot saved")