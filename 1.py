import pandas as pd
from scipy.stats import mannwhitneyu, ttest_ind
import numpy as np

# Load your ORIGINAL detailed metrics
df = pd.read_csv('results/detailed_metrics.csv')

# Get rewards by model
baseline = df[df['model_key'] == 'baseline']['reward'].values
medium = df[df['model_key'] == 'safe_medium']['reward'].values

print(f"Baseline: {baseline.mean():.1f} ± {baseline.std():.1f}")
print(f"Medium: {medium.mean():.1f} ± {medium.std():.1f}")

# Statistical tests
mw_stat, mw_p = mannwhitneyu(medium, baseline, alternative='two-sided')
t_stat, t_p = ttest_ind(medium, baseline)

# Cohen's d
pooled_std = np.sqrt((baseline.std()**2 + medium.std()**2) / 2)
cohens_d = (medium.mean() - baseline.mean()) / pooled_std

print(f"\nMann-Whitney p: {mw_p:.4f}")
print(f"t-test p: {t_p:.4f}")
print(f"Cohen's d: {cohens_d:.3f}")
print(f"Significant: {mw_p < 0.05}")