"""
Policy Evaluation Script

Comprehensive evaluation and comparison of baseline vs safe PPO agents.
Computes multiple metrics and generates comparison plots.

Usage:
    python src/eval/evaluate_policies.py
    python src/eval/evaluate_policies.py --config config/eval.yaml
    python src/eval/evaluate_policies.py --episodes 20 --seeds 10
"""

import argparse
import sys
from pathlib import Path
import yaml
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch

sys.path.append(str(Path(__file__).parent.parent.parent))

from stable_baselines3 import PPO
from src.envs.car_racing_wrapper import make_car_racing_env
from src.utils.device_utils import get_device
from src.utils.action_shield import ActionShield


def load_config(config_path):
    """Load evaluation configuration."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def evaluate_model(
    model_path,
    n_episodes=10,
    seed=42,
    deterministic=True,
    shield=None,
    verbose=True
):
    """
    Evaluate a trained model.
    
    Args:
        model_path: Path to saved model
        n_episodes: Number of episodes to evaluate
        seed: Random seed
        deterministic: Use deterministic policy
        shield: Optional ActionShield for safe evaluation
        verbose: Print progress
    
    Returns:
        Dictionary of metrics
    """
    # Load model
    model = PPO.load(model_path)
    
    # Create environment
    env = make_car_racing_env(
        frame_stack=4,
        grayscale=True,
        normalize=True,
        reward_shaping=False,  # Use raw rewards for fair comparison
        render_mode="rgb_array"
    )
    
    # Episode metrics
    episode_rewards = []
    episode_lengths = []
    off_track_percentages = []
    interventions_per_episode = []
    steering_variances = []
    
    # Run episodes
    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed + ep)
        episode_reward = 0
        episode_length = 0
        #off_track_steps = 0
        interventions = 0
        steering_actions = []
        
        if shield:
            shield.reset()
        
        done = False
        while not done:
            # Get action from policy
            action, _ = model.predict(obs, deterministic=deterministic)
            
            # Apply shield if provided
            if shield:
                safe_action, shield_info = shield.filter_action(action, obs)
                if shield_info['intervention_occurred']:
                    interventions += 1
                action = safe_action
            
            # Step environment
            obs, reward, terminated, truncated, info = env.step(action)
            
            # Track metrics
            episode_reward += reward
            episode_length += 1
            steering_actions.append(action[0])
            
            
            
            done = terminated or truncated
        
        # Compute episode metrics
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        # Use final off_track_pct from wrapper
        final_off_track_pct = info.get('wrapper', {}).get('off_track_pct', 0.0)
        off_track_percentages.append(final_off_track_pct)
        interventions_per_episode.append(interventions)
        steering_variances.append(np.var(steering_actions))
        
        if verbose and (ep + 1) % 5 == 0:
            print(f"  Episode {ep + 1}/{n_episodes}: "
                  f"Reward={episode_reward:.1f}, "
                  f"Length={episode_length}, "
                  f"Off-track={off_track_percentages[-1]:.1f}%")
    
    env.close()
    
    # Aggregate metrics
    metrics = {
        'episode_rewards': episode_rewards,
        'mean_reward': np.mean(episode_rewards),
        'std_reward': np.std(episode_rewards),
        'median_reward': np.median(episode_rewards),
        'min_reward': np.min(episode_rewards),
        'max_reward': np.max(episode_rewards),
        
        'mean_length': np.mean(episode_lengths),
        'std_length': np.std(episode_lengths),
        
        'mean_off_track_pct': np.mean(off_track_percentages),
        'std_off_track_pct': np.std(off_track_percentages),
        
        'mean_interventions': np.mean(interventions_per_episode),
        'std_interventions': np.std(interventions_per_episode),
        'total_interventions': np.sum(interventions_per_episode),
        
        'mean_steering_var': np.mean(steering_variances),
        'std_steering_var': np.std(steering_variances),
    }
    
    return metrics


def evaluate_all_models(config):
    """
    Evaluate all models specified in config.
    
    Args:
        config: Evaluation configuration dict
    
    Returns:
        DataFrame with all results
    """
    print("=" * 60)
    print("EVALUATING ALL MODELS")
    print("=" * 60)
    
    device = get_device(verbose=False)
    print(f"Using device: {device}\n")
    
    results = []
    
    # Get evaluation settings
    n_seeds = config['evaluation']['num_seeds']
    episodes_per_seed = config['evaluation']['episodes_per_seed']
    deterministic = config['evaluation']['deterministic']
    
    # Evaluate each model
    for model_key, model_info in config['models'].items():
        model_path = Path(model_info['path'])
        model_name = model_info['name']
        
        print(f"\nEvaluating: {model_name}")
        print(f"  Model path: {model_path}")
        
        # Check if model exists
        if not model_path.exists():
            print(f"  ⚠ Model not found, skipping...")
            continue
        
        # Determine if this is a safe model (needs shield for eval)
        is_safe_model = 'safe' in model_key.lower()
        shield = None
        
        if is_safe_model:
            # Extract shield mode from model key
            if 'loose' in model_key:
                shield = ActionShield(mode='loose')
            elif 'strict' in model_key:
                shield = ActionShield(mode='strict')
            else:
                shield = ActionShield(mode='medium')
            print(f"  Using Action Shield: {shield.mode} mode")
        
        # Evaluate across multiple seeds
        print(f"  Running {n_seeds} seeds × {episodes_per_seed} episodes...")
        
        seed_metrics = []
        for seed_idx in range(n_seeds):
            seed = config.get('random_seed', 42) + seed_idx * 100
            
            metrics = evaluate_model(
                model_path=model_path,
                n_episodes=episodes_per_seed,
                seed=seed,
                deterministic=deterministic,
                shield=shield,
                verbose=False
            )
            
            seed_metrics.append(metrics)
        
        # Aggregate across seeds
        aggregated = {
            'model': model_name,
            'model_key': model_key,
            'is_safe': is_safe_model,
        }
        
        # Compute mean and std across seeds
        for key in ['mean_reward', 'mean_off_track_pct', 'mean_interventions', 'mean_steering_var']:
            values = [m[key] for m in seed_metrics]
            aggregated[key] = np.mean(values)
            aggregated[f'{key}_std'] = np.std(values)
        
        # Store all episode rewards for later analysis
        all_rewards = []
        for m in seed_metrics:
            all_rewards.extend(m['episode_rewards'])
        aggregated['all_rewards'] = all_rewards
        
        results.append(aggregated)
        
        # Print summary
        print(f"  ✓ Complete!")
        print(f"    Mean reward: {aggregated['mean_reward']:.1f} ± {aggregated['mean_reward_std']:.1f}")
        print(f"    Off-track: {aggregated['mean_off_track_pct']:.1f}% ± {aggregated['mean_off_track_pct_std']:.1f}%")
        if is_safe_model:
            print(f"    Interventions: {aggregated['mean_interventions']:.1f} ± {aggregated['mean_interventions_std']:.1f}")
    
    # Convert to DataFrame
    df = pd.DataFrame(results)
    
    return df


def save_results(df, config):
    """Save evaluation results to CSV."""
    results_dir = Path(config['output']['results_dir'])
    results_dir.mkdir(parents=True, exist_ok=True)
    
    csv_path = results_dir / config['output']['metrics_csv'].split('/')[-1]
    
    # Prepare DataFrame for saving (exclude list columns)
    df_save = df.drop(columns=['all_rewards'], errors='ignore')
    df_save.to_csv(csv_path, index=False)
    
    print(f"\n✓ Results saved to: {csv_path}")
    
    return csv_path


def print_comparison_table(df):
    """Print a formatted comparison table."""
    print("\n" + "=" * 60)
    print("COMPARISON TABLE")
    print("=" * 60)
    
    print(f"\n{'Model':<30} {'Reward':<15} {'Off-track %':<15} {'Interventions':<15}")
    print("-" * 75)
    
    for _, row in df.iterrows():
        reward_str = f"{row['mean_reward']:.1f} ± {row['mean_reward_std']:.1f}"
        offtrack_str = f"{row['mean_off_track_pct']:.1f} ± {row['mean_off_track_pct_std']:.1f}"
        
        if row['is_safe']:
            interv_str = f"{row['mean_interventions']:.1f} ± {row['mean_interventions_std']:.1f}"
        else:
            interv_str = "N/A"
        
        print(f"{row['model']:<30} {reward_str:<15} {offtrack_str:<15} {interv_str:<15}")
    
    print("=" * 75)


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description="Evaluate trained policies")
    parser.add_argument(
        "--config",
        type=str,
        default="config/eval.yaml",
        help="Path to evaluation config"
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="Override episodes per seed"
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=None,
        help="Override number of seeds"
    )
    
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Override if provided
    if args.episodes:
        config['evaluation']['episodes_per_seed'] = args.episodes
    if args.seeds:
        config['evaluation']['num_seeds'] = args.seeds
    
    # Evaluate all models
    df = evaluate_all_models(config)
    
    # Print comparison
    print_comparison_table(df)
    
    # Save results
    csv_path = save_results(df, config)
    
    # Generate plots
    print("\nGenerating plots...")
    try:
        from src.utils.plotting import generate_all_plots
        generate_all_plots(df, config)
        print("✓ Plots generated successfully")
    except Exception as e:
        print(f"⚠ Could not generate plots: {e}")
    
    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE!")
    print("=" * 60)
    print(f"\nResults saved to: {csv_path}")
    print(f"Plots saved to: {config['output']['plots_dir']}")
    print("\nNext steps:")
    print("  1. Review plots in results/plots/")
    print("  2. Analyze tradeoffs between safety and performance")
    print("  3. Run ablation studies if needed")
    print("=" * 60)


if __name__ == "__main__":
    main()
