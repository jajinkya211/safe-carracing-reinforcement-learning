"""
Logging Utilities for Training Monitoring

Provides functions for:
- Training progress logging
- TensorBoard integration
- CSV metrics logging
- Episode statistics tracking
- Model checkpointing

Usage:
    from src.utils.logging_utils import TrainingLogger
    logger = TrainingLogger(log_dir="./logs/baseline")
"""

import os
import csv
import json
import time
from pathlib import Path
from datetime import datetime
import numpy as np
from typing import Dict, Any, Optional


class TrainingLogger:
    """
    Comprehensive logging for RL training.
    
    Features:
    - Episode statistics tracking
    - CSV metrics export
    - TensorBoard integration (via SB3)
    - Training progress monitoring
    - Model checkpoint tracking
    """
    
    def __init__(
        self,
        log_dir: str,
        experiment_name: str = "training",
        log_to_csv: bool = True,
        verbose: bool = True
    ):
        """
        Initialize the training logger.
        
        Args:
            log_dir: Directory for log files
            experiment_name: Name of the experiment
            log_to_csv: Whether to log metrics to CSV
            verbose: Whether to print to console
        """
        self.log_dir = Path(log_dir)
        self.experiment_name = experiment_name
        self.log_to_csv = log_to_csv
        self.verbose = verbose
        
        # Create log directory
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize CSV logging
        if self.log_to_csv:
            self.csv_path = self.log_dir / f"{experiment_name}_metrics.csv"
            self.csv_file = None
            self.csv_writer = None
            self._init_csv()
        
        # Training state
        self.start_time = time.time()
        self.episode_count = 0
        self.total_timesteps = 0
        
        # Episode statistics buffer
        self.episode_stats = []
        
        # Best model tracking
        self.best_mean_reward = -np.inf
        self.best_model_path = None
        
        if self.verbose:
            print(f"[Logger] Initialized in {self.log_dir}")
            print(f"[Logger] Experiment: {self.experiment_name}")
    
    def _init_csv(self):
        """Initialize CSV file for metrics logging."""
        # CSV headers
        headers = [
            'timestamp',
            'episode',
            'timesteps',
            'episode_reward',
            'episode_length',
            'mean_reward_100',
            'std_reward_100',
            'fps',
            'time_elapsed'
        ]
        
        # Open CSV file
        self.csv_file = open(self.csv_path, 'w', newline='')
        self.csv_writer = csv.DictWriter(self.csv_file, fieldnames=headers)
        self.csv_writer.writeheader()
        self.csv_file.flush()
    
    def log_episode(
        self,
        episode_reward: float,
        episode_length: int,
        timesteps: int,
        info: Optional[Dict[str, Any]] = None
    ):
        """
        Log statistics for a completed episode.
        
        Args:
            episode_reward: Total reward for the episode
            episode_length: Number of steps in the episode
            timesteps: Total timesteps so far
            info: Additional info dictionary
        """
        self.episode_count += 1
        self.total_timesteps = timesteps
        
        # Store episode stats
        self.episode_stats.append({
            'reward': episode_reward,
            'length': episode_length,
            'timesteps': timesteps,
            'timestamp': time.time()
        })
        
        # Compute rolling statistics (last 100 episodes)
        recent_rewards = [ep['reward'] for ep in self.episode_stats[-100:]]
        mean_reward = np.mean(recent_rewards)
        std_reward = np.std(recent_rewards)
        
        # Compute FPS
        time_elapsed = time.time() - self.start_time
        fps = timesteps / time_elapsed if time_elapsed > 0 else 0
        
        # Update best model
        if mean_reward > self.best_mean_reward:
            self.best_mean_reward = mean_reward
        
        # Console logging
        if self.verbose and self.episode_count % 10 == 0:
            print(f"[Episode {self.episode_count}] "
                  f"Reward: {episode_reward:.2f} | "
                  f"Length: {episode_length} | "
                  f"Mean(100): {mean_reward:.2f} ± {std_reward:.2f} | "
                  f"FPS: {fps:.1f}")
        
        # CSV logging
        if self.log_to_csv and self.csv_writer:
            row = {
                'timestamp': datetime.now().isoformat(),
                'episode': self.episode_count,
                'timesteps': timesteps,
                'episode_reward': episode_reward,
                'episode_length': episode_length,
                'mean_reward_100': mean_reward,
                'std_reward_100': std_reward,
                'fps': fps,
                'time_elapsed': time_elapsed
            }
            self.csv_writer.writerow(row)
            self.csv_file.flush()
    
    def log_training_step(
        self,
        timesteps: int,
        metrics: Dict[str, float]
    ):
        """
        Log metrics for a training step.
        
        Args:
            timesteps: Current timestep
            metrics: Dictionary of metrics to log
        """
        if self.verbose and timesteps % 10000 == 0:
            metrics_str = " | ".join([f"{k}: {v:.4f}" for k, v in metrics.items()])
            print(f"[Timestep {timesteps}] {metrics_str}")
    
    def log_evaluation(
        self,
        mean_reward: float,
        std_reward: float,
        timesteps: int,
        n_eval_episodes: int = 10
    ):
        """
        Log evaluation results.
        
        Args:
            mean_reward: Mean evaluation reward
            std_reward: Standard deviation of evaluation reward
            timesteps: Current timestep
            n_eval_episodes: Number of evaluation episodes
        """
        if self.verbose:
            print(f"\n{'=' * 60}")
            print(f"[Evaluation @ {timesteps} steps]")
            print(f"  Episodes: {n_eval_episodes}")
            print(f"  Mean reward: {mean_reward:.2f} ± {std_reward:.2f}")
            if mean_reward > self.best_mean_reward:
                print(f"  ✓ New best reward! (previous: {self.best_mean_reward:.2f})")
                self.best_mean_reward = mean_reward
            print(f"{'=' * 60}\n")
    
    def log_model_save(
        self,
        model_path: str,
        timesteps: int,
        is_best: bool = False
    ):
        """
        Log model checkpoint save.
        
        Args:
            model_path: Path where model was saved
            timesteps: Current timestep
            is_best: Whether this is the best model so far
        """
        if is_best:
            self.best_model_path = model_path
        
        if self.verbose:
            marker = "★ BEST" if is_best else "✓"
            print(f"[{marker}] Model saved: {model_path} (@ {timesteps} steps)")
    
    def get_episode_statistics(self, last_n: int = 100) -> Dict[str, float]:
        """
        Get statistics for the last N episodes.
        
        Args:
            last_n: Number of recent episodes to include
        
        Returns:
            Dictionary of statistics
        """
        if not self.episode_stats:
            return {}
        
        recent_stats = self.episode_stats[-last_n:]
        rewards = [ep['reward'] for ep in recent_stats]
        lengths = [ep['length'] for ep in recent_stats]
        
        return {
            'mean_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'min_reward': np.min(rewards),
            'max_reward': np.max(rewards),
            'mean_length': np.mean(lengths),
            'std_length': np.std(lengths),
            'n_episodes': len(recent_stats)
        }
    
    def save_config(self, config: Dict[str, Any]):
        """
        Save experiment configuration to JSON.
        
        Args:
            config: Configuration dictionary
        """
        config_path = self.log_dir / f"{self.experiment_name}_config.json"
        
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        if self.verbose:
            print(f"[Logger] Config saved to {config_path}")
    
    def close(self):
        """Close logger and save final statistics."""
        if self.csv_file:
            self.csv_file.close()
        
        # Save final statistics
        final_stats = {
            'total_episodes': self.episode_count,
            'total_timesteps': self.total_timesteps,
            'training_time': time.time() - self.start_time,
            'best_mean_reward': self.best_mean_reward,
            'best_model_path': str(self.best_model_path) if self.best_model_path else None
        }
        
        stats_path = self.log_dir / f"{self.experiment_name}_final_stats.json"
        with open(stats_path, 'w') as f:
            json.dump(final_stats, f, indent=2)
        
        if self.verbose:
            print(f"\n[Logger] Training complete!")
            print(f"  Total episodes: {self.episode_count}")
            print(f"  Total timesteps: {self.total_timesteps}")
            print(f"  Training time: {final_stats['training_time'] / 3600:.2f} hours")
            print(f"  Best mean reward: {self.best_mean_reward:.2f}")
            print(f"  Logs saved to: {self.log_dir}")


class SafetyLogger:
    """
    Logger specifically for safety-related metrics.
    
    Tracks:
    - Shield interventions
    - Safety violations
    - Constraint activations
    """
    
    def __init__(
        self,
        log_dir: str,
        experiment_name: str = "safe_training"
    ):
        """
        Initialize safety logger.
        
        Args:
            log_dir: Directory for log files
            experiment_name: Name of the experiment
        """
        self.log_dir = Path(log_dir)
        self.experiment_name = experiment_name
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize intervention tracking
        self.intervention_csv_path = self.log_dir / f"{experiment_name}_interventions.csv"
        self._init_intervention_csv()
        
        # Episode-level tracking
        self.episode_interventions = []
    
    def _init_intervention_csv(self):
        """Initialize CSV for intervention logging."""
        headers = [
            'episode',
            'timestep',
            'intervention_type',
            'original_action',
            'modified_action',
            'constraint_value'
        ]
        
        self.intervention_file = open(self.intervention_csv_path, 'w', newline='')
        self.intervention_writer = csv.DictWriter(self.intervention_file, fieldnames=headers)
        self.intervention_writer.writeheader()
        self.intervention_file.flush()
    
    def log_intervention(
        self,
        episode: int,
        timestep: int,
        intervention_type: str,
        original_action: np.ndarray,
        modified_action: np.ndarray,
        constraint_value: float
    ):
        """
        Log a safety intervention.
        
        Args:
            episode: Current episode number
            timestep: Timestep within episode
            intervention_type: Type of intervention (e.g., 'off_track', 'steering_jerk')
            original_action: Original action from policy
            modified_action: Modified action after shield
            constraint_value: Value of the violated constraint
        """
        row = {
            'episode': episode,
            'timestep': timestep,
            'intervention_type': intervention_type,
            'original_action': str(original_action.tolist()),
            'modified_action': str(modified_action.tolist()),
            'constraint_value': constraint_value
        }
        
        self.intervention_writer.writerow(row)
        self.intervention_file.flush()
    
    def log_episode_safety(
        self,
        episode: int,
        total_interventions: int,
        interventions_by_type: Dict[str, int],
        off_track_percentage: float
    ):
        """
        Log episode-level safety statistics.
        
        Args:
            episode: Episode number
            total_interventions: Total number of interventions
            interventions_by_type: Dictionary of interventions by type
            off_track_percentage: Percentage of episode spent off-track
        """
        self.episode_interventions.append({
            'episode': episode,
            'total_interventions': total_interventions,
            'interventions_by_type': interventions_by_type,
            'off_track_percentage': off_track_percentage
        })
    
    def close(self):
        """Close safety logger."""
        if hasattr(self, 'intervention_file'):
            self.intervention_file.close()


if __name__ == "__main__":
    """Test the logging utilities."""
    print("Testing TrainingLogger...")
    
    # Create logger
    logger = TrainingLogger(
        log_dir="./logs/test",
        experiment_name="test_run",
        verbose=True
    )
    
    # Simulate training
    for episode in range(50):
        reward = np.random.randn() * 100 + 500  # Random reward around 500
        length = np.random.randint(100, 300)
        timesteps = episode * 200
        
        logger.log_episode(reward, length, timesteps)
        
        # Simulate periodic evaluation
        if episode % 10 == 0 and episode > 0:
            eval_mean = reward + np.random.randn() * 50
            eval_std = abs(np.random.randn() * 30)
            logger.log_evaluation(eval_mean, eval_std, timesteps)
    
    # Get final statistics
    stats = logger.get_episode_statistics(last_n=20)
    print("\nFinal Statistics (last 20 episodes):")
    for key, value in stats.items():
        print(f"  {key}: {value:.2f}")
    
    # Close logger
    logger.close()
    
    print("\n✓ TrainingLogger test complete!")
    print(f"  Check logs in: ./logs/test/")
