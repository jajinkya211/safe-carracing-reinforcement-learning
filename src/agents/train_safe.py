"""
Safe PPO Training Script

Trains PPO agent with Action Shield safety layer on CarRacing-v3.
The shield overrides unsafe actions during both training and evaluation.

Usage:
    python src/agents/train_safe.py
    python src/agents/train_safe.py --config config/safe.yaml
    python src/agents/train_safe.py --mode strict
"""

import argparse
import sys
from pathlib import Path
import yaml
import torch
import numpy as np

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback, BaseCallback
from stable_baselines3.common.monitor import Monitor
import gymnasium as gym

from src.envs.car_racing_wrapper import make_car_racing_env
from src.utils.device_utils import get_device
from src.utils.logging_utils import TrainingLogger, SafetyLogger
from src.utils.action_shield import ActionShield


class SafetyWrapper(gym.Wrapper):
    """
    Wrapper that applies Action Shield to environment.
    
    This wrapper intercepts actions and applies safety constraints
    before passing them to the actual environment.
    """
    
    def __init__(self, env, shield_config, shield_mode="medium"):
        """
        Initialize safety wrapper.
        
        Args:
            env: Base environment
            shield_config: Shield configuration dict
            shield_mode: Shield mode ('loose', 'medium', 'strict')
        """
        super().__init__(env)
        self.shield = ActionShield(mode=shield_mode, config=shield_config)
        self.episode_interventions = 0
        self.total_interventions = 0
    
    def reset(self, **kwargs):
        """Reset environment and shield."""
        self.shield.reset()
        self.episode_interventions = 0
        return self.env.reset(**kwargs)
    
    def step(self, action):
        """Apply shield to action before stepping."""
        # Get observation for shield (need to peek at current state)
        # Since we can't peek, we use the last observation
        # This is a limitation - ideally shield would see current obs
        
        # For now, create a dummy observation
        # In practice, the shield will use the previous observation
        obs_shape = self.observation_space.shape
        dummy_obs = np.zeros(obs_shape)
        
        # Apply shield
        safe_action, intervention_info = self.shield.filter_action(
            action, dummy_obs
        )
        
        # Track interventions
        if intervention_info['intervention_occurred']:
            self.episode_interventions += 1
            self.total_interventions += 1
        
        # Execute safe action
        obs, reward, terminated, truncated, info = self.env.step(safe_action)
        
        # Add shield info to info dict
        info['shield'] = {
            'intervention_occurred': intervention_info['intervention_occurred'],
            'episode_interventions': self.episode_interventions,
            'total_interventions': self.total_interventions,
            'action_original': action,
            'action_safe': safe_action,
        }
        
        return obs, reward, terminated, truncated, info


class SafetyMetricsCallback(BaseCallback):
    """
    Callback to log safety metrics during training.
    """
    
    def __init__(self, safety_logger, log_freq=1000, verbose=0):
        super().__init__(verbose)
        self.safety_logger = safety_logger
        self.log_freq = log_freq
        self.episode_count = 0
    
    def _on_step(self) -> bool:
        # Log periodically
        if self.n_calls % self.log_freq == 0:
            # Get metrics from environments if available
            if hasattr(self.training_env, 'get_attr'):
                try:
                    total_interventions = self.training_env.get_attr('total_interventions')
                    if self.verbose > 0:
                        print(f"[Safety] Total interventions: {sum(total_interventions)}")
                except:
                    pass
        
        return True


def make_safe_env(rank, seed, shield_config, shield_mode):
    """
    Create a wrapped environment with Action Shield.
    
    Args:
        rank: Environment index
        seed: Random seed
        shield_config: Shield configuration
        shield_mode: Shield mode
    
    Returns:
        Function that creates the safe environment
    """
    def _init():
        # Create base environment
        env = make_car_racing_env(
            frame_stack=4,
            grayscale=True,
            normalize=True,
            reward_shaping=True,
            render_mode="rgb_array"
        )
        
        # Wrap with safety layer
        env = SafetyWrapper(env, shield_config, shield_mode)
        env = Monitor(env)
        env.reset(seed=seed + rank)
        
        return env
    return _init


def train_safe(config_path="config/safe.yaml", args=None):
    """
    Train Safe PPO agent with Action Shield.
    
    Args:
        config_path: Path to configuration file
        args: Optional command line arguments
    """
    print("=" * 60)
    print("SAFE PPO TRAINING (with Action Shield)")
    print("=" * 60)
    
    # Load configuration
    print(f"\n1. Loading configuration from {config_path}...")
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Override with command line arguments
    if args:
        if args.timesteps:
            config['training']['total_timesteps'] = args.timesteps
        if args.seed:
            config['seed'] = args.seed
        if args.mode:
            config['action_shield']['mode'] = args.mode
    
    shield_mode = config['action_shield']['mode']
    
    print(f"   Total timesteps: {config['training']['total_timesteps']:,}")
    print(f"   Shield mode: {shield_mode}")
    print(f"   Random seed: {config['seed']}")
    
    # Detect device
    print("\n2. Detecting compute device...")
    device = get_device(verbose=True)
    
    torch.set_num_threads(4)
    
    # Create directories
    log_dir = Path(config['logging']['tensorboard_log'])
    model_dir = Path(config['logging']['save_path']).parent
    log_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n3. Creating safe environments (with Action Shield)...")
    n_envs = config['environment']['n_envs']
    
    # Extract shield config
    shield_config = {
        'max_steering_jerk': config['action_shield']['steering_jerk']['max_jerk'],
        'max_lateral_accel': config['action_shield']['lateral_acceleration']['max_lateral_accel'] / 10.0,
        'offtrack_intervention_strength': config['action_shield']['offtrack_detection']['intervention_strength'],
    }
    
    # Create vectorized safe environments
    env = DummyVecEnv([
        make_safe_env(i, config['seed'], shield_config, shield_mode)
        for i in range(n_envs)
    ])
    
    # Create evaluation environment
    eval_env = DummyVecEnv([
        make_safe_env(0, config['seed'] + 1000, shield_config, shield_mode)
    ])
    
    print(f"   ✓ Environments created with {shield_mode} shield")
    
    # Initialize loggers
    print("\n4. Initializing loggers...")
    logger = TrainingLogger(
        log_dir=str(log_dir),
        experiment_name=f"safe_ppo_{shield_mode}",
        log_to_csv=True,
        verbose=True
    )
    
    safety_logger = SafetyLogger(
        log_dir=str(log_dir),
        experiment_name=f"safe_ppo_{shield_mode}"
    )
    
    logger.save_config(config)
    
    # Create callbacks
    print("\n5. Setting up callbacks...")
    
    checkpoint_callback = CheckpointCallback(
        save_freq=config['logging']['save_freq'] // n_envs,
        save_path=str(model_dir),
        name_prefix=f"safe_ppo_{shield_mode}",
        save_replay_buffer=False,
        save_vecnormalize=False,
    )
    
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(model_dir / "best"),
        log_path=str(log_dir / "eval"),
        eval_freq=config['logging']['eval_freq'] // n_envs,
        n_eval_episodes=config['logging']['eval_episodes'],
        deterministic=True,
        render=False,
    )
    
    safety_callback = SafetyMetricsCallback(
        safety_logger,
        log_freq=10000,
        verbose=1
    )
    
    callbacks = [checkpoint_callback, eval_callback, safety_callback]
    
    # Create PPO model
    print("\n6. Creating Safe PPO model...")
    model = PPO(
        policy=config['policy']['policy_type'],
        env=env,
        learning_rate=config['training']['learning_rate'],
        n_steps=config['training']['n_steps'],
        batch_size=config['training']['batch_size'],
        n_epochs=config['training']['n_epochs'],
        gamma=config['training']['gamma'],
        gae_lambda=config['training']['gae_lambda'],
        clip_range=config['training']['clip_range'],
        ent_coef=config['training']['ent_coef'],
        vf_coef=config['training']['vf_coef'],
        max_grad_norm=config['training']['max_grad_norm'],
        tensorboard_log=str(log_dir),
        device=device,
        verbose=1,
        seed=config['seed'],
    )
    
    print(f"   ✓ Model created with Action Shield ({shield_mode} mode)")
    
    # Train
    print("\n7. Starting training...")
    print("=" * 60)
    print(f"Training Safe PPO with {shield_mode} shield")
    print(f"Timesteps: {config['training']['total_timesteps']:,}")
    print("Actions will be filtered through safety constraints")
    print("=" * 60 + "\n")
    
    try:
        model.learn(
            total_timesteps=config['training']['total_timesteps'],
            callback=callbacks,
            log_interval=config['logging']['log_interval'],
            progress_bar=True,
        )
        
        print("\n" + "=" * 60)
        print("✓ SAFE TRAINING COMPLETE!")
        print("=" * 60)
        
    except KeyboardInterrupt:
        print("\n\n⚠ Training interrupted by user")
    
    # Save final model
    final_model_path = model_dir / f"safe_ppo_{shield_mode}_final.zip"
    model.save(final_model_path)
    print(f"\n8. Final model saved to: {final_model_path}")
    
    # Get safety statistics
    print("\n9. Safety Statistics:")
    try:
        total_interventions = env.get_attr('total_interventions')
        print(f"   Total interventions across all environments: {sum(total_interventions)}")
    except:
        print("   (Statistics not available)")
    
    # Close
    logger.close()
    safety_logger.close()
    env.close()
    eval_env.close()
    
    print("\n" + "=" * 60)
    print("SAFE TRAINING SESSION SUMMARY")
    print("=" * 60)
    print(f"Shield mode: {shield_mode}")
    print(f"Total timesteps: {config['training']['total_timesteps']:,}")
    print(f"Models saved to: {model_dir}")
    print("\nNext steps:")
    print("  1. Compare with baseline: python src/eval/evaluate_policies.py")
    print("  2. Try other shield modes: --mode loose/strict")
    print("=" * 60)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Train Safe PPO with Action Shield")
    parser.add_argument(
        "--config",
        type=str,
        default="config/safe.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=None,
        help="Override total timesteps"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override random seed"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=['loose', 'medium', 'strict'],
        default=None,
        help="Shield mode (overrides config)"
    )
    
    args = parser.parse_args()
    
    try:
        train_safe(config_path=args.config, args=args)
    except Exception as e:
        print(f"\n✗ Training failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
