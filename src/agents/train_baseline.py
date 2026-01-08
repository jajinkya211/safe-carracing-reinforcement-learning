"""
Baseline PPO Training Script

Trains a vanilla PPO agent on CarRacing-v3 without safety constraints.
This serves as the baseline for comparison with Safe PPO.

Usage:
    python src/agents/train_baseline.py
    python src/agents/train_baseline.py --config config/baseline.yaml
    python src/agents/train_baseline.py --timesteps 1000000  # Quick test
"""

import argparse
import sys
from pathlib import Path
import yaml
import torch

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor

from src.envs.car_racing_wrapper import make_car_racing_env
from src.utils.device_utils import get_device
from src.utils.logging_utils import TrainingLogger


def load_config(config_path):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def make_env(rank, seed=0):
    """
    Create a wrapped CarRacing environment.
    
    Args:
        rank: Index of the environment
        seed: Random seed
    
    Returns:
        Function that creates the environment
    """
    def _init():
        env = make_car_racing_env(
            frame_stack=4,
            grayscale=True,
            normalize=True,
            reward_shaping=True,
            render_mode="rgb_array"
        )
        env = Monitor(env)
        env.reset(seed=seed + rank)
        return env
    return _init


def train_baseline(config_path="config/baseline.yaml", args=None):
    """
    Train baseline PPO agent.
    
    Args:
        config_path: Path to configuration file
        args: Optional command line arguments
    """
    print("=" * 60)
    print("BASELINE PPO TRAINING")
    print("=" * 60)
    
    # Load configuration
    print(f"\n1. Loading configuration from {config_path}...")
    config = load_config(config_path)
    
    # Override with command line arguments
    if args:
        if args.timesteps:
            config['training']['total_timesteps'] = args.timesteps
        if args.seed:
            config['seed'] = args.seed
    
    print(f"   Total timesteps: {config['training']['total_timesteps']:,}")
    print(f"   Learning rate: {config['training']['learning_rate']}")
    print(f"   Batch size: {config['training']['batch_size']}")
    print(f"   Random seed: {config['seed']}")
    
    # Detect device
    print("\n2. Detecting compute device...")
    device = get_device(verbose=True)
    
    # Set PyTorch device
    torch.set_num_threads(4)  # Limit CPU threads
    
    # Create directories
    log_dir = Path(config['logging']['tensorboard_log'])
    model_dir = Path(config['logging']['save_path']).parent
    log_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n3. Creating environments...")
    n_envs = config['environment']['n_envs']
    print(f"   Number of parallel environments: {n_envs}")
    
    # Create vectorized environments
    env = DummyVecEnv([make_env(i, config['seed']) for i in range(n_envs)])
    
    # Create evaluation environment
    eval_env = DummyVecEnv([make_env(0, config['seed'] + 1000)])
    
    print(f"   ✓ Environments created")
    print(f"   Observation space: {env.observation_space}")
    print(f"   Action space: {env.action_space}")
    
    # Initialize logger
    print("\n4. Initializing logger...")
    logger = TrainingLogger(
        log_dir=str(log_dir),
        experiment_name="baseline_ppo",
        log_to_csv=True,
        verbose=True
    )
    logger.save_config(config)
    
    # Create callbacks
    print("\n5. Setting up callbacks...")
    
    # Checkpoint callback (save model periodically)
    checkpoint_callback = CheckpointCallback(
        save_freq=config['logging']['save_freq'] // n_envs,  # Adjust for vectorized envs
        save_path=str(model_dir),
        name_prefix="baseline_ppo",
        save_replay_buffer=False,
        save_vecnormalize=False,
    )
    
    # Evaluation callback
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(model_dir / "best"),
        log_path=str(log_dir / "eval"),
        eval_freq=config['logging']['eval_freq'] // n_envs,
        n_eval_episodes=config['logging']['eval_episodes'],
        deterministic=True,
        render=False,
    )
    
    callbacks = [checkpoint_callback, eval_callback]
    
    print(f"   ✓ Checkpoint callback: save every {config['logging']['save_freq']:,} steps")
    print(f"   ✓ Eval callback: evaluate every {config['logging']['eval_freq']:,} steps")
    
    # Create PPO model
    print("\n6. Creating PPO model...")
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
    
    print(f"   ✓ Model created on device: {device}")
    print(f"   Policy: {config['policy']['policy_type']}")
    print(f"   Total parameters: {sum(p.numel() for p in model.policy.parameters()):,}")
    
    # Train
    print("\n7. Starting training...")
    print("=" * 60)
    print(f"Training for {config['training']['total_timesteps']:,} timesteps")
    print("This may take 8-12 hours on GPU, longer on CPU")
    print("Monitor progress with: tensorboard --logdir " + str(log_dir))
    print("=" * 60 + "\n")
    
    try:
        model.learn(
            total_timesteps=config['training']['total_timesteps'],
            callback=callbacks,
            log_interval=config['logging']['log_interval'],
            progress_bar=True,
        )
        
        print("\n" + "=" * 60)
        print("✓ TRAINING COMPLETE!")
        print("=" * 60)
        
    except KeyboardInterrupt:
        print("\n\n⚠ Training interrupted by user")
    
    # Save final model
    final_model_path = model_dir / "baseline_ppo_final.zip"
    model.save(final_model_path)
    print(f"\n8. Final model saved to: {final_model_path}")
    
    # Close logger
    logger.close()
    
    # Close environments
    env.close()
    eval_env.close()
    
    print("\n" + "=" * 60)
    print("TRAINING SESSION SUMMARY")
    print("=" * 60)
    print(f"Total timesteps: {config['training']['total_timesteps']:,}")
    print(f"Device used: {device}")
    print(f"Logs saved to: {log_dir}")
    print(f"Models saved to: {model_dir}")
    print("\nNext steps:")
    print("  1. Review training curves: tensorboard --logdir " + str(log_dir))
    print("  2. Evaluate model: python src/eval/evaluate_policies.py")
    print("  3. Train safe version: python src/agents/train_safe.py")
    print("=" * 60)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Train baseline PPO agent")
    parser.add_argument(
        "--config",
        type=str,
        default="config/baseline.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=None,
        help="Override total timesteps (for quick tests)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override random seed"
    )
    
    args = parser.parse_args()
    
    try:
        train_baseline(config_path=args.config, args=args)
    except Exception as e:
        print(f"\n✗ Training failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
