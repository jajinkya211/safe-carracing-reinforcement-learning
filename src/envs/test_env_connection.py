"""
CarRacing-v3 Environment Sanity Test

Tests:
1. Environment creation
2. Observation space and shape
3. Action space
4. Random action execution
5. Episode completion
6. Device compatibility

Run this script to verify your setup before training.
"""

import gymnasium as gym
import numpy as np
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.utils.device_utils import get_device, get_device_info


def test_environment_creation():
    """Test if CarRacing-v3 can be created successfully."""
    print("\n" + "=" * 60)
    print("TEST 1: Environment Creation")
    print("=" * 60)
    
    try:
        env = gym.make("CarRacing-v3", render_mode="rgb_array")
        print("✓ CarRacing-v3 environment created successfully")
        return env
    except Exception as e:
        print(f"✗ Failed to create environment: {e}")
        return None


def test_observation_space(env):
    """Test observation space properties."""
    print("\n" + "=" * 60)
    print("TEST 2: Observation Space")
    print("=" * 60)
    
    obs_space = env.observation_space
    print(f"  Observation space: {obs_space}")
    print(f"  Shape: {obs_space.shape}")
    print(f"  Dtype: {obs_space.dtype}")
    
    # Expected: Box(96, 96, 3) with dtype uint8
    if obs_space.shape == (96, 96, 3):
        print("✓ Observation shape is correct (96x96x3 RGB)")
        return True
    else:
        print(f"✗ Unexpected observation shape: {obs_space.shape}")
        return False


def test_action_space(env):
    """Test action space properties."""
    print("\n" + "=" * 60)
    print("TEST 3: Action Space")
    print("=" * 60)
    
    action_space = env.action_space
    print(f"  Action space: {action_space}")
    print(f"  Shape: {action_space.shape}")
    print(f"  Low: {action_space.low}")
    print(f"  High: {action_space.high}")
    
    # Expected: Box(3,) with continuous values
    # [steering, gas, brake]
    if action_space.shape == (3,):
        print("✓ Action space is correct (3D continuous)")
        print("  Action format: [steering (-1 to 1), gas (0 to 1), brake (0 to 1)]")
        return True
    else:
        print(f"✗ Unexpected action space shape: {action_space.shape}")
        return False


def test_random_episodes(env, num_episodes=3, max_steps=200):
    """Run random episodes to verify environment functionality."""
    print("\n" + "=" * 60)
    print(f"TEST 4: Random Episodes (n={num_episodes})")
    print("=" * 60)
    
    episode_returns = []
    episode_lengths = []
    
    for episode in range(num_episodes):
        obs, info = env.reset()
        episode_return = 0
        steps = 0
        
        for step in range(max_steps):
            # Random action
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            
            episode_return += reward
            steps += 1
            
            if terminated or truncated:
                break
        
        episode_returns.append(episode_return)
        episode_lengths.append(steps)
        
        print(f"  Episode {episode + 1}: "
              f"Return = {episode_return:.2f}, "
              f"Length = {steps} steps")
    
    print(f"\n  Average return: {np.mean(episode_returns):.2f} ± {np.std(episode_returns):.2f}")
    print(f"  Average length: {np.mean(episode_lengths):.1f} ± {np.std(episode_lengths):.1f}")
    print("✓ Random episodes completed successfully")
    
    return True


def test_observation_values(env):
    """Test observation value ranges."""
    print("\n" + "=" * 60)
    print("TEST 5: Observation Values")
    print("=" * 60)
    
    obs, _ = env.reset()
    
    print(f"  Observation dtype: {obs.dtype}")
    print(f"  Value range: [{obs.min()}, {obs.max()}]")
    print(f"  Mean: {obs.mean():.2f}")
    print(f"  Shape: {obs.shape}")
    
    # Check if values are in expected range (0-255 for uint8)
    if obs.dtype == np.uint8:
        if 0 <= obs.min() and obs.max() <= 255:
            print("✓ Observation values are in valid range [0, 255]")
            return True
    
    print("⚠ Observation values may need normalization for training")
    return True


def run_all_tests():
    """Run all environment tests."""
    print("\n" + "╔" + "=" * 58 + "╗")
    print("║" + " " * 10 + "CARRACING-V2 ENVIRONMENT SANITY TEST" + " " * 11 + "║")
    print("╚" + "=" * 58 + "╝")
    
    # First, test device detection
    print("\n" + "=" * 60)
    print("PRELIMINARY: Device Detection")
    print("=" * 60)
    device = get_device(verbose=True)
    print()
    
    # Test environment
    env = test_environment_creation()
    if env is None:
        print("\n✗ CRITICAL: Cannot create environment. Install dependencies:")
        print("  pip install gymnasium[box2d]")
        return False
    
    tests_passed = []
    
    tests_passed.append(test_observation_space(env))
    tests_passed.append(test_action_space(env))
    tests_passed.append(test_observation_values(env))
    tests_passed.append(test_random_episodes(env))
    
    env.close()
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    total_tests = len(tests_passed)
    passed_tests = sum(tests_passed)
    
    print(f"  Tests passed: {passed_tests}/{total_tests}")
    
    if all(tests_passed):
        print("\n✓ ALL TESTS PASSED!")
        print("  Your environment is ready for training.")
        print("\n  Next steps:")
        print("    1. Review the baseline config: config/baseline.yaml")
        print("    2. Train baseline PPO: python src/agents/train_baseline.py")
    else:
        print("\n✗ SOME TESTS FAILED")
        print("  Please fix the issues above before training.")
    
    print("=" * 60)
    
    return all(tests_passed)


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
