"""
Comprehensive Validation Script for CarRacing Wrapper

Tests all wrapper functionality:
- Frame preprocessing correctness
- Frame stacking behavior
- Observation space compliance
- Reward shaping
- Off-track detection
- SB3 compatibility
- Performance benchmarks

Run this before training to ensure the wrapper works correctly.
"""

import sys
from pathlib import Path
import numpy as np
import time

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.envs.car_racing_wrapper import CarRacingWrapper, make_car_racing_env


def test_frame_preprocessing():
    """Test frame preprocessing functionality."""
    print("\n" + "=" * 60)
    print("TEST 1: Frame Preprocessing")
    print("=" * 60)
    
    # Test grayscale conversion
    print("\n  Testing grayscale conversion...")
    env_gray = make_car_racing_env(frame_stack=1, grayscale=True, normalize=False)
    obs, _ = env_gray.reset(seed=42)
    
    assert obs.shape == (96, 96, 1), f"Expected (96, 96, 1), got {obs.shape}"
    assert obs.dtype == np.uint8, f"Expected uint8, got {obs.dtype}"
    print(f"  ✓ Grayscale: shape={obs.shape}, dtype={obs.dtype}")
    env_gray.close()
    
    # Test RGB preservation
    print("\n  Testing RGB preservation...")
    env_rgb = make_car_racing_env(frame_stack=1, grayscale=False, normalize=False)
    obs, _ = env_rgb.reset(seed=42)
    
    assert obs.shape == (96, 96, 3), f"Expected (96, 96, 3), got {obs.shape}"
    assert obs.dtype == np.uint8, f"Expected uint8, got {obs.dtype}"
    print(f"  ✓ RGB: shape={obs.shape}, dtype={obs.dtype}")
    env_rgb.close()
    
    # Test normalization
    print("\n  Testing normalization...")
    env_norm = make_car_racing_env(frame_stack=1, grayscale=True, normalize=True)
    obs, _ = env_norm.reset(seed=42)
    
    assert obs.dtype == np.float32, f"Expected float32, got {obs.dtype}"
    assert 0.0 <= obs.min() <= 1.0, f"Min value {obs.min()} out of [0, 1]"
    assert 0.0 <= obs.max() <= 1.0, f"Max value {obs.max()} out of [0, 1]"
    print(f"  ✓ Normalized: dtype={obs.dtype}, range=[{obs.min():.3f}, {obs.max():.3f}]")
    env_norm.close()
    
    print("\n✓ All preprocessing tests passed!")
    return True


def test_frame_stacking():
    """Test frame stacking functionality."""
    print("\n" + "=" * 60)
    print("TEST 2: Frame Stacking")
    print("=" * 60)
    
    stack_sizes = [1, 4, 8]
    
    for stack_size in stack_sizes:
        print(f"\n  Testing stack_size={stack_size}...")
        env = make_car_racing_env(frame_stack=stack_size, grayscale=True, normalize=True)
        obs, _ = env.reset(seed=42)
        
        # Check observation shape
        expected_shape = (96, 96, stack_size)
        assert obs.shape == expected_shape, f"Expected {expected_shape}, got {obs.shape}"
        
        # Take a few steps and verify frames are updating
        obs_list = [obs.copy()]
        for _ in range(3):
            obs, _, _, _, _ = env.step(env.action_space.sample())
            obs_list.append(obs.copy())
        
        # Verify frames are different (environment is changing)
        diff = np.abs(obs_list[0] - obs_list[-1]).mean()
        assert diff > 0.001, f"Frames not updating properly (diff={diff})"
        
        print(f"  ✓ Stack size {stack_size}: shape={obs.shape}, frames updating properly")
        env.close()
    
    print("\n✓ All frame stacking tests passed!")
    return True


def test_observation_space():
    """Test observation space compliance."""
    print("\n" + "=" * 60)
    print("TEST 3: Observation Space Compliance")
    print("=" * 60)
    
    configs = [
        {"frame_stack": 4, "grayscale": True, "normalize": True},
        {"frame_stack": 4, "grayscale": False, "normalize": True},
        {"frame_stack": 1, "grayscale": True, "normalize": False},
    ]
    
    for i, config in enumerate(configs, 1):
        print(f"\n  Config {i}: {config}")
        env = make_car_racing_env(**config)
        
        # Check observation space
        obs_space = env.observation_space
        print(f"    Observation space: {obs_space}")
        
        # Generate observation
        obs, _ = env.reset(seed=42)
        
        # Verify observation is within space
        assert obs_space.contains(obs), "Observation not in observation space!"
        
        # Verify shape matches
        assert obs.shape == obs_space.shape, f"Shape mismatch: {obs.shape} vs {obs_space.shape}"
        
        # Verify bounds
        assert obs.min() >= obs_space.low.min(), "Observation below lower bound"
        assert obs.max() <= obs_space.high.max(), "Observation above upper bound"
        
        print(f"    ✓ Observation complies with space")
        env.close()
    
    print("\n✓ All observation space tests passed!")
    return True


def test_reward_shaping():
    """Test reward shaping functionality."""
    print("\n" + "=" * 60)
    print("TEST 4: Reward Shaping")
    print("=" * 60)
    
    # Test with reward shaping enabled
    print("\n  Testing with reward shaping enabled...")
    env_shaped = make_car_racing_env(frame_stack=4, reward_shaping=True)
    obs, _ = env_shaped.reset(seed=42)
    
    shaped_rewards = []
    original_rewards = []
    
    for _ in range(100):
        obs, reward, terminated, truncated, info = env_shaped.step(env_shaped.action_space.sample())
        shaped_rewards.append(reward)
        original_rewards.append(info['wrapper']['original_reward'])
        
        if terminated or truncated:
            break
    
    mean_shaped = np.mean(shaped_rewards)
    mean_original = np.mean(original_rewards)
    
    print(f"    Mean shaped reward: {mean_shaped:.3f}")
    print(f"    Mean original reward: {mean_original:.3f}")
    print(f"    ✓ Reward shaping active")
    env_shaped.close()
    
    # Test with reward shaping disabled
    print("\n  Testing with reward shaping disabled...")
    env_no_shape = make_car_racing_env(frame_stack=4, reward_shaping=False)
    obs, _ = env_no_shape.reset(seed=42)
    
    for _ in range(100):
        obs, reward, terminated, truncated, info = env_no_shape.step(env_no_shape.action_space.sample())
        
        # Verify reward equals original reward
        assert abs(reward - info['wrapper']['original_reward']) < 1e-6, "Reward shaping not disabled!"
        
        if terminated or truncated:
            break
    
    print(f"    ✓ Reward shaping correctly disabled")
    env_no_shape.close()
    
    print("\n✓ All reward shaping tests passed!")
    return True


def test_off_track_detection():
    """Test off-track detection functionality."""
    print("\n" + "=" * 60)
    print("TEST 5: Off-Track Detection")
    print("=" * 60)
    
    env = make_car_racing_env(frame_stack=4, grayscale=True)
    obs, _ = env.reset(seed=42)
    
    off_track_counts = []
    
    # Run a few episodes
    for ep in range(3):
        obs, _ = env.reset(seed=42 + ep)
        
        for _ in range(200):
            obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
            
            if terminated or truncated:
                break
        
        stats = env.get_episode_stats()
        off_track_counts.append(stats['off_track_count'])
        print(f"  Episode {ep + 1}: {stats['off_track_count']} off-track steps "
              f"({stats['off_track_percentage']:.1f}%)")
    
    # Off-track should be detected in random episodes
    assert sum(off_track_counts) > 0, "Off-track detection not working (no off-track detected)"
    
    print("\n✓ Off-track detection is working!")
    env.close()
    return True


def test_sb3_compatibility():
    """Test Stable-Baselines3 compatibility."""
    print("\n" + "=" * 60)
    print("TEST 6: Stable-Baselines3 Compatibility")
    print("=" * 60)
    
    try:
        from stable_baselines3.common.env_checker import check_env
        
        print("\n  Creating environment for SB3 check...")
        env = make_car_racing_env(frame_stack=4, grayscale=True, normalize=True)
        
        print("  Running SB3 environment checker...")
        check_env(env, warn=True)
        
        print("\n  ✓ Environment is SB3-compatible!")
        env.close()
        
    except Exception as e:
        print(f"\n  ✗ SB3 compatibility check failed: {e}")
        return False
    
    print("\n✓ SB3 compatibility test passed!")
    return True


def test_performance():
    """Benchmark wrapper performance."""
    print("\n" + "=" * 60)
    print("TEST 7: Performance Benchmark")
    print("=" * 60)
    
    env = make_car_racing_env(frame_stack=4, grayscale=True, normalize=True)
    
    # Warm up
    obs, _ = env.reset(seed=42)
    for _ in range(10):
        obs, _, _, _, _ = env.step(env.action_space.sample())
    
    # Benchmark reset
    print("\n  Benchmarking reset()...")
    reset_times = []
    for _ in range(10):
        start = time.time()
        obs, _ = env.reset()
        reset_times.append(time.time() - start)
    
    mean_reset = np.mean(reset_times) * 1000
    print(f"    Mean reset time: {mean_reset:.2f} ms")
    
    # Benchmark step
    print("\n  Benchmarking step()...")
    obs, _ = env.reset(seed=42)
    step_times = []
    
    for _ in range(1000):
        start = time.time()
        obs, _, terminated, truncated, _ = env.step(env.action_space.sample())
        step_times.append(time.time() - start)
        
        if terminated or truncated:
            obs, _ = env.reset()
    
    mean_step = np.mean(step_times) * 1000
    fps = 1000 / mean_step
    
    print(f"    Mean step time: {mean_step:.2f} ms")
    print(f"    Equivalent FPS: {fps:.1f}")
    
    env.close()
    
    print("\n✓ Performance benchmark complete!")
    return True


def test_episode_statistics():
    """Test episode statistics tracking."""
    print("\n" + "=" * 60)
    print("TEST 8: Episode Statistics")
    print("=" * 60)
    
    env = make_car_racing_env(frame_stack=4, grayscale=True)
    
    print("\n  Running test episode...")
    obs, _ = env.reset(seed=42)
    
    for _ in range(200):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        
        # Verify info dict contains wrapper stats
        assert 'wrapper' in info, "Info dict missing 'wrapper' key"
        assert 'episode_steps' in info['wrapper'], "Missing episode_steps"
        assert 'episode_reward' in info['wrapper'], "Missing episode_reward"
        assert 'off_track_count' in info['wrapper'], "Missing off_track_count"
        
        if terminated or truncated:
            break
    
    # Get final statistics
    stats = env.get_episode_stats()
    
    print(f"\n  Episode Statistics:")
    print(f"    Steps: {stats['episode_steps']}")
    print(f"    Reward: {stats['episode_reward']:.2f}")
    print(f"    Off-track count: {stats['off_track_count']}")
    print(f"    Off-track %: {stats['off_track_percentage']:.1f}%")
    
    # Verify statistics are sensible
    assert stats['episode_steps'] > 0, "Episode steps should be > 0"
    assert stats['off_track_count'] >= 0, "Off-track count should be >= 0"
    assert 0 <= stats['off_track_percentage'] <= 100, "Off-track % out of range"
    
    print("\n  ✓ All statistics are being tracked correctly")
    env.close()
    
    print("\n✓ Episode statistics test passed!")
    return True


def run_all_tests():
    """Run all wrapper tests."""
    print("\n" + "╔" + "=" * 58 + "╗")
    print("║" + " " * 12 + "CARRACING WRAPPER VALIDATION" + " " * 17 + "║")
    print("╚" + "=" * 58 + "╝")
    
    tests = [
        ("Frame Preprocessing", test_frame_preprocessing),
        ("Frame Stacking", test_frame_stacking),
        ("Observation Space", test_observation_space),
        ("Reward Shaping", test_reward_shaping),
        ("Off-Track Detection", test_off_track_detection),
        ("SB3 Compatibility", test_sb3_compatibility),
        ("Performance", test_performance),
        ("Episode Statistics", test_episode_statistics),
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"\n✗ TEST FAILED: {test_name}")
            print(f"  Error: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    for test_name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"  {status}: {test_name}")
    
    total_tests = len(results)
    passed_tests = sum(1 for _, result in results if result)
    
    print(f"\n  Tests passed: {passed_tests}/{total_tests}")
    
    if passed_tests == total_tests:
        print("\n" + "=" * 60)
        print("✓ ALL TESTS PASSED!")
        print("=" * 60)
        print("\n  The wrapper is fully validated and ready for training.")
        print("\n  Next steps:")
        print("    1. Review baseline config: config/baseline.yaml")
        print("    2. Train baseline PPO: python src/agents/train_baseline.py")
        print("=" * 60)
        return True
    else:
        print("\n" + "=" * 60)
        print("✗ SOME TESTS FAILED")
        print("=" * 60)
        print("  Please fix the issues above before proceeding.")
        print("=" * 60)
        return False


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
