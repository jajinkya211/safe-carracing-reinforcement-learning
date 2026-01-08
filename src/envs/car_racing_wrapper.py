"""
CarRacing-v3 Environment Wrapper

Preprocesses the CarRacing-v3 environment for RL training:
- Frame preprocessing (grayscale, normalization)
- Frame stacking for temporal information
- Reward shaping (optional)
- State extraction (speed, off-track detection)
- Stable-Baselines3 compatibility

Usage:
    from src.envs.car_racing_wrapper import CarRacingWrapper
    env = CarRacingWrapper(
        render_mode="rgb_array",
        frame_stack=4,
        grayscale=True
    )
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from collections import deque
import cv2


class CarRacingWrapper(gym.Wrapper):
    """
    Wrapper for CarRacing-v3 with preprocessing and frame stacking.
    
    Features:
    - Converts RGB to grayscale (optional)
    - Normalizes pixel values to [0, 1]
    - Stacks last N frames for temporal context
    - Extracts state information (speed estimate, off-track status)
    - Reward shaping for better learning
    """
    
    def __init__(
        self,
        env=None,
        frame_stack=4,
        grayscale=True,
        normalize=True,
        reward_shaping=True,
        render_mode="rgb_array"
    ):
        """
        Initialize the wrapper.
        
        Args:
            env: CarRacing-v3 environment (if None, creates one)
            frame_stack (int): Number of frames to stack
            grayscale (bool): Convert to grayscale
            normalize (bool): Normalize pixels to [0, 1]
            reward_shaping (bool): Apply reward shaping
            render_mode (str): Rendering mode for environment
        """
        if env is None:
            env = gym.make("CarRacing-v3", render_mode=render_mode)
        
        super().__init__(env)
        
        self.frame_stack = frame_stack
        self.grayscale = grayscale
        self.normalize = normalize
        self.reward_shaping = reward_shaping
        
        # Frame buffer for stacking
        self.frames = deque(maxlen=frame_stack)
        
        # State tracking
        self.episode_steps = 0
        self.episode_reward = 0
        self.total_reward = 0
        self.off_track_count = 0
        
        # Define observation space based on preprocessing
        original_shape = env.observation_space.shape  # (96, 96, 3)
        
        if grayscale:
            # Grayscale: (96, 96, 1) per frame
            single_frame_shape = (original_shape[0], original_shape[1], 1)
        else:
            # RGB: (96, 96, 3) per frame
            single_frame_shape = original_shape
        
        # Stacked frames: (96, 96, frame_stack) for grayscale or (96, 96, 3*frame_stack) for RGB
        if grayscale:
            stacked_shape = (frame_stack, original_shape[0], original_shape[1])
        else:
            stacked_shape = (3 * frame_stack, original_shape[0], original_shape[1])
        
        # Observation space: stacked frames with values in [0, 1] if normalized
        if normalize:
            self.observation_space = spaces.Box(
                low=0.0,
                high=1.0,
                shape=stacked_shape,
                dtype=np.float32
            )
        else:
            self.observation_space = spaces.Box(
                low=0,
                high=255,
                shape=stacked_shape,
                dtype=np.uint8
            )
    
    def _preprocess_frame(self, frame):
        """
        Preprocess a single frame.
        
        Args:
            frame: RGB frame (96, 96, 3) with values in [0, 255]
        
        Returns:
            Preprocessed frame
        """
        # Convert to grayscale if needed
        if self.grayscale:
            # Convert RGB to grayscale using standard weights
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            # Add channel dimension: (96, 96) -> (96, 96, 1)
            frame = np.expand_dims(frame, axis=-1)
        
        # Normalize to [0, 1] if needed
        if self.normalize:
            frame = frame.astype(np.float32) / 255.0
        
        return frame
    
    def _get_stacked_frames(self):
        stacked = np.concatenate(list(self.frames), axis=-1)
        stacked = np.transpose(stacked, (2, 0, 1))
        return stacked
    
    def _detect_off_track(self, frame):
        """
        Detect if the car is off-track (on grass).
        
        Uses color-based detection: grass is typically green.
        
        Args:
            frame: Original RGB frame (96, 96, 3)
        
        Returns:
            bool: True if off-track (on grass)
        """
        # Focus on the bottom-center region where the car is
        # Car is approximately at position (84, 48) in the 96x96 frame
        car_region = frame[70:85, 40:56, :]  # Small region around car
        
        # Grass detection: green channel is dominant
        # Grass typically has RGB values around (102-107, 204-210, 102-107)
        mean_color = car_region.mean(axis=(0, 1))
        
        # Check if green channel is significantly higher than red and blue
        # This is a simple heuristic that works reasonably well
        is_green = (mean_color[1] > mean_color[0] + 60) and (mean_color[1] > mean_color[2] + 60)
        
        return is_green
    
    def _shape_reward(self, reward, terminated, truncated, info):
        """
        Apply reward shaping to improve learning.
        
        Args:
            reward: Original reward from environment
            terminated: Episode termination flag
            truncated: Episode truncation flag
            info: Info dictionary
        
        Returns:
            Shaped reward
        """
        if not self.reward_shaping:
            return reward
        
        shaped_reward = reward
        
        # Penalize off-track behavior heavily
        if hasattr(self, '_last_frame') and self._last_frame is not None:
            if self._detect_off_track(self._last_frame):
                shaped_reward -= 0.1  # Small penalty per step off-track
        
        # Small time penalty to encourage faster completion
        shaped_reward -= 0.01
        
        # Bonus for high rewards (encourage good driving)
        if reward > 0:
            shaped_reward += 0.05
        
        return shaped_reward
    
    def reset(self, **kwargs):
        """
        Reset the environment and initialize frame buffer.
        
        Returns:
            observation: Stacked preprocessed frames
            info: Info dictionary
        """
        # Reset environment
        obs, info = self.env.reset(**kwargs)
        
        # Store original frame for off-track detection
        self._last_frame = obs.copy()

        # DEBUG: Check frame format
        if self.episode_steps == 1:  # Print once per episode
            print(f"DEBUG Frame - shape: {obs.shape}, dtype: {obs.dtype}, range: [{obs.min()}, {obs.max()}]")
        
        # Preprocess frame
        processed_frame = self._preprocess_frame(obs)
        
        # Initialize frame buffer with the first frame repeated
        self.frames.clear()
        for _ in range(self.frame_stack):
            self.frames.append(processed_frame)
        
        # Reset episode tracking
        self.episode_steps = 0
        self.episode_reward = 0
        self.off_track_count = 0
        
        # Get stacked observation
        stacked_obs = self._get_stacked_frames()
        
        # Add wrapper info
        info['wrapper'] = {
            'frame_stack': self.frame_stack,
            'grayscale': self.grayscale,
            'normalize': self.normalize
        }
        
        return stacked_obs, info
    
    def step(self, action):
        """
        Execute action and return preprocessed observation.
        
        Args:
            action: Action to take (steering, gas, brake)
        
        Returns:
            observation: Stacked preprocessed frames
            reward: (Shaped) reward
            terminated: Episode termination flag
            truncated: Episode truncation flag
            info: Info dictionary with additional metrics
        """
        # Execute action in environment
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # Store original frame for off-track detection
        self._last_frame = obs.copy()
        
        # Preprocess frame
        processed_frame = self._preprocess_frame(obs)
        
        # Add to frame buffer (automatically removes oldest if full)
        self.frames.append(processed_frame)
        
        if hasattr(self, '_last_frame') and self._last_frame is not None:
            if self._detect_off_track(self._last_frame):
                self.off_track_count += 1
        # Apply reward shaping
        shaped_reward = self._shape_reward(reward, terminated, truncated, info)
        
        # Update episode tracking
        self.episode_steps += 1
        self.episode_reward += shaped_reward
        self.total_reward += shaped_reward
        
        # Get stacked observation
        stacked_obs = self._get_stacked_frames()
        
        # Add wrapper info to info dict
        info['wrapper'] = {
            'episode_steps': self.episode_steps,
            'episode_reward': self.episode_reward,
            'off_track_count': self.off_track_count,
            'off_track_pct': (self.off_track_count / self.episode_steps * 100) if self.episode_steps > 0 else 0.0,  # ADD THIS
            'original_reward': reward,
            'shaped_reward': shaped_reward
        }
        
        return stacked_obs, shaped_reward, terminated, truncated, info
    
    def get_episode_stats(self):
        """
        Get statistics for the current episode.
        
        Returns:
            dict: Episode statistics
        """
        return {
            'episode_steps': self.episode_steps,
            'episode_reward': self.episode_reward,
            'off_track_count': self.off_track_count,
            'off_track_percentage': (self.off_track_count / max(1, self.episode_steps)) * 100
        }


def make_car_racing_env(
    frame_stack=4,
    grayscale=True,
    normalize=True,
    reward_shaping=True,
    render_mode="rgb_array"
):
    """
    Convenience function to create a wrapped CarRacing-v3 environment.
    
    Args:
        frame_stack (int): Number of frames to stack
        grayscale (bool): Convert to grayscale
        normalize (bool): Normalize pixels to [0, 1]
        reward_shaping (bool): Apply reward shaping
        render_mode (str): Rendering mode
    
    Returns:
        Wrapped CarRacing-v3 environment
    """
    env = gym.make("CarRacing-v3", render_mode=render_mode)
    env = CarRacingWrapper(
        env=env,
        frame_stack=frame_stack,
        grayscale=grayscale,
        normalize=normalize,
        reward_shaping=reward_shaping
    )
    return env


if __name__ == "__main__":
    """
    Test the wrapper with a random agent.
    """
    print("=" * 60)
    print("TESTING CARRACING WRAPPER")
    print("=" * 60)
    
    # Create wrapped environment
    print("\n1. Creating wrapped environment...")
    env = make_car_racing_env(frame_stack=4, grayscale=True, normalize=True)
    print(f"✓ Environment created")
    print(f"  Observation space: {env.observation_space}")
    print(f"  Action space: {env.action_space}")
    
    # Test reset
    print("\n2. Testing reset...")
    obs, info = env.reset(seed=42)
    print(f"✓ Reset successful")
    print(f"  Observation shape: {obs.shape}")
    print(f"  Observation dtype: {obs.dtype}")
    print(f"  Observation range: [{obs.min():.3f}, {obs.max():.3f}]")
    
    # Test random episode
    print("\n3. Running random episode (100 steps)...")
    episode_reward = 0
    for step in range(100):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        episode_reward += reward
        
        if terminated or truncated:
            print(f"  Episode ended at step {step + 1}")
            break
    
    print(f"✓ Random episode completed")
    print(f"  Episode reward: {episode_reward:.2f}")
    
    stats = env.get_episode_stats()
    print(f"  Episode stats: {stats}")
    
    # Test multiple episodes
    print("\n4. Testing multiple episodes (3 episodes, 200 steps each)...")
    episode_rewards = []
    
    for ep in range(3):
        obs, info = env.reset()
        episode_reward = 0
        
        for step in range(200):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            
            if terminated or truncated:
                break
        
        episode_rewards.append(episode_reward)
        stats = env.get_episode_stats()
        print(f"  Episode {ep + 1}: Reward = {episode_reward:.2f}, "
              f"Steps = {stats['episode_steps']}, "
              f"Off-track = {stats['off_track_percentage']:.1f}%")
    
    print(f"\n✓ Multiple episodes completed")
    print(f"  Mean reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    
    env.close()
    
    print("\n" + "=" * 60)
    print("ALL WRAPPER TESTS PASSED!")
    print("=" * 60)
    print("\nThe wrapper is ready for training.")
    print("Next step: Train baseline PPO with this wrapper.")
