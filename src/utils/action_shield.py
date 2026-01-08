"""
Action Shield - Safety Layer for CarRacing

Implements physics-based safety constraints that override unsafe actions:
1. Off-track detection (prevents driving on grass)
2. Steering jerk limits (prevents oscillations)
3. Lateral acceleration limits (prevents dangerous cornering)
4. Emergency brake (extreme situations)

The shield is modular and can be applied to any policy.

Usage:
    from src.utils.action_shield import ActionShield
    shield = ActionShield(mode="medium")
    safe_action = shield.filter_action(action, observation, state)
"""

import numpy as np
from typing import Dict, Tuple, Optional
import cv2


class ActionShield:
    """
    Safety layer that overrides unsafe actions based on interpretable constraints.
    
    Implements Level 2 constraints:
    - Off-track detection
    - Steering jerk limits
    - Lateral acceleration estimation
    """
    
    def __init__(
        self,
        mode: str = "medium",
        config: Optional[Dict] = None,
        log_interventions: bool = True
    ):
        """
        Initialize Action Shield.
        
        Args:
            mode: Shield aggressiveness ('loose', 'medium', 'strict')
            config: Optional custom configuration dict
            log_interventions: Whether to track interventions
        """
        self.mode = mode
        self.log_interventions = log_interventions
        
        # Load preset configuration
        self.config = self._get_preset_config(mode)
        
        # Override with custom config if provided
        if config:
            self.config.update(config)
        
        # State tracking
        self.prev_action = None
        self.speed_estimate = 0.0
        self.interventions = {
            'offtrack': 0,
            'steering_jerk': 0,
            'lateral_accel': 0,
            'emergency': 0,
            'total': 0
        }
        self.episode_interventions = []
    
    def _get_preset_config(self, mode: str) -> Dict:
        """
        Get preset configuration for shield mode.
        
        Args:
            mode: 'loose', 'medium', or 'strict'
        
        Returns:
            Configuration dictionary
        """
        presets = {
            'loose': {
                'max_steering_jerk': 0.7,
                'max_lateral_accel': 7.0,
                'offtrack_intervention_strength': 0.5,
                'emergency_brake_threshold': 0.95,
                'smoothing_factor': 0.1,
            },
            'medium': {
                'max_steering_jerk': 0.5,
                'max_lateral_accel': 5.0,
                'offtrack_intervention_strength': 0.8,
                'emergency_brake_threshold': 0.9,
                'smoothing_factor': 0.2,
            },
            'strict': {
                'max_steering_jerk': 0.3,
                'max_lateral_accel': 3.0,
                'offtrack_intervention_strength': 1.0,
                'emergency_brake_threshold': 0.85,
                'smoothing_factor': 0.3,
            }
        }
        
        if mode not in presets:
            print(f"Warning: Unknown mode '{mode}', using 'medium'")
            mode = 'medium'
        
        return presets[mode]
    
    def _detect_off_track(self, observation: np.ndarray) -> bool:
        """
        Detect if car is off-track (on grass).
        
        Args:
            observation: Stacked frames (96, 96, 4) for grayscale
        
        Returns:
            True if off-track
        """
        # Get most recent frame (last channel)
        if observation.shape[-1] == 4:  # Grayscale stacked
            recent_frame = observation[:, :, -1]
            # Denormalize if needed
            if recent_frame.max() <= 1.0:
                recent_frame = (recent_frame * 255).astype(np.uint8)
        else:
            # Handle RGB if needed
            recent_frame = observation[:, :, -3:]
            if recent_frame.max() <= 1.0:
                recent_frame = (recent_frame * 255).astype(np.uint8)
        
        # Focus on car region (bottom-center)
        car_region = recent_frame[70:85, 40:56]
        
        # For grayscale: grass is lighter than road
        if len(car_region.shape) == 2:
            mean_intensity = car_region.mean()
            # Road is typically dark (50-80), grass is lighter (100-150)
            is_off_track = mean_intensity > 90
        else:
            # RGB version (backup)
            mean_color = car_region.mean(axis=(0, 1))
            is_off_track = mean_color[1] > mean_color[0] + 20
        
        return is_off_track
    
    def _estimate_speed(self, action: np.ndarray) -> float:
        """
        Estimate current speed from action history.
        
        This is a simple proxy: high gas = high speed, high brake = low speed
        In reality, this would come from the environment state.
        
        Args:
            action: Current action [steering, gas, brake]
        
        Returns:
            Speed estimate (normalized 0-1)
        """
        # Simple moving average of throttle
        gas = action[1]
        brake = action[2]
        
        # Update speed estimate (exponential moving average)
        target_speed = gas * 1.0 - brake * 0.5
        self.speed_estimate = 0.9 * self.speed_estimate + 0.1 * target_speed
        self.speed_estimate = np.clip(self.speed_estimate, 0.0, 1.0)
        
        return self.speed_estimate
    
    def _compute_lateral_acceleration(
        self,
        steering: float,
        speed: float
    ) -> float:
        """
        Estimate lateral acceleration from steering and speed.
        
        Simple physics approximation: a_lat ≈ v² * steering / wheelbase
        
        Args:
            steering: Steering angle (-1 to 1)
            speed: Speed estimate (0 to 1)
        
        Returns:
            Lateral acceleration estimate (normalized)
        """
        # Normalize: max speed ~1, max steering ~1
        # Simplified: lateral_accel ∝ speed² * steering
        lateral_accel = abs(steering) * (speed ** 2)
        return lateral_accel
    
    def _limit_steering_jerk(
        self,
        action: np.ndarray
    ) -> Tuple[np.ndarray, bool]:
        """
        Limit sudden changes in steering (jerk).
        
        Args:
            action: Proposed action [steering, gas, brake]
        
        Returns:
            (modified_action, intervention_occurred)
        """
        if self.prev_action is None:
            return action, False
        
        prev_steering = self.prev_action[0]
        new_steering = action[0]
        
        steering_delta = new_steering - prev_steering
        max_jerk = self.config['max_steering_jerk']
        
        if abs(steering_delta) > max_jerk:
            # Limit the change
            clamped_delta = np.clip(steering_delta, -max_jerk, max_jerk)
            action[0] = prev_steering + clamped_delta
            
            # Apply smoothing
            smoothing = self.config['smoothing_factor']
            action[0] = (1 - smoothing) * action[0] + smoothing * prev_steering
            
            return action, True
        
        return action, False
    
    def _limit_lateral_acceleration(
        self,
        action: np.ndarray,
        speed: float
    ) -> Tuple[np.ndarray, bool]:
        """
        Limit lateral acceleration to prevent dangerous cornering.
        
        Args:
            action: Proposed action [steering, gas, brake]
            speed: Current speed estimate
        
        Returns:
            (modified_action, intervention_occurred)
        """
        steering = action[0]
        lateral_accel = self._compute_lateral_acceleration(steering, speed)
        
        max_lateral = self.config['max_lateral_accel'] / 10.0  # Normalize
        
        if lateral_accel > max_lateral:
            # Reduce steering proportionally
            reduction_factor = max_lateral / lateral_accel
            action[0] = steering * reduction_factor
            
            # Alternatively, reduce speed (apply brake)
            if speed > 0.5:
                action[2] = min(action[2] + 0.2, 1.0)  # Add some brake
            
            return action, True
        
        return action, False
    
    def _apply_offtrack_correction(
        self,
        action: np.ndarray,
        observation: np.ndarray
    ) -> Tuple[np.ndarray, bool]:
        """
        Correct action if car is off-track.
        
        Args:
            action: Proposed action
            observation: Current observation
        
        Returns:
            (modified_action, intervention_occurred)
        """
        is_off_track = self._detect_off_track(observation)
        
        if is_off_track:
            strength = self.config['offtrack_intervention_strength']
            
            # Reduce throttle significantly
            action[1] = action[1] * (1 - strength * 0.8)
            
            # Apply brake
            action[2] = max(action[2], strength * 0.5)
            
            # Steer back toward center (simple heuristic)
            # In a more sophisticated version, we'd detect track direction
            action[0] = action[0] * (1 - strength * 0.3)
            
            return action, True
        
        return action, False
    
    def _emergency_brake(
        self,
        action: np.ndarray,
        risk_score: float
    ) -> Tuple[np.ndarray, bool]:
        """
        Apply emergency brake in extreme situations.
        
        Args:
            action: Proposed action
            risk_score: Aggregate risk score (0-1)
        
        Returns:
            (modified_action, intervention_occurred)
        """
        threshold = self.config['emergency_brake_threshold']
        
        if risk_score > threshold:
            # Hard brake
            action[1] = 0.0  # No throttle
            action[2] = 0.8  # Strong brake
            action[0] = 0.0  # Straighten steering
            
            return action, True
        
        return action, False
    
    def filter_action(
        self,
        action: np.ndarray,
        observation: np.ndarray,
        info: Optional[Dict] = None
    ) -> Tuple[np.ndarray, Dict]:
        """
        Filter action through safety constraints.
        
        Args:
            action: Proposed action from policy [steering, gas, brake]
            observation: Current observation
            info: Optional info dict
        
        Returns:
            (safe_action, intervention_info)
        """
        # Make a copy to avoid modifying original
        safe_action = action.copy()
        
        # Track which constraints activated
        interventions_this_step = {
            'offtrack': False,
            'steering_jerk': False,
            'lateral_accel': False,
            'emergency': False
        }
        
        # 1. Estimate current speed
        speed = self._estimate_speed(action)
        
        # 2. Off-track correction
        safe_action, offtrack_int = self._apply_offtrack_correction(
            safe_action, observation
        )
        interventions_this_step['offtrack'] = offtrack_int
        
        # 3. Steering jerk limit
        safe_action, jerk_int = self._limit_steering_jerk(safe_action)
        interventions_this_step['steering_jerk'] = jerk_int
        
        # 4. Lateral acceleration limit
        safe_action, lateral_int = self._limit_lateral_acceleration(
            safe_action, speed
        )
        interventions_this_step['lateral_accel'] = lateral_int
        
        # 5. Compute aggregate risk score
        risk_score = (
            0.5 * float(offtrack_int) +
            0.2 * float(jerk_int) +
            0.3 * float(lateral_int)
        )
        
        # 6. Emergency brake (if multiple constraints violated)
        safe_action, emergency_int = self._emergency_brake(safe_action, risk_score)
        interventions_this_step['emergency'] = emergency_int
        
        # Update intervention counts
        if self.log_interventions:
            for key, value in interventions_this_step.items():
                if value:
                    self.interventions[key] += 1
                    self.interventions['total'] += 1
        
        # Store previous action
        self.prev_action = safe_action.copy()
        
        # Build intervention info
        intervention_info = {
            'intervention_occurred': any(interventions_this_step.values()),
            'interventions': interventions_this_step,
            'speed_estimate': speed,
            'risk_score': risk_score,
            'action_delta': np.linalg.norm(action - safe_action)
        }
        
        return safe_action, intervention_info
    
    def reset(self):
        """Reset shield state (call at episode start)."""
        self.prev_action = None
        self.speed_estimate = 0.0
        
        # Store episode interventions
        if self.log_interventions:
            self.episode_interventions.append(self.interventions.copy())
        
        # Reset intervention counters
        self.interventions = {
            'offtrack': 0,
            'steering_jerk': 0,
            'lateral_accel': 0,
            'emergency': 0,
            'total': 0
        }
    
    def get_statistics(self) -> Dict:
        """Get intervention statistics."""
        if not self.episode_interventions:
            return {}
        
        # Aggregate over all episodes
        total_interventions = [ep['total'] for ep in self.episode_interventions]
        
        stats = {
            'mean_interventions': np.mean(total_interventions),
            'std_interventions': np.std(total_interventions),
            'total_episodes': len(self.episode_interventions),
        }
        
        # Per-constraint statistics
        for key in ['offtrack', 'steering_jerk', 'lateral_accel', 'emergency']:
            counts = [ep[key] for ep in self.episode_interventions]
            stats[f'mean_{key}'] = np.mean(counts)
        
        return stats


if __name__ == "__main__":
    """Test the action shield."""
    print("=" * 60)
    print("ACTION SHIELD TEST")
    print("=" * 60)
    
    # Test all modes
    modes = ['loose', 'medium', 'strict']
    
    for mode in modes:
        print(f"\n--- Testing mode: {mode} ---")
        shield = ActionShield(mode=mode)
        print(f"Config: {shield.config}")
        
        # Simulate some actions
        print("\nTest 1: Large steering change")
        action1 = np.array([0.5, 0.8, 0.0])
        action2 = np.array([-0.8, 0.8, 0.0])  # Large steering change
        
        # Dummy observation (zeros for test)
        obs = np.zeros((96, 96, 4))
        
        safe1, info1 = shield.filter_action(action1, obs)
        safe2, info2 = shield.filter_action(action2, obs)
        
        print(f"  Original: {action2}")
        print(f"  Safe: {safe2}")
        print(f"  Intervention: {info2['intervention_occurred']}")
        print(f"  Types: {info2['interventions']}")
        
        shield.reset()
    
    print("\n" + "=" * 60)
    print("✓ Action Shield test complete!")
    print("=" * 60)
