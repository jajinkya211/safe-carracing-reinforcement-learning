from src.envs.car_racing_wrapper import CarRacingWrapper
import gymnasium as gym

# Create wrapped environment
env = CarRacingWrapper(
    gym.make("CarRacing-v3", render_mode="rgb_array"),
    grayscale=True,
    frame_stack=4
)

# Reset
obs, info = env.reset()
print("Reset info:", info)

# Run full episode
step = 0
while step < 1000:
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    step += 1
    
    if terminated or truncated:
        print(f"\nEpisode ended at step {step}")
        print("Terminal info keys:", info.keys())
        print("Full terminal info:", info)
        break

env.close()
