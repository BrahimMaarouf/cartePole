import gymnasium as gym
from stable_baselines3 import DQN

model = DQN.load("dqn_cartpole")

env = gym.make(
    "CartPole-v1",
    render_mode="rgb_array"
)

env = gym.wrappers.RecordVideo(
    env,
    video_folder="videos",
    episode_trigger=lambda e: True
)

obs, _ = env.reset()

done = False

while not done:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated

env.close()

print("Video saved inside videos/")