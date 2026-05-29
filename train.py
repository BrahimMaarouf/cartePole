from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
import gymnasium as gym
import matplotlib.pyplot as plt

env = Monitor(gym.make("CartPole-v1"))

model = DQN(
    "MlpPolicy",
    env,
    learning_rate=1e-3,
    buffer_size=10000,
    learning_starts=1000,
    batch_size=64,
    gamma=0.99,
    target_update_interval=500,
    verbose=1
)

print("Training started...")

model.learn(total_timesteps=30000)

model.save("dqn_cartpole")

print("Model saved.")

episode_rewards = env.get_episode_rewards()

plt.figure(figsize=(10, 5))
plt.plot(episode_rewards)
plt.title("DQN Learning Curve - CartPole")
plt.xlabel("Episode")
plt.ylabel("Reward")
plt.grid(True)

plt.savefig("learning_curve.png", dpi=300)
plt.show()

print("Learning curve saved as learning_curve.png")