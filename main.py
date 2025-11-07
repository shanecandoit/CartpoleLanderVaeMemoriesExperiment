import torch
import gymnasium as gym
from dqn_standard import DQNAgent
from dqn_vae import VAEDQNAgent
from train import train
from plot import plot_rewards

# Hyperparameters
ENV_NAME = 'CartPole-v1'
NUM_EPISODES = 1000
BATCH_SIZE = 128
TARGET_UPDATE_FREQUENCY = 10
LEARNING_RATE = 1e-4
GAMMA = 0.99
EPSILON_START = 0.9
EPSILON_END = 0.05
EPSILON_DECAY = 1000
LATENT_DIM = 8
VAE_BETA = 0.1

def main():
    env = gym.make(ENV_NAME)
    n_observations = env.observation_space.shape[0]
    n_actions = env.action_space.n
    env.close()

    # --- Train Standard DQN Agent ---
    print("Training Standard DQN Agent...")
    dqn_agent = DQNAgent(n_observations, n_actions, LEARNING_RATE, GAMMA, EPSILON_START, EPSILON_END, EPSILON_DECAY)
    rewards_standard = train(dqn_agent, ENV_NAME, NUM_EPISODES, BATCH_SIZE, TARGET_UPDATE_FREQUENCY, 
                            agent_name="Standard DQN", csv_filename="standard_dqn_metrics.csv")

    # --- Train VAE-DQN Agent ---
    print("\nTraining VAE-DQN Agent...")
    vae_dqn_agent = VAEDQNAgent(n_observations, n_actions, LATENT_DIM, LEARNING_RATE, GAMMA, EPSILON_START, EPSILON_END, EPSILON_DECAY, VAE_BETA)
    rewards_vae = train(vae_dqn_agent, ENV_NAME, NUM_EPISODES, BATCH_SIZE, TARGET_UPDATE_FREQUENCY,
                       agent_name="VAE-DQN", csv_filename="vae_dqn_metrics.csv")

    # --- Plot and Compare Results ---
    plot_rewards(rewards_standard, rewards_vae)

if __name__ == '__main__':
    main()
