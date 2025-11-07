import torch
from dqn_standard import DQNAgent
from dqn_vae import VAEDQNAgent
from dqn_vae_features import VAEFeatureDQNAgent
from train import train

ENV_NAME = 'LunarLander-v2'
NUM_EPISODES = 2
BATCH_SIZE = 16
TARGET_UPDATE_FREQUENCY = 1
LEARNING_RATE = 1e-4
GAMMA = 0.99
EPSILON_START = 0.5
EPSILON_END = 0.1
EPSILON_DECAY = 10
LATENT_DIM = 4
VAE_BETA = 0.1
BUFFER_SIZE = 1000
CHECKPOINT_INTERVAL = 1

# Standard DQN
agent1 = DQNAgent(8, 4, LEARNING_RATE, GAMMA, EPSILON_START, EPSILON_END, EPSILON_DECAY, BUFFER_SIZE)
print('Starting quick test: Standard DQN')
rewards1 = train(agent1, ENV_NAME, NUM_EPISODES, BATCH_SIZE, TARGET_UPDATE_FREQUENCY,
                 agent_name='test_standard', csv_filename='test_standard.csv',
                 checkpoint_interval=CHECKPOINT_INTERVAL, checkpoint_dir='test_checkpoints')

# VAE-DQN
agent2 = VAEDQNAgent(8, 4, LATENT_DIM, LEARNING_RATE, GAMMA, EPSILON_START, EPSILON_END, EPSILON_DECAY, VAE_BETA, BUFFER_SIZE)
print('\nStarting quick test: VAE-DQN')
rewards2 = train(agent2, ENV_NAME, NUM_EPISODES, BATCH_SIZE, TARGET_UPDATE_FREQUENCY,
                 agent_name='test_vae', csv_filename='test_vae.csv',
                 checkpoint_interval=CHECKPOINT_INTERVAL, checkpoint_dir='test_checkpoints')

# Save VAE for feature agent
vae_save_path = 'test_checkpoints/vae_test.pth'
torch.save({'vae_state_dict': agent2.vae.state_dict(), 'latent_dim': LATENT_DIM, 'n_observations': 8}, vae_save_path)
print(f'VAE saved to {vae_save_path}')

# VAE-Feature DQN
agent3 = VAEFeatureDQNAgent(8, 4, LATENT_DIM, LEARNING_RATE, GAMMA, EPSILON_START, EPSILON_END, EPSILON_DECAY, BUFFER_SIZE, pretrained_vae_path=vae_save_path)
print('\nStarting quick test: VAE-Feature DQN')
rewards3 = train(agent3, ENV_NAME, NUM_EPISODES, BATCH_SIZE, TARGET_UPDATE_FREQUENCY,
                 agent_name='test_vae_feature', csv_filename='test_vae_feature.csv',
                 checkpoint_interval=CHECKPOINT_INTERVAL, checkpoint_dir='test_checkpoints')

print('\nQuick test complete')
print(rewards1, rewards2, rewards3)
