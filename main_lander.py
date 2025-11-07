import torch
import gymnasium as gym
from dqn_standard import DQNAgent
from dqn_vae import VAEDQNAgent
from dqn_vae_features import VAEFeatureDQNAgent
from train import train
from plot import plot_rewards
import os

# Hyperparameters for Lunar Lander
ENV_NAME = 'LunarLander-v2'
NUM_EPISODES = 2000  # More episodes needed than CartPole
BATCH_SIZE = 128
TARGET_UPDATE_FREQUENCY = 10
LEARNING_RATE = 1e-4
GAMMA = 0.99
EPSILON_START = 1.0  # Start with more exploration
EPSILON_END = 0.01
EPSILON_DECAY = 1500  # Slower decay for complex environment
LATENT_DIM = 16  # Larger latent space for 8D state
VAE_BETA = 0.5  # Higher weight on VAE loss
BUFFER_SIZE = 100000  # Larger buffer for more diverse experiences
CHECKPOINT_INTERVAL = 250  # Save every 250 episodes

def main():
    env = gym.make(ENV_NAME)
    n_observations = env.observation_space.shape[0]  # 8 for Lunar Lander
    n_actions = env.action_space.n  # 4 for Lunar Lander
    env.close()

    print("="*70)
    print(f"LUNAR LANDER DQN TRAINING - Three Agent Comparison")
    print("="*70)
    print(f"Environment: {ENV_NAME}")
    print(f"State space: {n_observations}D")
    print(f"Action space: {n_actions} discrete actions")
    print(f"Episodes: {NUM_EPISODES}")
    print(f"Latent dimension: {LATENT_DIM}")
    print(f"Buffer size: {BUFFER_SIZE}")
    print(f"Checkpoint interval: every {CHECKPOINT_INTERVAL} episodes")
    print("="*70)

    # Create checkpoints directory
    os.makedirs("checkpoints_lander", exist_ok=True)

    # --- Phase 1: Train Standard DQN Agent ---
    print("\n" + "="*70)
    print("PHASE 1: Training Standard DQN Agent")
    print("="*70)
    dqn_agent = DQNAgent(
        n_observations, n_actions, 
        LEARNING_RATE, GAMMA, 
        EPSILON_START, EPSILON_END, EPSILON_DECAY,
        BUFFER_SIZE
    )
    rewards_standard = train(
        dqn_agent, ENV_NAME, NUM_EPISODES, BATCH_SIZE, 
        TARGET_UPDATE_FREQUENCY,
        agent_name="Standard DQN Lander",
        csv_filename="lander_standard_dqn_metrics.csv",
        checkpoint_interval=CHECKPOINT_INTERVAL,
        checkpoint_dir="checkpoints_lander"
    )

    # --- Phase 2: Train VAE-DQN Agent and Save VAE ---
    print("\n" + "="*70)
    print("PHASE 2: Training VAE-DQN Agent (with VAE saving)")
    print("="*70)
    vae_dqn_agent = VAEDQNAgent(
        n_observations, n_actions, LATENT_DIM,
        LEARNING_RATE, GAMMA,
        EPSILON_START, EPSILON_END, EPSILON_DECAY,
        VAE_BETA, BUFFER_SIZE
    )
    rewards_vae = train(
        vae_dqn_agent, ENV_NAME, NUM_EPISODES, BATCH_SIZE,
        TARGET_UPDATE_FREQUENCY,
        agent_name="VAE-DQN Lander",
        csv_filename="lander_vae_dqn_metrics.csv",
        checkpoint_interval=CHECKPOINT_INTERVAL,
        checkpoint_dir="checkpoints_lander"
    )

    # Save the trained VAE for Agent 3
    vae_save_path = "checkpoints_lander/vae_lander_trained.pth"
    torch.save({
        'vae_state_dict': vae_dqn_agent.vae.state_dict(),
        'latent_dim': LATENT_DIM,
        'n_observations': n_observations,
        'episodes_trained': NUM_EPISODES,
    }, vae_save_path)
    print(f"\n{'='*70}")
    print(f"[OK] VAE model saved to: {vae_save_path}")
    print(f"  - Latent dimension: {LATENT_DIM}")
    print(f"  - Input dimension: {n_observations}")
    print(f"  - Episodes trained: {NUM_EPISODES}")
    print(f"{'='*70}")

    # --- Phase 3: Train VAE-Feature DQN Agent (using pretrained VAE) ---
    print("\n" + "="*70)
    print("PHASE 3: Training VAE-Feature DQN Agent (with loaded VAE)")
    print("="*70)
    vae_feature_agent = VAEFeatureDQNAgent(
        n_observations, n_actions, LATENT_DIM,
        LEARNING_RATE, GAMMA,
        EPSILON_START, EPSILON_END, EPSILON_DECAY,
        BUFFER_SIZE,
        pretrained_vae_path=vae_save_path
    )
    rewards_vae_feature = train(
        vae_feature_agent, ENV_NAME, NUM_EPISODES, BATCH_SIZE,
        TARGET_UPDATE_FREQUENCY,
        agent_name="VAE-Feature DQN Lander",
        csv_filename="lander_vae_feature_dqn_metrics.csv",
        checkpoint_interval=CHECKPOINT_INTERVAL,
        checkpoint_dir="checkpoints_lander"
    )

    # --- Compare All Three Agents ---
    print("\n" + "="*70)
    print("RESULTS: Comparing All Three Agents")
    print("="*70)
    
    # Calculate final statistics
    final_avg_standard = sum(rewards_standard[-100:]) / min(100, len(rewards_standard))
    final_avg_vae = sum(rewards_vae[-100:]) / min(100, len(rewards_vae))
    final_avg_vae_feature = sum(rewards_vae_feature[-100:]) / min(100, len(rewards_vae_feature))
    
    print(f"Standard DQN:      Final Avg Reward (last 100): {final_avg_standard:.2f}")
    print(f"VAE-DQN:           Final Avg Reward (last 100): {final_avg_vae:.2f}")
    print(f"VAE-Feature DQN:   Final Avg Reward (last 100): {final_avg_vae_feature:.2f}")
    print("="*70)
    
    plot_rewards(
        rewards_standard, 
        rewards_vae, 
        rewards_vae_feature,
        labels=["Standard DQN", "VAE-DQN (k-NN)", "VAE-Feature DQN"],
        filename="lander_comparison.png"
    )
    
    print("\n" + "="*70)
    print("ALL TRAINING COMPLETE!")
    print("="*70)
    print("Files generated:")
    print("  - lander_standard_dqn_metrics.csv")
    print("  - lander_vae_dqn_metrics.csv")
    print("  - lander_vae_feature_dqn_metrics.csv")
    print("  - lander_comparison.png")
    print("  - checkpoints_lander/ (model checkpoints)")
    print("="*70)

if __name__ == '__main__':
    main()
