import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime

def plot_rewards(rewards_standard, rewards_vae, rewards_vae_feature=None,
                labels=None, filename=None):
    """
    Plot learning curves for 2 or 3 agents.
    
    Args:
        rewards_standard: List of episode rewards for agent 1
        rewards_vae: List of episode rewards for agent 2
        rewards_vae_feature: List of episode rewards for agent 3 (optional)
        labels: Custom labels for each agent
        filename: Output filename (auto-generated if None)
    """
    plt.figure(figsize=(12, 6))
    
    if labels is None:
        labels = ["Standard DQN", "VAE-DQN", "VAE-Feature DQN"]
    
    # Smooth rewards with moving average
    window = 50
    
    def smooth(rewards):
        if len(rewards) < window:
            return rewards
        smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
        return smoothed
    
    # Plot agent 1
    plt.plot(smooth(rewards_standard), label=labels[0], alpha=0.8, linewidth=2)
    
    # Plot agent 2
    plt.plot(smooth(rewards_vae), label=labels[1], alpha=0.8, linewidth=2)
    
    # Plot agent 3 (if provided)
    if rewards_vae_feature is not None:
        plt.plot(smooth(rewards_vae_feature), label=labels[2], alpha=0.8, linewidth=2)
    
    plt.xlabel('Episode', fontsize=12)
    plt.ylabel('Reward (smoothed)', fontsize=12)
    plt.title('Learning Curves: DQN Agents', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if filename is None:
        date_time_nano = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f'rewards_comparison_{date_time_nano}.png'
    
    plt.savefig(filename, dpi=300)
    print(f"Plot saved to: {filename}")
    plt.close()  # Clean up the figure

