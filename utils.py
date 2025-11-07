import torch
import os
from datetime import datetime

def find_knn(state, states, k):
    """Find the k-nearest neighbors for a given state from a set of states."""
    distances = torch.norm(states - state, dim=1)
    knn_indices = torch.topk(distances, k, largest=False).indices
    return states[knn_indices]

def find_knn_batch(states_query, states_db, k):
    """
    Find k-nearest neighbors for a batch of states (vectorized).
    
    This is much faster than calling find_knn in a loop because it uses
    vectorized distance computation with torch.cdist.
    
    Args:
        states_query: (batch_size, state_dim) - states to find neighbors for
        states_db: (db_size, state_dim) - database of states to search
        k: number of neighbors to find
        
    Returns:
        knn_states: (batch_size, k, state_dim) - k nearest neighbors for each query
        knn_indices: (batch_size, k) - indices of neighbors in states_db
        knn_distances: (batch_size, k) - distances to neighbors
    """
    # Vectorized pairwise distance computation: (batch_size, db_size)
    # This computes all distances at once instead of looping
    distances = torch.cdist(states_query, states_db, p=2)
    
    # Find k nearest for all queries simultaneously
    knn_distances, knn_indices = torch.topk(distances, k, largest=False, dim=1)
    
    # Gather the actual neighbor states
    # Expand indices to match state dimensions for gathering
    batch_size = states_query.shape[0]
    state_dim = states_db.shape[1]
    expanded_indices = knn_indices.unsqueeze(-1).expand(batch_size, k, state_dim)
    
    # Expand database and gather neighbors
    states_db_expanded = states_db.unsqueeze(0).expand(batch_size, -1, state_dim)
    knn_states = torch.gather(states_db_expanded, 1, expanded_indices)
    
    return knn_states, knn_indices, knn_distances

def save_agent_checkpoint(agent, agent_type, episode, avg_reward, save_dir="checkpoints"):
    """
    Save agent checkpoint with metadata.
    
    Args:
        agent: Agent instance to save
        agent_type: String identifier ("standard_dqn", "vae_dqn", "vae_feature_dqn")
        episode: Current episode number
        avg_reward: Average reward over recent episodes
        save_dir: Directory to save checkpoints
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Generate filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{agent_type}_ep{episode}_r{avg_reward:.1f}_{timestamp}.pth"
    filepath = os.path.join(save_dir, filename)
    
    # Build checkpoint dictionary based on agent type
    checkpoint = {
        'agent_type': agent_type,
        'episode': episode,
        'avg_reward': avg_reward,
        'steps_done': agent.steps_done,
    }
    
    if "standard_dqn" in agent_type.lower():
        checkpoint.update({
            'policy_net_state_dict': agent.policy_net.state_dict(),
            'target_net_state_dict': agent.target_net.state_dict(),
            'optimizer_state_dict': agent.optimizer.state_dict(),
            'n_observations': agent.n_observations,
            'n_actions': agent.n_actions,
        })
    
    elif "vae_feature_dqn" in agent_type.lower() or "vae-feature_dqn" in agent_type.lower():
        checkpoint.update({
            'policy_net_state_dict': agent.policy_net.state_dict(),
            'target_net_state_dict': agent.target_net.state_dict(),
            'vae_state_dict': agent.vae.state_dict(),  # Include even though frozen
            'optimizer_state_dict': agent.optimizer.state_dict(),
            'n_observations': agent.n_observations,
            'n_actions': agent.n_actions,
            'latent_dim': agent.latent_dim,
        })
    
    elif "vae_dqn" in agent_type.lower() or "vae-dqn" in agent_type.lower():
        checkpoint.update({
            'policy_net_state_dict': agent.policy_net.state_dict(),
            'target_net_state_dict': agent.target_net.state_dict(),
            'vae_state_dict': agent.vae.state_dict(),
            'optimizer_state_dict': agent.optimizer.state_dict(),
            'n_observations': agent.n_observations,
            'n_actions': agent.n_actions,
            'latent_dim': agent.vae.encoder[-1].out_features // 2,
        })
    
    torch.save(checkpoint, filepath)
    print(f"  [OK] Checkpoint saved: {filename}")
    return filepath

def load_agent_checkpoint(filepath, device='cpu'):
    """
    Load agent checkpoint from file.
    
    Returns:
        checkpoint dict with all saved information
    """
    checkpoint = torch.load(filepath, map_location=device)
    print(f"Loaded checkpoint: {filepath}")
    print(f"  Agent type: {checkpoint['agent_type']}")
    print(f"  Episode: {checkpoint['episode']}")
    print(f"  Avg reward: {checkpoint['avg_reward']:.2f}")
    return checkpoint
