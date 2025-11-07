import torch
import torch.nn as nn
import torch.optim as optim
import random
from replay_buffer import ReplayBuffer, Transition
from vae import VAE
from dqn_standard import DQN

class VAEFeatureDQNAgent:
    """
    DQN agent that operates on VAE latent features.
    
    Key differences from standard DQN:
    1. Loads a pretrained VAE encoder (frozen)
    2. DQN network takes latent_dim as input (not n_observations)
    3. All states are encoded to latent space before Q-value computation
    4. VAE is NOT trained - only used for feature extraction
    """
    
    def __init__(self, n_observations, n_actions, latent_dim,
                 learning_rate=1e-4, gamma=0.99,
                 epsilon_start=0.9, epsilon_end=0.05, epsilon_decay=1000,
                 buffer_size=10000, pretrained_vae_path=None):
        self.n_observations = n_observations
        self.n_actions = n_actions
        self.latent_dim = latent_dim
        self.gamma = gamma
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.steps_done = 0
        self.buffer_size = buffer_size

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load pretrained VAE (frozen for feature extraction only)
        self.vae = VAE(n_observations, latent_dim).to(self.device)
        if pretrained_vae_path:
            checkpoint = torch.load(pretrained_vae_path, map_location=self.device)
            self.vae.load_state_dict(checkpoint['vae_state_dict'])
            print(f"[OK] Loaded pretrained VAE from: {pretrained_vae_path}")
            print(f"  - Trained for {checkpoint.get('episodes_trained', 'unknown')} episodes")
        else:
            print("[WARNING] No pretrained VAE provided, using randomly initialized VAE")
        
        # Freeze VAE parameters (no training)
        for param in self.vae.parameters():
            param.requires_grad = False
        self.vae.eval()  # Always in eval mode

        # DQN operates on latent space (latent_dim input, not n_observations)
        self.policy_net = DQN(latent_dim, n_actions).to(self.device)
        self.target_net = DQN(latent_dim, n_actions).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        # Only optimize DQN parameters (VAE is frozen)
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)
        self.memory = ReplayBuffer(self.buffer_size)

    def encode_state(self, state):
        """
        Encode raw state to VAE latent representation.
        Uses mean of latent distribution (deterministic encoding).
        """
        with torch.no_grad():
            h = self.vae.encoder(state)
            mu, log_var = torch.chunk(h, 2, dim=-1)
            return mu  # Use mean, not sampled z (deterministic)

    def select_action(self, state):
        """
        Select action using epsilon-greedy policy on latent features.
        """
        sample = random.random()
        eps_threshold = self.epsilon_end + (self.epsilon_start - self.epsilon_end) * \
            (1. - min(1., self.steps_done / self.epsilon_decay))
        self.steps_done += 1
        
        if sample > eps_threshold:
            with torch.no_grad():
                # Encode state to latent space
                z = self.encode_state(state)
                # Get Q-values from latent features
                return self.policy_net(z).max(1)[1].view(1, 1)
        else:
            return torch.tensor([[random.randrange(self.n_actions)]], 
                              device=self.device, dtype=torch.long)

    def optimize_model(self, batch_size):
        """
        Train DQN on latent features (VAE remains frozen).
        """
        if len(self.memory) < batch_size:
            return
        
        transitions = self.memory.sample(batch_size)
        batch = Transition(*zip(*transitions))

        non_final_mask = torch.tensor(
            tuple(map(lambda s: s is not None, batch.next_state)),
            device=self.device, dtype=torch.bool
        )
        non_final_next_states = torch.cat([s for s in batch.next_state if s is not None])

        state_batch = torch.cat(batch.state)
        action_batch = torch.cat(batch.action)
        reward_batch = torch.cat(batch.reward)

        # Encode states to latent space (VAE frozen, no gradients)
        with torch.no_grad():
            z_batch = self.encode_state(state_batch)
            z_next_batch = self.encode_state(non_final_next_states)

        # Standard DQN loss computation (in latent space)
        state_action_values = self.policy_net(z_batch).gather(1, action_batch)

        next_state_values = torch.zeros(batch_size, device=self.device)
        next_state_values[non_final_mask] = self.target_net(z_next_batch).max(1)[0].detach()
        
        expected_state_action_values = (next_state_values * self.gamma) + reward_batch

        criterion = nn.SmoothL1Loss()
        loss = criterion(state_action_values, expected_state_action_values.unsqueeze(1))

        # Optimize only DQN (VAE is frozen)
        self.optimizer.zero_grad()
        loss.backward()
        for param in self.policy_net.parameters():
            param.grad.data.clamp_(-1, 1)
        self.optimizer.step()

    def update_target_net(self):
        """Update target network with policy network weights."""
        self.target_net.load_state_dict(self.policy_net.state_dict())
