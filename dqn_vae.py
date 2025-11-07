import torch
import torch.nn as nn
import torch.optim as optim
import random
from replay_buffer import ReplayBuffer, Transition
from vae import VAE, vae_loss_function
from utils import find_knn_batch
from dqn_standard import DQN

class VAEDQNAgent:
    def __init__(self, n_observations, n_actions, latent_dim, learning_rate=1e-4, gamma=0.99, 
                 epsilon_start=0.9, epsilon_end=0.05, epsilon_decay=1000, vae_beta=0.1,
                 buffer_size=10000, vae_update_frequency=3):
        self.n_observations = n_observations
        self.n_actions = n_actions
        self.gamma = gamma
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.steps_done = 0
        self.vae_beta = vae_beta
        self.buffer_size = buffer_size
        self.vae_update_frequency = vae_update_frequency
        self.optimization_steps = 0  # Counter for VAE update frequency

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.policy_net = DQN(n_observations, n_actions).to(self.device)
        self.target_net = DQN(n_observations, n_actions).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.vae = VAE(n_observations, latent_dim).to(self.device)

        self.optimizer = optim.Adam(list(self.policy_net.parameters()) + list(self.vae.parameters()), lr=learning_rate)
        self.memory = ReplayBuffer(self.buffer_size)

    def select_action(self, state):
        sample = random.random()
        eps_threshold = self.epsilon_end + (self.epsilon_start - self.epsilon_end) * \
            (1. - min(1., self.steps_done / self.epsilon_decay))
        self.steps_done += 1
        if sample > eps_threshold:
            with torch.no_grad():
                return self.policy_net(state).max(1)[1].view(1, 1)
        else:
            return torch.tensor([[random.randrange(self.n_actions)]], device=self.device, dtype=torch.long)

    def optimize_model(self, batch_size, k=3):
        if len(self.memory) < batch_size:
            return
        
        transitions = self.memory.sample(batch_size)
        batch = Transition(*zip(*transitions))

        non_final_mask = torch.tensor(tuple(map(lambda s: s is not None, batch.next_state)), device=self.device, dtype=torch.bool)
        non_final_next_states = torch.cat([s for s in batch.next_state if s is not None])

        state_batch = torch.cat(batch.state)
        action_batch = torch.cat(batch.action)
        reward_batch = torch.cat(batch.reward)

        # DQN loss (always computed)
        state_action_values = self.policy_net(state_batch).gather(1, action_batch)
        next_state_values = torch.zeros(batch_size, device=self.device)
        next_state_values[non_final_mask] = self.target_net(non_final_next_states).max(1)[0].detach()
        expected_state_action_values = (next_state_values * self.gamma) + reward_batch
        dqn_loss = nn.functional.smooth_l1_loss(state_action_values, expected_state_action_values.unsqueeze(1))

        # VAE loss (only computed every vae_update_frequency steps)
        # This reduces computational overhead while still training the VAE effectively
        if self.optimization_steps % self.vae_update_frequency == 0:
            # Use cached state tensor for efficiency
            all_states = self.memory.get_all_states()
            
            # Only compute VAE loss if we have enough states for k-NN
            if all_states is not None and len(all_states) >= k:
                # Vectorized batch k-NN computation - much faster than looping!
                knn_states, _, _ = find_knn_batch(state_batch, all_states, k)
                knn_targets = knn_states.mean(dim=1)  # Average over k neighbors
                
                recon_batch, mu, log_var = self.vae(state_batch)
                vae_loss = vae_loss_function(recon_batch, knn_targets, mu, log_var)
                
                # Total loss with VAE component
                loss = dqn_loss + self.vae_beta * vae_loss
            else:
                # Not enough states yet, just use DQN loss
                loss = dqn_loss
        else:
            # Skip VAE this step, just use DQN loss
            loss = dqn_loss
        
        self.optimization_steps += 1

        self.optimizer.zero_grad()
        loss.backward()
        for param in self.policy_net.parameters():
            param.grad.data.clamp_(-1, 1)
        self.optimizer.step()

    def update_target_net(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())
