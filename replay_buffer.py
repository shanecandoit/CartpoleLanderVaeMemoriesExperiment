import random
import torch
from collections import deque, namedtuple

Transition = namedtuple('Transition', ('state', 'action', 'reward', 'next_state', 'done'))

class ReplayBuffer:
    def __init__(self, capacity):
        self.memory = deque([], maxlen=capacity)
        self._state_cache = None
        self._cache_dirty = True

    def push(self, *args):
        """Save a transition"""
        self.memory.append(Transition(*args))
        self._cache_dirty = True  # Invalidate cache when new data added

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)
    
    def get_all_states(self):
        """
        Get cached tensor of all states in buffer.
        
        This caches the concatenated state tensor to avoid rebuilding it
        every time, which provides significant speedup.
        
        Returns:
            torch.Tensor: (buffer_size, state_dim) tensor of all states
        """
        if self._cache_dirty or self._state_cache is None:
            if len(self.memory) > 0:
                self._state_cache = torch.cat([t.state for t in self.memory])
            else:
                self._state_cache = None
            self._cache_dirty = False
        return self._state_cache

    def __len__(self):
        return len(self.memory)
