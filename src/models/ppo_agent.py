import torch
import torch.nn as nn
import gym
from gym import spaces
from torch.distributions import Categorical
import numpy as np

class EcoXMDPEnv(gym.Env):
    """Offline MDP Sec 3.5 (static dataset → episodes)"""
    def __init__(self, predictor_model, runs, config):
        super().__init__()
        self.predictor = predictor_model
        self.runs = runs
        self.config = config
        self.action_space = spaces.Discrete(3)  # Normal=0, Eco=1, Stop=2
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(3,))
        self.power_base = config['ppo']['power_base_w']
        self.power_active = config['ppo']['power_active_w']
        self.alpha = config['ppo']['alpha']
        self.lam = config['ppo']['lam']
        self.hi_threshold = config['ppo']['hi_terminal_threshold']
    
    def reset(self):
        self.run_idx = np.random.randint(len(self.runs))
        self.run_data = self.runs[self.run_idx]
        self.T_max = len(self.run_data)
        self.t = 0
        obs = self._get_obs()
        return obs, {}
    
    def _get_obs(self):
        # [ŷ_t, HI_t, Ê_t] Sec 3.5.1
        window = self.run_data[max(0, self.t-30):self.t]
        if len(window) < 30:
            pad = np.zeros((30-len(window), 6))
            window = np.vstack((pad, window))
        y_hat = self.predictor(torch.FloatTensor(window).unsqueeze(0)).item()
        hi = 1 - self.t / self.T_max
        e_hat = self.power_base + 0.5 * self.power_active  # Approx
        return np.array([y_hat, hi, e_hat], dtype=np.float32)
    
    def step(self, action):
        self.t += 1
        obs = self._get_obs()
        hi = obs[1]
        terminated = (action == 2) or (hi < self.hi_threshold)
        reward = self.alpha * (1 - obs[0]) - self.lam * obs[2]
        truncated = self.t >= self.T_max
        return obs, reward, terminated, truncated, {}

class PPOActorCritic(nn.Module):
    """PPO Table 7"""
    def __init__(self, state_dim=3, action_dim=3):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
            nn.Softmax(dim=-1)
        )
        self.critic = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
    
    def forward(self, state):
        policy = self.actor(state)
        value = self.critic(state)
        return policy, value

