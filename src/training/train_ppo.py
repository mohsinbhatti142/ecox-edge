import yaml
import torch
import gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from src.models.cnn_transformer import CNNTransformer
from src.models.ppo_agent import EcoXMDPEnv
import os

def train_ppo(config_path, device='cpu'):
    config = yaml.safe_load(open(config_path))
    
    # Load predictor for MDP
    predictor = CNNTransformer(...)  # Load checkpoint
    predictor.load_state_dict(torch.load(config['predictor']['checkpoint_dir'] + '/cnn_transformer.pth'))
    predictor.eval()
    
    # Load data for env
    from data.milling_dataset import MillingDataset
    ds = MillingDataset(config_path, mode='train')
    runs = ds.runs  # Raw runs
    
    env = DummyVecEnv([lambda: EcoXMDPEnv(predictor, runs, config)])
    
    model = PPO(
        'MlpPolicy',
        env,
        learning_rate=config['ppo']['lr'],
        n_steps=2048,
        batch_size=config['ppo']['batch_size'],
        n_epochs=config['ppo']['ppo_epochs'],
        gamma=config['ppo']['gamma'],
        gae_lambda=config['ppo']['gae_lambda'],
        clip_range=config['ppo']['clip_epsilon'],
        verbose=1
    )
    
    model.learn(total_timesteps=config['ppo']['n_episodes'] * 1000)
    
    os.makedirs(config['ppo']['checkpoint_dir'], exist_ok=True)
    model.save(os.path.join(config['ppo']['checkpoint_dir'], 'ppo_agent'))
    print('✅ PPO trained & saved')

