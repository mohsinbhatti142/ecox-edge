import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import yaml

class CMAPSSDataset(Dataset):
    def __init__(self, config_path, mode='train', window_size=30, step_size=1):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.mode = mode
        self.window_size = window_size
        self.step_size = step_size
        self.scaler = MinMaxScaler()
        self.rul_cap = self.config['dataset']['rul_cap']  # 125
        
        # Load CMAPSS FD001
        train_df = pd.read_csv(self.config['dataset']['train_path'], sep='\\s+', header=None)
        test_df = pd.read_csv(self.config['dataset']['test_path'], sep='\\s+', header=None)
        rul_df = pd.read_csv(self.config['dataset']['rul_path'], sep='\\s+', header=None)
        
        # Unit ID, time, 3 ops + 26 sensors → select 14 informative (drop constants per paper)
        sensor_cols = [5,9,10,14,20,22] + list(range(11,21,1)) + [23,24]  # 14 sensors example; adjust if needed
        self.train_df = train_df.iloc[:, sensor_cols]
        self.test_df = test_df.iloc[:, sensor_cols]
        self.ruls = rul_df.values.flatten()
        
        # Piecewise linear RUL (paper Sec 4.3)
        self.train_ruls = self._compute_rul(train_df.groupby(1).size().values)  # Group by unit
        self.test_ruls = self.ruls
        
        # Windows
        if mode == 'train':
            self.windows, self.labels = self._create_windows(self.train_df, self.train_ruls)
        else:
            self.windows, self.labels = self._create_windows(self.test_df, self.test_ruls)
    
    def _compute_rul(self, unit_lengths):
        ruls = []
        for length in unit_lengths:
            early = np.minimum(np.arange(length), self.rul_cap)
            late = self.rul_cap - np.maximum(0, np.arange(length) - self.rul_cap)
            ruls.extend(np.maximum(early, late))
        return np.array(ruls)
    
    def _create_windows(self, df, ruls):
        scaler = MinMaxScaler()
        df_scaled = scaler.fit_transform(df)
        windows, labels = [], []
        for start in range(0, len(df_scaled) - self.window_size, self.step_size):
            windows.append(df_scaled[start:start + self.window_size])
            labels.append(ruls[start + self.window_size - 1])
        return np.array(windows), np.array(labels)
    
    def __len__(self):
        return len(self.windows)
    
    def __getitem__(self, idx):
        return torch.FloatTensor(self.windows[idx]), torch.FloatTensor([self.labels[idx]])

