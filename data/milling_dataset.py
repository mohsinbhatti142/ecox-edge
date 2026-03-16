import os
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import MinMaxScaler
import yaml

class MillingDataset(Dataset):
    def __init__(self, config_path, mode='train', window_size=60, step_size=10):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.mode = mode
        self.window_size = window_size
        self.step_size = step_size
        self.scaler = MinMaxScaler()
        
        # Load .mat via h5py (compatible with configs)
        mat_path = self.config['dataset']['mat_path']
        self.runs = self._load_milling_data(mat_path)
        
        # RUL labels: linear degradation 1 - t/T_max per run
        self.ruls = []
        for run_len in [len(run) for run in self.runs]:
            t = np.arange(run_len)
            rul = 1.0 - t / (run_len - 1.0)
            self.ruls.append(rul)
        
        # Split per config
        train_runs = self.config['dataset']['train_runs']
        test_runs = self.config['dataset']['test_runs']
        
        if mode == 'train':
            self.run_indices = train_runs
        else:
            self.run_indices = test_runs
        
        # Preprocess all selected runs (fit scaler on train)
        all_data = []
        for idx in self.run_indices:
            run = self.runs[idx]
            run_scaled = self.scaler.fit_transform(run) if mode == 'train' else self.scaler.transform(run)
            all_data.append(run_scaled)
        self.data = all_data
        
        self.windows, self.labels = self._create_windows()
    
    def _load_milling_data(self, file_path):
        print(f"[INFO] Loading Milling from {file_path}")
        with h5py.File(file_path, 'r') as f:
            mill = f['mill']
            runs = []
            for i in range(mill.shape[1]):
                run = mill[0, i]
                sensors = []
                for field in ['smcAC', 'smcDC', 'vib_table', 'vib_spindle', 'AE_table', 'AE_spindle']:
                    data = run[field][:]
                    sensors.append(data.flatten())
                multivariate_run = np.column_stack(sensors)
                if len(multivariate_run) > 100:
                    runs.append(multivariate_run)
        print(f"✅ Loaded {len(runs)} valid runs")
        return runs
    
    def _create_windows(self):
        windows = []
        labels = []
        for run_scaled, run_rul in zip(self.data, [self.ruls[i] for i in self.run_indices]):
            for start in range(0, len(run_scaled) - self.window_size, self.step_size):
                window = run_scaled[start:start + self.window_size]
                label = run_rul[start + self.window_size - 1]  # RUL at end of window
                windows.append(window)
                labels.append(label)
        return np.array(windows), np.array(labels)
    
    def __len__(self):
        return len(self.windows)
    
    def __getitem__(self, idx):
        return torch.FloatTensor(self.windows[idx]), torch.FloatTensor([self.labels[idx]])

# For fault data (VAE augmentation)
def get_fault_data(dataset, fault_threshold=0.2):
    fault_windows = []
    for i in range(len(dataset)):
        _, label = dataset[i]
        if label < fault_threshold:
            window, _ = dataset[i]
            fault_windows.append(window.numpy())
    return np.array(fault_windows)

