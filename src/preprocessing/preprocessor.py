import numpy as np
from scipy import signal
from scipy.signal import welch
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import Dataset

class EcoXPreprocessor:
    def __init__(self, config):
        self.config = config
        self.scaler = MinMaxScaler()
        self.window_size = config['preprocessing']['window_size']
        self.step_size = config['preprocessing']['step_size']
        self.butter_order = config['preprocessing']['butterworth_order']
        self.cutoff_fallback = config['preprocessing']['butterworth_cutoff_fallback']
    
    def adaptive_filter(self, data, fs=1000):  # Assume fs=1kHz milling
        """Sensor-adaptive Butterworth N=4 (paper Sec 3.2.1, Table 3)"""
        n_sensors = data.shape[1]
        filtered = np.zeros_like(data)
        for k in range(n_sensors):
            # PSD peak for f_dom
            f, psd = welch(data[:, k], fs=fs)
            f_dom = f[np.argmax(psd)]
            f_c = 1.5 * f_dom  # Margin
            f_c = min(f_c, fs * self.cutoff_fallback)
            b, a = signal.butter(self.butter_order, f_c / (fs / 2), btype='low')
            filtered[:, k] = signal.filtfilt(b, a, data[:, k])
        return filtered
    
    def process_run(self, run_data):
        # Filter
        run_filtered = self.adaptive_filter(run_data)
        # Normalize
        run_scaled = self.scaler.fit_transform(run_filtered)
        # Windows
        windows = []
        ruls = []
        T = len(run_scaled)
        for start in range(0, T - self.window_size, self.step_size):
            window = run_scaled[start:start + self.window_size]
            # RUL label
            remaining = T - (start + self.window_size)
            rul = min(1.0, remaining / T)  # Normalized
            windows.append(window)
            ruls.append(rul)
        return np.array(windows), np.array(ruls)
    
    def process_dataset_runs(self, runs, run_indices):
        all_windows = []
        all_ruls = []
        for idx in run_indices:
            windows, ruls = self.process_run(runs[idx])
            all_windows.append(windows)
            all_ruls.append(ruls)
        return np.vstack(all_windows), np.hstack(all_ruls)

