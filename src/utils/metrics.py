import torch
import numpy as np
from sklearn.metrics import r2_score, mean_squared_error

def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

def r2(y_true, y_pred):
    return r2_score(y_true, y_pred)

def cmapss_score(y_true, y_pred):
    d = y_pred - y_true
    s = np.zeros_like(d)
    s[d < 0] = np.exp(-d[d < 0] / 13) - 1
    s[d >= 0] = np.exp(d[d >= 0] / 10) - 1
    return np.sum(s)

