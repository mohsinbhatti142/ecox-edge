import shap
import torch
import numpy as np
from src.utils.visualizer import plot_shap_importance

def explain_model(model, background_data, test_data, config):
    model.eval()
    device = next(model.parameters()).device
    
    background = torch.FloatTensor(background_data).to(device)
    test_tensor = torch.FloatTensor(test_data).to(device)
    
    explainer = shap.KernelExplainer(model, background.cpu().numpy())
    shap_vals = explainer.shap_values(test_tensor.cpu().numpy()[:500])  # Paper: test=500
    
    features = ['smcAC', 'smcDC', 'vib_table', 'vib_spindle', 'AE_table', 'AE_spindle']
    plot_shap_importance(shap_vals, features, config['shap']['output_dir'] + '/shap_importance.png')
    
    print('✅ SHAP analysis complete (KernelSHAP bg=100 test=500)')

