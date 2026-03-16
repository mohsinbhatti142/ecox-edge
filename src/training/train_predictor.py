import yaml
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from data.milling_dataset import MillingDataset
from src.models.cnn_transformer import CNNTransformer
from src.utils.metrics import rmse, r2_score
from src.training.train_vae import train_vae  # Sequential
import os
from src.preprocessing.preprocessor import EcoXPreprocessor

def train_predictor(config_path, device='cpu', epochs=50, batch_size=64, lr=1e-3):
    config = yaml.safe_load(open(config_path))
    
    # Sequential: Train VAE first for aug
    train_vae(config_path, device)
    
    # Load augmented data
    ds = MillingDataset(config_path, mode='train')
    loader = DataLoader(ds, batch_size, shuffle=True)
    
    model = CNNTransformer(
        input_dim=config['predictor']['cnn_filters'],
        d_model=config['predictor']['d_model'],
        n_heads=config['predictor']['n_heads'],
        n_layers=config['predictor']['n_transformer_layers'],
        ffn_dim=config['predictor']['ffn_dim'],
        dropout=config['predictor']['dropout']
    ).to(device)
    
    opt = optim.Adam(model.parameters(), lr=lr)
    criterion = torch.nn.MSELoss()
    
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            pred = model(x)
            loss = criterion(pred.squeeze(), y)
            loss.backward()
            opt.step()
            total_loss += loss.item()
        
        if epoch % 10 == 0:
            print(f'Epoch {epoch}: Avg Loss {total_loss/len(loader):.4f}')
    
    os.makedirs(config['predictor']['checkpoint_dir'], exist_ok=True)
    torch.save(model.state_dict(), os.path.join(config['predictor']['checkpoint_dir'], 'cnn_transformer.pth'))
    print('✅ Predictor trained & saved')

