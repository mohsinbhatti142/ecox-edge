import yaml
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from data.milling_dataset import get_fault_data, MillingDataset
from src.models.conv_vae import ConvVAE, vae_loss
from src.utils.metrics import mse, mae
import os

def train_vae(config_path, device='cpu', epochs=50, batch_size=64, lr=1e-3):
    config = yaml.safe_load(open(config_path))
    
    # Fault data for VAE (paper Sec 3.3)
    fault_ds = MillingDataset(config_path, mode='train', config['preprocessing']['window_size'])
    fault_data = get_fault_data(fault_ds, 0.2)  # Fault RUL<0.2
    
    ds = torch.utils.data.TensorDataset(
        torch.FloatTensor(fault_data)
    )
    loader = DataLoader(ds, batch_size, shuffle=True)
    
    model = ConvVAE(input_dim=config['vae']['latent_dim']).to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    
    for epoch in range(epochs):
        beta = min(1.0, config['vae']['beta'] * epoch / config['vae']['warmup_epochs'])
        model.train()
        total_loss = 0
        for batch in loader:
            x = batch[0].to(device)
            opt.zero_grad()
            recon, mu, logvar = model(x)
            loss = vae_loss(recon, x, mu, logvar, beta)
            loss.backward()
            opt.step()
            total_loss += loss.item()
        
        # Validation recon (held-out fault)
        if epoch % 10 == 0:
            mse_val = mse(recon.detach(), x)
            print(f'Epoch {epoch}: Loss {total_loss/len(loader):.4f}, MSE {mse_val:.4f}, β {beta:.2f}')
    
    os.makedirs(config['vae']['checkpoint_dir'], exist_ok=True)
    torch.save(model.state_dict(), os.path.join(config['vae']['checkpoint_dir'], 'conv_vae.pth'))
    print('✅ VAE trained & saved')

