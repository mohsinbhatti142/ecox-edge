import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class ConvVAE(nn.Module):
    """Convolutional VAE from paper Table 5 (Sec 3.3)"""
    def __init__(self, input_dim=6, latent_dim=32):
        super(ConvVAE, self).__init__()
        T_win = 60  # From config
        self.latent_dim = latent_dim
        
        # Encoder Table 5
        self.encoder = nn.Sequential(
            nn.Conv1d(input_dim, 64, kernel_size=3, stride=1, padding=1),  # BN ReLU implied in training
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Flatten()
        )
        encoder_fc_size = 256 * ((T_win // 4))  # Stride 1+2+2 = /4
        self.fc_mu = nn.Linear(encoder_fc_size, latent_dim)
        self.fc_logvar = nn.Linear(encoder_fc_size, latent_dim)
        
        # Decoder
        self.fc_decode = nn.Linear(latent_dim, encoder_fc_size)
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(256, 128, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.ConvTranspose1d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, input_dim, kernel_size=1)  # Reconstruction head
        )
    
    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        h = self.fc_decode(z)
        h = h.view(h.size(0), 256, -1)  # Reshape
        return self.decoder(h)
    
    def forward(self, x):
        # x: [B, T, D] → [B, D, T]
        x = x.transpose(1, 2)
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon.transpose(1, 2), mu, logvar  # Back [B, T, D]

def vae_loss(recon_x, x, mu, logvar, beta=1.0):
    mse = F.mse_loss(recon_x, x, reduction='sum')
    kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return mse + beta * kld

