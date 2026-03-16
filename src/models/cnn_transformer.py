import torch
import torch.nn as nn

class CNNTransformer(nn.Module):
    """Hybrid CNN-Transformer Table 6 (Sec 3.4)"""
    def __init__(self, input_dim=6, d_model=128, n_heads=4, n_layers=2, ffn_dim=256, dropout=0.2):
        super().__init__()
        self.d_model = d_model
        
        # CNN Local Features (3 blocks)
        self.cnn = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(input_dim if i==0 else 128, 128, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm1d(128),
                nn.ReLU(),
                nn.MaxPool1d(2)
            ) for i in range(3)
        ])
        
        # Pos embed + project to d_model
        self.pos_proj = nn.Linear(128 * (60 // 8), d_model)  # T=60 /2^3=7.5→8
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model, n_heads, ffn_dim, dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, n_layers)
        
        self.regressor = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )
    
    def forward(self, x):
        # x [B,T,D=6]
        x = x.transpose(1, 2)  # [B,D,T]
        for conv_block in self.cnn:
            x = conv_block(x)
        x = x.transpose(1, 2).flatten(1)  # Global flatten
        x = self.pos_proj(x).unsqueeze(1)  # [B,1,d_model]
        x = self.transformer(x)
        return self.regressor(x.squeeze(1))

