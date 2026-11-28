import os, random
import numpy as np
import torch
_SEED = 10
random.seed(_SEED); np.random.seed(_SEED); torch.manual_seed(_SEED)
import torch
import torch.nn as nn

class GRU_TimeSeries_Model(nn.Module):
    def __init__(self, num_features, num_timesteps):
        super(GRU_TimeSeries_Model, self).__init__()
        self.gru_hidden_size = 64
        self.num_gru_layers = 2
        self.dropout = 0.2
        
        self.gru = nn.GRU(input_size=num_features, 
                          hidden_size=self.gru_hidden_size, 
                          num_layers=self.num_gru_layers, 
                          batch_first=True, 
                          dropout=self.dropout)
        
        self.fc = nn.Linear(self.gru_hidden_size, 1)

    def forward(self, x):
        # x shape: (batch_size, num_timesteps, num_features)
        gru_out, _ = self.gru(x)
        # Take the output of the last time step
        last_gru_output = gru_out[:, -1, :]
        # Pass through the fully connected layer
        output = self.fc(last_gru_output)
        return output

model_cls = GRU_TimeSeries_Model