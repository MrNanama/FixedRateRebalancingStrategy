import torch
import torch.nn as nn

class GRUTimeSeriesModel(nn.Module):
    def __init__(self, num_features, num_timesteps):
        super(GRUTimeSeriesModel, self).__init__()
        self.num_gru_layers = 2
        self.gru_units_layer1 = 64
        self.gru_units_layer2 = 32
        self.dropout = 0.2
        
        self.gru1 = nn.GRU(input_size=num_features, hidden_size=self.gru_units_layer1, 
                           num_layers=1, batch_first=True, dropout=self.dropout)
        self.gru2 = nn.GRU(input_size=self.gru_units_layer1, hidden_size=self.gru_units_layer2, 
                           num_layers=1, batch_first=True, dropout=self.dropout)
        self.fc = nn.Linear(self.gru_units_layer2, 1)

    def forward(self, x):
        # x shape: (batch_size, num_timesteps, num_features)
        out, _ = self.gru1(x)
        out, _ = self.gru2(out)
        out = out[:, -1, :]  # Get the output of the last timestep
        out = self.fc(out)
        return out

model_cls = GRUTimeSeriesModel