import torch
import torch.nn as nn

class GRU_TimeSeries_Model(nn.Module):
    def __init__(self, num_features, num_timesteps, hidden_units=64, dropout=0.2):
        super(GRU_TimeSeries_Model, self).__init__()
        self.gru = nn.GRU(input_size=num_features, hidden_size=hidden_units, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_units, 1)

    def forward(self, x):
        # x shape: (batch_size, num_timesteps, num_features)
        gru_out, _ = self.gru(x)  # gru_out shape: (batch_size, num_timesteps, hidden_units)
        gru_out = self.dropout(gru_out[:, -1, :])  # Use the output of the last timestep
        out = self.fc(gru_out)  # out shape: (batch_size, 1)
        return out

model_cls = GRU_TimeSeries_Model
