import torch
import torch.nn as nn

class LSTMTimeSeriesModel(nn.Module):
    def __init__(self, num_features, num_timesteps):
        super(LSTMTimeSeriesModel, self).__init__()
        self.lstm = nn.LSTM(input_size=num_features, 
                            hidden_size=64, 
                            num_layers=2, 
                            dropout=0.2, 
                            bidirectional=False, 
                            batch_first=True)
        self.fc = nn.Linear(64, 1)

    def forward(self, x):
        # x shape: (batch_size, num_timesteps, num_features)
        lstm_out, _ = self.lstm(x)
        # Take the output of the last time step
        last_out = lstm_out[:, -1, :]
        out = self.fc(last_out)
        return out

model_cls = LSTMTimeSeriesModel