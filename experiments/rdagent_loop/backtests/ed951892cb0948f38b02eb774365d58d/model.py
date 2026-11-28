import torch
import torch.nn as nn

class LSTMTimeSeriesModel(nn.Module):
    def __init__(self, num_features, num_timesteps):
        super(LSTMTimeSeriesModel, self).__init__()
        self.lstm = nn.LSTM(input_size=num_features, 
                            hidden_size=50, 
                            num_layers=1, 
                            dropout=0.2, 
                            bidirectional=False, 
                            batch_first=True)
        self.fc = nn.Linear(50, 1)

    def forward(self, x):
        # x has shape (batch_size, num_timesteps, num_features)
        lstm_out, _ = self.lstm(x)
        # Take the output of the last time step
        last_time_step_output = lstm_out[:, -1, :]
        output = self.fc(last_time_step_output)
        return output

model_cls = LSTMTimeSeriesModel