import os, random
import numpy as np
import torch
_SEED = 10
random.seed(_SEED); np.random.seed(_SEED); torch.manual_seed(_SEED)
import torch
import torch.nn as nn

class LSTM_TimeSeries_Model_v2(nn.Module):
    def __init__(self, num_features, num_timesteps):
        super(LSTM_TimeSeries_Model_v2, self).__init__()
        self.num_lstm_layers = 2
        self.hidden_size = 64
        self.dropout_rate = 0.2
        
        self.lstm = nn.LSTM(input_size=num_features, 
                            hidden_size=self.hidden_size, 
                            num_layers=self.num_lstm_layers, 
                            batch_first=True)
        
        self.dropout = nn.Dropout(self.dropout_rate)
        self.fc = nn.Linear(self.hidden_size, 1)

    def forward(self, x):
        # x is expected to be of shape (batch_size, num_timesteps, num_features)
        lstm_out, _ = self.lstm(x)
        # Take the output from the last time step
        last_time_step_out = lstm_out[:, -1, :]
        dropout_out = self.dropout(last_time_step_out)
        output = self.fc(dropout_out)
        return output

model_cls = LSTM_TimeSeries_Model_v2
