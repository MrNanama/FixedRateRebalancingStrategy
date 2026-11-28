import torch
import torch.nn as nn

class GRU_TimeSeries_Model_v2(nn.Module):
    def __init__(self, num_features, num_timesteps):
        super(GRU_TimeSeries_Model_v2, self).__init__()
        self.num_gru_layers = 3
        self.hidden_size = 32
        self.dropout_rate = 0.3
        
        self.gru = nn.GRU(input_size=num_features, 
                          hidden_size=self.hidden_size, 
                          num_layers=self.num_gru_layers, 
                          batch_first=True)
        
        self.dropout = nn.Dropout(self.dropout_rate)
        self.fc = nn.Linear(self.hidden_size, 1)

    def forward(self, x):
        # x is expected to be of shape (batch_size, num_timesteps, num_features)
        gru_out, _ = self.gru(x)
        # Take the output from the last time step
        last_time_step_out = gru_out[:, -1, :]
        dropout_out = self.dropout(last_time_step_out)
        output = self.fc(dropout_out)
        return output

model_cls = GRU_TimeSeries_Model_v2
