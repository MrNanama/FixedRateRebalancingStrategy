import torch
import torch.nn as nn

class Attention(nn.Module):
    def __init__(self, hidden_size):
        super(Attention, self).__init__()
        self.attention_weights_layer = nn.Linear(hidden_size, 1)

    def forward(self, lstm_output):
        # lstm_output is of shape (batch_size, num_timesteps, hidden_size)
        attention_scores = self.attention_weights_layer(lstm_output)
        attention_weights = torch.softmax(attention_scores, dim=1)
        # Weighted sum of lstm_output with attention_weights
        context_vector = torch.sum(attention_weights * lstm_output, dim=1)
        return context_vector

class LSTM_Attention_TimeSeries_Model(nn.Module):
    def __init__(self, num_features, num_timesteps):
        super(LSTM_Attention_TimeSeries_Model, self).__init__()
        self.num_lstm_layers = 2
        self.hidden_size = 64
        self.dropout_rate = 0.2

        self.lstm = nn.LSTM(input_size=num_features, 
                            hidden_size=self.hidden_size, 
                            num_layers=self.num_lstm_layers, 
                            batch_first=True)

        self.attention = Attention(self.hidden_size)
        self.dropout = nn.Dropout(self.dropout_rate)
        self.fc = nn.Linear(self.hidden_size, 1)

    def forward(self, x):
        # x is expected to be of shape (batch_size, num_timesteps, num_features)
        lstm_out, _ = self.lstm(x)
        # Apply attention mechanism
        attention_out = self.attention(lstm_out)
        dropout_out = self.dropout(attention_out)
        output = self.fc(dropout_out)
        return output

model_cls = LSTM_Attention_TimeSeries_Model
