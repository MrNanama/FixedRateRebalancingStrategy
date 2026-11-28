import torch
import torch.nn as nn

class AttentionLSTMTimeSeriesModel(nn.Module):
    def __init__(self, num_features, num_timesteps):
        super(AttentionLSTMTimeSeriesModel, self).__init__()
        self.lstm = nn.LSTM(input_size=num_features, 
                            hidden_size=64, 
                            num_layers=2, 
                            dropout=0.2, 
                            bidirectional=False, 
                            batch_first=True)
        self.attention_layer = nn.Linear(64, 32)
        self.context_vector = nn.Linear(32, 1, bias=False)
        self.fc = nn.Linear(64, 1)

    def attention(self, lstm_out):
        # Apply attention mechanism
        attention_scores = self.attention_layer(lstm_out)
        attention_weights = torch.tanh(attention_scores)
        attention_weights = self.context_vector(attention_weights)
        attention_weights = torch.softmax(attention_weights, dim=1)
        # Weighted sum of LSTM outputs
        context_vector = torch.sum(attention_weights * lstm_out, dim=1)
        return context_vector

    def forward(self, x):
        # x shape: (batch_size, num_timesteps, num_features)
        lstm_out, _ = self.lstm(x)
        # Apply attention
        context_vector = self.attention(lstm_out)
        out = self.fc(context_vector)
        return out

model_cls = AttentionLSTMTimeSeriesModel
