import torch
import torch.nn as nn
import torch.nn.functional as F

class Attention(nn.Module):
    def __init__(self, hidden_size):
        super(Attention, self).__init__()
        self.attention_weights = nn.Linear(hidden_size, 1)

    def forward(self, lstm_output):
        # lstm_output has shape (batch_size, num_timesteps, hidden_size)
        attention_scores = self.attention_weights(lstm_output)
        attention_scores = F.softmax(attention_scores, dim=1)
        # Apply attention weights
        context_vector = torch.sum(attention_scores * lstm_output, dim=1)
        return context_vector

class BidirectionalLSTMAttentionTimeSeriesModel(nn.Module):
    def __init__(self, num_features, num_timesteps):
        super(BidirectionalLSTMAttentionTimeSeriesModel, self).__init__()
        self.bilstm = nn.LSTM(input_size=num_features,
                              hidden_size=50,
                              num_layers=1,
                              dropout=0.2,
                              bidirectional=True,
                              batch_first=True)
        self.attention = Attention(hidden_size=100)  # 50 hidden units * 2 for bidirectional
        self.fc = nn.Linear(100, 1)

    def forward(self, x):
        # x has shape (batch_size, num_timesteps, num_features)
        lstm_out, _ = self.bilstm(x)
        # Apply attention mechanism
        context_vector = self.attention(lstm_out)
        output = self.fc(context_vector)
        return output

model_cls = BidirectionalLSTMAttentionTimeSeriesModel
