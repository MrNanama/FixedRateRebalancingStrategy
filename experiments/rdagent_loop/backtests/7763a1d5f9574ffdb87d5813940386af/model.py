import torch
import torch.nn as nn
import torch.nn.functional as F

class GRUAttentionTimeSeriesModel(nn.Module):
    def __init__(self, num_features, num_timesteps):
        super(GRUAttentionTimeSeriesModel, self).__init__()
        self.num_gru_layers = 2
        self.gru_units_layer1 = 64
        self.gru_units_layer2 = 32
        self.dropout = 0.2
        self.attention_size = 16
        
        self.gru1 = nn.GRU(input_size=num_features, hidden_size=self.gru_units_layer1, 
                           num_layers=1, batch_first=True, dropout=self.dropout)
        self.gru2 = nn.GRU(input_size=self.gru_units_layer1, hidden_size=self.gru_units_layer2, 
                           num_layers=1, batch_first=True, dropout=self.dropout)
        self.attention_layer = nn.Linear(self.gru_units_layer2, self.attention_size)
        self.context_vector = nn.Linear(self.attention_size, 1, bias=False)
        self.fc = nn.Linear(self.gru_units_layer2, 1)

    def attention(self, gru_output):
        # Apply attention mechanism
        attention_weights = F.tanh(self.attention_layer(gru_output))
        attention_weights = self.context_vector(attention_weights)
        attention_weights = F.softmax(attention_weights, dim=1)
        # Compute the context vector
        context_vector = torch.sum(attention_weights * gru_output, dim=1)
        return context_vector

    def forward(self, x):
        # x shape: (batch_size, num_timesteps, num_features)
        out, _ = self.gru1(x)
        out, _ = self.gru2(out)
        # Apply attention
        context_vector = self.attention(out)
        # Pass through the fully connected layer
        out = self.fc(context_vector)
        return out

model_cls = GRUAttentionTimeSeriesModel
