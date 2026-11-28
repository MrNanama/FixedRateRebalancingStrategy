import torch
import torch.nn as nn
import torch.nn.functional as F

class GRU_Attention_TimeSeries_Model(nn.Module):
    def __init__(self, num_features, num_timesteps):
        super(GRU_Attention_TimeSeries_Model, self).__init__()
        self.gru_hidden_size = 64
        self.num_gru_layers = 2
        self.attention_size = 32
        self.dropout = 0.2
        
        self.gru = nn.GRU(input_size=num_features, 
                          hidden_size=self.gru_hidden_size, 
                          num_layers=self.num_gru_layers, 
                          batch_first=True, 
                          dropout=self.dropout)
        
        self.attention_layer = nn.Linear(self.gru_hidden_size, self.attention_size)
        self.attention_score = nn.Linear(self.attention_size, 1)
        
        self.fc = nn.Linear(self.gru_hidden_size, 1)

    def attention(self, gru_out):
        # Compute attention weights
        attn_weights = F.softmax(self.attention_score(torch.tanh(self.attention_layer(gru_out))), dim=1)
        # Compute the context vector as the weighted sum of GRU outputs
        context_vector = torch.sum(attn_weights * gru_out, dim=1)
        return context_vector

    def forward(self, x):
        # x shape: (batch_size, num_timesteps, num_features)
        gru_out, _ = self.gru(x)
        # Apply attention mechanism
        context_vector = self.attention(gru_out)
        # Pass through the fully connected layer
        output = self.fc(context_vector)
        return output

model_cls = GRU_Attention_TimeSeries_Model
