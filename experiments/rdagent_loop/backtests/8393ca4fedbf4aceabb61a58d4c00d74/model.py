import torch
import torch.nn as nn

class Transformer_TimeSeries_Model(nn.Module):
    def __init__(self, num_features, num_timesteps):
        super(Transformer_TimeSeries_Model, self).__init__()
        self.hidden_size = 64
        self.num_attention_heads = 4
        self.dropout_rate = 0.2
        
        self.transformer_encoder_layer = nn.TransformerEncoderLayer(d_model=self.hidden_size, 
                                                                    nhead=self.num_attention_heads, 
                                                                    dropout=self.dropout_rate)
        self.transformer_encoder = nn.TransformerEncoder(self.transformer_encoder_layer, 
                                                         num_layers=1)
        
        self.fc = nn.Linear(self.hidden_size, 1)
        self.input_projection = nn.Linear(num_features, self.hidden_size)

    def forward(self, x):
        # x is expected to be of shape (batch_size, num_timesteps, num_features)
        # Transpose to (num_timesteps, batch_size, num_features) for transformer
        x = x.permute(1, 0, 2)
        
        # Project input to the hidden size
        x = self.input_projection(x)
        
        # Transformer encoder expects input of shape (num_timesteps, batch_size, hidden_size)
        transformer_out = self.transformer_encoder(x)
        
        # Take the output from the last time step
        last_time_step_out = transformer_out[-1, :, :]
        
        # Pass through fully connected layer
        output = self.fc(last_time_step_out)
        return output

model_cls = Transformer_TimeSeries_Model
