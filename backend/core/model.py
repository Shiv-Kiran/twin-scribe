import torch
import torch.nn as nn
from .mdn import MDNLayer

class HandwritingRNN(nn.Module):
    """
    Core RNN model for handwriting synthesis.
    
    Structure:
    1. Text Encoder: Maps characters to embeddings.
    2. RNN Decoder (LSTM): Generates hidden states from previous strokes and text context.
    3. MDN Head: Predicts parameters for the next stroke distribution.
    """
    def __init__(
        self, 
        vocab_size: int, 
        embedding_dim: int = 64,
        hidden_dim: int = 256, 
        num_layers: int = 3,
        num_mixtures: int = 20
    ):
        super(HandwritingRNN, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # 1. Text Embedding
        self.text_embedding = nn.Embedding(vocab_size, embedding_dim)
        
        # 2. RNN Layers
        # Input to LSTM: [previous_stroke (3) + text_context (embedding_dim)]
        # Stroke input format: [dx, dy, eos]
        self.lstm = nn.LSTM(
            input_size=3 + embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1
        )
        
        # 3. MDN Output Layer
        self.mdn = MDNLayer(hidden_dim, num_mixtures)

    def forward(self, strokes, text_seq, hidden=None):
        """
        strokes: [batch, seq_len, 3] (dx, dy, eos)
        text_seq: [batch, text_len] 
        hidden: tuple of (h, c) for LSTM
        
        Note: For simplified initial version, we assume text_seq is pre-padded/pooled 
        to match or provide context to the RNN. Real synthesis uses Attention.
        """
        batch_size = strokes.size(0)
        
        # Embed text
        # For this skeleton model, we'll just broadcast the mean text embedding 
        # across the sequence dimension of the strokes.
        # TODO: Implement proper Window-based Attention (Graves 2013).
        text_embed = self.text_embedding(text_seq) # [batch, text_len, embed_dim]
        text_context = torch.mean(text_embed, dim=1, keepdim=True) # [batch, 1, embed_dim]
        text_context = text_context.expand(-1, strokes.size(1), -1) # Match seq_len
        
        # Concatenate stroke input and text context
        rnn_input = torch.cat([strokes, text_context], dim=-1) # [batch, seq_len, 3 + embed_dim]
        
        output, hidden = self.lstm(rnn_input, hidden)
        
        # Predict MDN parameters
        params = self.mdn(output)
        
        return params, hidden

    def init_hidden(self, batch_size, device):
        h = torch.zeros(self.num_layers, batch_size, self.hidden_dim).to(device)
        c = torch.zeros(self.num_layers, batch_size, self.hidden_dim).to(device)
        return (h, c)
