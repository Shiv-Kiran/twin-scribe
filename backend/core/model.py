import torch
import torch.nn as nn
import torch.nn.functional as F
from .mdn import MDNLayer

class StyleEncoder(nn.Module):
    """
    CNN that extracts a style latent vector from a handwriting image strip.
    """
    def __init__(self, output_dim=64):
        super(StyleEncoder, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.conv4 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.2)
        
        # After 4 pools (128 -> 64 -> 32 -> 16 -> 8)
        # Assuming input is 128x128. If input is different height, adjust.
        # Global Average Pooling to handle variable widths
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(128, output_dim)

    def forward(self, x):
        # x shape: [batch, 1, H, W]
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = self.pool(F.relu(self.conv4(x)))
        
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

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
        num_mixtures: int = 20,
        style_dim: int = 64
    ):
        super(HandwritingRNN, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.style_dim = style_dim
        
        # 1. Text Embedding
        self.text_embedding = nn.Embedding(vocab_size, embedding_dim)
        
        # 2. RNN Layers
        # Input to LSTM: [previous_stroke (3) + text_context (embedding_dim) + style (style_dim)]
        # Stroke input format: [dx, dy, eos]
        self.lstm = nn.LSTM(
            input_size=3 + embedding_dim + style_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1
        )
        
        # 3. MDN Output Layer
        self.mdn = MDNLayer(hidden_dim, num_mixtures)

    def forward(self, strokes, text_seq, style_vector=None, hidden=None):
        """
        strokes: [batch, seq_len, 3] (dx, dy, eos)
        text_seq: [batch, text_len] 
        style_vector: [batch, style_dim]
        hidden: tuple of (h, c) for LSTM
        
        Note: For simplified initial version, we assume text_seq is pre-padded/pooled 
        to match or provide context to the RNN. Real synthesis uses Attention.
        """
        batch_size = strokes.size(0)
        seq_len = strokes.size(1)
        
        # 1. Style Conditioning
        if style_vector is None:
            style_vector = torch.zeros(batch_size, self.style_dim).to(strokes.device)
        
        style_context = style_vector.unsqueeze(1).expand(-1, seq_len, -1)
        
        # 2. Text Content Embedding
        # For this skeleton model, we'll just broadcast the mean text embedding 
        # across the sequence dimension of the strokes.
        # TODO: Implement proper Window-based Attention (Graves 2013).
        text_embed = self.text_embedding(text_seq) # [batch, text_len, embed_dim]
        text_context = torch.mean(text_embed, dim=1, keepdim=True) # [batch, 1, embed_dim]
        text_context = text_context.expand(-1, strokes.size(1), -1) # Match seq_len
        
        # Concatenate stroke input, text context, and style vector
        rnn_input = torch.cat([strokes, text_context, style_context], dim=-1) # [batch, seq_len, 3 + embed_dim + style_dim]
        
        output, hidden = self.lstm(rnn_input, hidden)
        
        # Predict MDN parameters
        params = self.mdn(output)
        
        return params, hidden

    def init_hidden(self, batch_size, device):
        h = torch.zeros(self.num_layers, batch_size, self.hidden_dim).to(device)
        c = torch.zeros(self.num_layers, batch_size, self.hidden_dim).to(device)
        return (h, c)
