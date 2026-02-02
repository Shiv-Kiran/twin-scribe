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

class AttentionLayer(nn.Module):
    """
    Graves (2013) Window-based Attention mechanism.
    Predicts (alpha, beta, kappa) to slide a Gaussian window over text.
    """
    def __init__(self, input_dim, num_gaussians=10):
        super(AttentionLayer, self).__init__()
        self.num_gaussians = num_gaussians
        # Each Gaussian needs 3 parameters: alpha (weight), beta (width), kappa (location nudge)
        self.fc = nn.Linear(input_dim, 3 * num_gaussians)

    def forward(self, h, prev_kappa):
        """
        h: RNN hidden state [batch, 1, hidden_dim]
        prev_kappa: Previous attention location [batch, num_gaussians]
        """
        params = self.fc(h).squeeze(1) # [batch, 3*K]
        alpha, beta, kappa_nudge = torch.split(params, self.num_gaussians, dim=-1)
        
        # All parameters must be positive
        alpha = torch.exp(alpha)
        beta = torch.exp(beta)
        kappa_nudge = torch.exp(kappa_nudge)
        
        # Kappa is cumulative: window only moves forward
        kappa = prev_kappa + kappa_nudge
        
        return alpha, beta, kappa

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
        
        # 2. Attention Layer
        self.attention = AttentionLayer(hidden_dim)
        
        # 3. RNN Layers
        # Input to LSTM: [stroke(3) + style(64) + attention_context(embedding_dim)]
        self.lstm = nn.LSTM(
            input_size=3 + style_dim + embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1
        )
        
        # 4. MDN Output Layer
        self.mdn = MDNLayer(hidden_dim, num_mixtures)

    def forward(self, strokes, text_seq, style_vector=None, hidden=None, prev_kappa=None, attention_temp=1.0):
        """
        strokes: [batch, seq_len, 3]
        text_seq: [batch, text_len]
        style_vector: [batch, style_dim]
        hidden: RNN hidden state
        prev_kappa: [batch, num_gaussians]
        attention_temp: Sharpen emphasis on specific characters (mostly for inference)
        """
        batch_size, seq_len, _ = strokes.shape
        text_len = text_seq.shape[1]
        
        # 1. Style Vector
        if style_vector is None:
            style_vector = torch.zeros(batch_size, self.style_dim).to(strokes.device)
        style_feat = style_vector.unsqueeze(1).expand(-1, seq_len, -1)
 
        # 2. Text Embeddings
        text_emb = self.text_embedding(text_seq) # [batch, text_len, embed_dim]
        
        # 3. Process Sequence with Attention
        if prev_kappa is None:
            prev_kappa = torch.zeros(batch_size, 10).to(strokes.device)
            
        outputs = []
        context_list = []
        phi_list = []
 
        # We process step-by-step to update Attention Window
        h, c = hidden if hidden is not None else self.init_hidden(batch_size, strokes.device)
        
        for t in range(seq_len):
            curr_stroke = strokes[:, t:t+1, :] # [batch, 1, 3]
            
            # Predict Attention parameters from top hidden layer
            alpha, beta, kappa = self.attention(h[-1:].transpose(0, 1), prev_kappa)
            
            # Compute Phi (Window weights)
            # phi_t(u) = sum_k alpha_k * exp(-beta_k * (kappa_k - u)^2)
            u = torch.arange(text_len).to(strokes.device).float()
            u = u.view(1, 1, text_len) # [1, 1, text_len]
            
            a = alpha.view(batch_size, -1, 1)
            b = (beta * attention_temp).view(batch_size, -1, 1) # Scale beta to sharpen window
            k = kappa.view(batch_size, -1, 1)
            
            phi = torch.sum(a * torch.exp(-b * (k - u)**2), dim=1, keepdim=True) # [batch, 1, text_len]
            
            # Context vector w_t = phi_t * text_embeddings
            w_t = torch.bmm(phi, text_emb) # [batch, 1, embed_dim]
            
            # Combine Input
            style_t = style_feat[:, t:t+1, :]
            rnn_input = torch.cat([curr_stroke, style_t, w_t], dim=-1)
            
            # LSTM Step
            out, (h, c) = self.lstm(rnn_input, (h, c))
            outputs.append(out)
            
            # Save for next timestep
            prev_kappa = kappa
            context_list.append(w_t)
            phi_list.append(phi)
            
        outputs = torch.cat(outputs, dim=1)
        params = self.mdn(outputs)
        phis = torch.cat(phi_list, dim=1) if phi_list else None
        
        return params, (h, c), kappa, phis

    def init_hidden(self, batch_size, device):
        h = torch.zeros(self.num_layers, batch_size, self.hidden_dim).to(device)
        c = torch.zeros(self.num_layers, batch_size, self.hidden_dim).to(device)
        return (h, c)
