import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class MDNLayer(nn.Module):
    """
    Mixture Density Network (MDN) Layer.
    Ref: Graves (2013) - Generating Sequences with RNNs
    
    Transforms RNN hidden states into parameters for a Mixture of Bivariate Gaussians.
    """
    def __init__(self, input_dim: int, num_mixtures: int = 20):
        super(MDNLayer, self).__init__()
        self.input_dim = input_dim
        self.num_mixtures = num_mixtures
        
        # Output dimension: 
        # pi (num_mixtures) - weights
        # mu_x (num_mixtures) - means
        # mu_y (num_mixtures) - means
        # sigma_x (num_mixtures) - std dev
        # sigma_y (num_mixtures) - std dev
        # rho (num_mixtures) - correlation
        # eos (1) - end of stroke probability
        self.output_dim = 6 * num_mixtures + 1
        
        self.linear = nn.Linear(input_dim, self.output_dim)

    def forward(self, h):
        """
        Input: RNN hidden state [batch, seq_len, input_dim]
        Output: Dictionary of MDN parameters
        """
        y_hat = self.linear(h)
        
        # Split output into parameters
        # Indexing logic: [pi, mu_x, mu_y, sigma_x, sigma_y, rho, eos]
        # Size of each: [num_mixtures] except eos [1]
        
        pi_hat = y_hat[..., :self.num_mixtures]
        mu_x = y_hat[..., self.num_mixtures : 2*self.num_mixtures]
        mu_y = y_hat[..., 2*self.num_mixtures : 3*self.num_mixtures]
        sigma_x_hat = y_hat[..., 3*self.num_mixtures : 4*self.num_mixtures]
        sigma_y_hat = y_hat[..., 4*self.num_mixtures : 5*self.num_mixtures]
        rho_hat = y_hat[..., 5*self.num_mixtures : 6*self.num_mixtures]
        eos_hat = y_hat[..., 6*self.num_mixtures :]

        # Constraints (Activations) with stability clamping
        pi = F.softmax(pi_hat, dim=-1)
        
        # Clamp log-sigmas to prevent exp() from exploding or vanishing
        sigma_x_hat = torch.clamp(sigma_x_hat, min=-5.0, max=5.0)
        sigma_y_hat = torch.clamp(sigma_y_hat, min=-5.0, max=5.0)
        
        sigma_x = torch.exp(sigma_x_hat)
        sigma_y = torch.exp(sigma_y_hat)
        
        # Rho should not reach exactly 1 or -1
        rho = torch.tanh(rho_hat) * 0.99
        eos = torch.sigmoid(eos_hat)

        return {
            "pi": pi,
            "mu_x": mu_x,
            "mu_y": mu_y,
            "sigma_x": sigma_x,
            "sigma_y": sigma_y,
            "rho": rho,
            "eos": eos
        }

def mdn_loss(params, targets, mask=None):
    """
    Negative Log-Likelihood (NLL) Loss for MDN.
    Targets shape: [batch, seq_len, 3] (dx, dy, eos_gt)
    """
    # [batch, seq_len, 1]
    dx = targets[..., 0:1]
    dy = targets[..., 1:2]
    eos_gt = targets[..., 2:3]
    
    # MDN parameters
    pi = params["pi"]
    mu_x = params["mu_x"]
    mu_y = params["mu_y"]
    sigma_x = params["sigma_x"]
    sigma_y = params["sigma_y"]
    rho = params["rho"]
    eos = params["eos"]

    # Numerical stability check
    eps = 1e-6
    rho = torch.clamp(rho, -1 + eps, 1 - eps) # Prevents division by zero in (1 - rho^2)

    # Calculate Log-Probability in a stable way using Log-Sum-Exp
    # log N(dx, dy) = -log(2*pi*sigma_x*sigma_y*sqrt(1-rho^2)) - [z / (2*(1-rho^2))]
    
    # 1. Coordinate Log-Likelihood
    z_x = (dx - mu_x) / sigma_x
    z_y = (dy - mu_y) / sigma_y
    z = z_x**2 + z_y**2 - 2 * rho * z_x * z_y
    
    log_norm = - (np.log(2 * np.pi) + torch.log(sigma_x) + torch.log(sigma_y) + 0.5 * torch.log(1 - rho**2 + eps))
    log_probabilities = log_norm - (z / (2 * (1 - rho**2 + eps)))
    
    # Add log of mixing coefficients (pi)
    log_weighted_probs = log_probabilities + torch.log(pi + eps)
    
    # Stable sum over mixtures using logsumexp
    nll_coords = -torch.logsumexp(log_weighted_probs, dim=-1, keepdim=True)
    
    # 2. End-of-stroke Log-Likelihood (Binary Cross Entropy)
    nll_eos = - (eos_gt * torch.log(eos + eps) + (1 - eos_gt) * torch.log(1 - eos + eps))
    
    loss = nll_coords + nll_eos
    
    if mask is not None:
        loss = loss * mask.unsqueeze(-1)
        return torch.sum(loss) / (torch.sum(mask) + eps)
    
    return torch.mean(loss)
