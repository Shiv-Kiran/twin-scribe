import torch
import numpy as np
import string

def sample_from_mixtures(params, bias=0.0):
    """
    Samples a single (dx, dy, eos) point from the MDN parameters.
    
    Args:
        params: Dictionary of tensors [pi, mu_x, mu_y, sigma_x, sigma_y, rho, eos]
        bias: Temperature/Bias parameter. 
              Higher bias = more "certain" and cleaner handwriting.
              Low bias = more "random" and shaky handwriting.
    """
    pi = params["pi"][0, -1, :] # Take the last timestep
    mu_x = params["mu_x"][0, -1, :]
    mu_y = params["mu_y"][0, -1, :]
    sigma_x = params["sigma_x"][0, -1, :]
    sigma_y = params["sigma_y"][0, -1, :]
    rho = params["rho"][0, -1, :]
    eos_prob = params["eos"][0, -1, :]

    # 1. Apply Bias to Pi (Mixture Weights)
    # Formula: pi = exp(log(pi) * (1 + bias)) / sum(...)
    if bias > 0:
        log_pi = torch.log(pi) * (1.0 + bias)
        pi = torch.softmax(log_pi, dim=-1)
        
        # Also reduce variance of the Gaussians for cleaner lines
        sigma_x = sigma_x / (1.0 + bias)
        sigma_y = sigma_y / (1.0 + bias)

    # 2. Pick which Gaussian mixture to use
    idx = torch.multinomial(pi, 1).item()

    # 3. Sample from the chosen Bivariate Gaussian
    mean = np.array([mu_x[idx].item(), mu_y[idx].item()])
    
    # Covariance Matrix:
    # [ sigma_x^2,           rho * sigma_x * sigma_y ]
    # [ rho * sigma_x * sigma_y, sigma_y^2           ]
    s_x, s_y, r = sigma_x[idx].item(), sigma_y[idx].item(), rho[idx].item()
    cov = np.array([
        [s_x**2,       r * s_x * s_y],
        [r * s_x * s_y, s_y**2      ]
    ])

    dx, dy = np.random.multivariate_normal(mean, cov)
    
    # 4. Sample the pen state (End of Stroke)
    eos = 1 if np.random.random() < eos_prob.item() else 0
    
    return dx, dy, eos

class HandwritingGenerator:
    def __init__(self, model, char_to_id, device):
        self.model = model
        self.char_to_id = char_to_id
        self.device = device
        self.model.eval()

    def generate(self, text, style_vector=None, max_len=500, bias=1.0):
        """
        Auto-regressively generates a sequence of strokes for a given text.
        """
        # Convert text to IDs
        char_ids = [self.char_to_id.get(c, 0) for c in text]
        text_tensor = torch.tensor([char_ids], dtype=torch.long).to(self.device)
        
        # Initial point: [0, 0, 0]
        current_stroke = torch.zeros(1, 1, 3).to(self.device)
        hidden = None
        
        strokes = []
        
        with torch.no_grad():
            for _ in range(max_len):
                # Forward pass
                params, hidden = self.model(current_stroke, text_tensor, style_vector, hidden)
                
                # Sample next point
                dx, dy, eos = sample_from_mixtures(params, bias=bias)
                
                strokes.append([dx, dy, eos])
                
                # Update current stroke for next iteration
                current_stroke = torch.tensor([[[dx, dy, float(eos)]]], dtype=torch.float32).to(self.device)
                
                # Early stop if sequence seems finished (heuristic placeholder)
                # In Grave's model, we use attention alignment. Here we stop at max_len.
                
        return np.array(strokes)
