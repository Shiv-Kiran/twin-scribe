import torch
import numpy as np
import string

def sample_from_mixtures(params, bias=0.0):
    """
    Samples a single (dx, dy, eos) point from the MDN parameters.
    """
    pi = params["pi"][0, -1, :] 
    mu_x = params["mu_x"][0, -1, :]
    mu_y = params["mu_y"][0, -1, :]
    sigma_x = params["sigma_x"][0, -1, :]
    sigma_y = params["sigma_y"][0, -1, :]
    rho = params["rho"][0, -1, :]
    eos_prob = params["eos"][0, -1, :]

    # Greedily take the most likely Gaussian if bias is extremely high
    if bias > 10.0:
        idx = torch.argmax(pi).item()
        dx, dy = mu_x[idx].item(), mu_y[idx].item()
        eos = 1 if eos_prob.item() > 0.5 else 0
        return dx, dy, eos

    # 1. Apply Bias to Pi
    if bias > 0:
        log_pi = torch.log(pi) * (1.0 + bias)
        pi = torch.softmax(log_pi, dim=-1)
        sigma_x = sigma_x / (1.0 + bias)
        sigma_y = sigma_y / (1.0 + bias)

    # 2. Sample mixture
    idx = torch.multinomial(pi, 1).item()

    # 3. Sample relative coordinates
    mean = np.array([mu_x[idx].item(), mu_y[idx].item()])
    s_x, s_y, r = sigma_x[idx].item(), sigma_y[idx].item(), rho[idx].item()
    cov = np.array([
        [s_x**2,       r * s_x * s_y],
        [r * s_x * s_y, s_y**2      ]
    ])

    try:
        dx, dy = np.random.multivariate_normal(mean, cov)
    except:
        dx, dy = mean[0], mean[1] # Fallback if cov is non-positive definite
    
    eos = 1 if np.random.random() < eos_prob.item() else 0
    return dx, dy, eos

class HandwritingGenerator:
    def __init__(self, model, char_to_id, device):
        self.model = model
        self.char_to_id = char_to_id
        self.device = device
        self.model.eval()

    def generate(self, text, style_vector=None, max_len=800, bias=1.0, attention_temp=1.0):
        """
        Auto-regressively generates a sequence of strokes for a given text.
        """
        # Convert text to IDs
        char_ids = [self.char_to_id.get(c, 0) for c in text]
        text_tensor = torch.tensor([char_ids], dtype=torch.long).to(self.device)
        
        # Initial point: [0, 0, 0]
        current_stroke = torch.zeros(1, 1, 3).to(self.device)
        hidden = None
        kappa = None
        
        strokes = []
        
        with torch.no_grad():
            for i in range(max_len):
                # Forward pass
                # model returns (params, hidden, kappa, phis)
                params, hidden, kappa, phis = self.model(
                    current_stroke, 
                    text_tensor, 
                    style_vector, 
                    hidden, 
                    kappa, 
                    attention_temp=attention_temp
                )
                
                # Termination Check:
                # If the attention is looking at the last character (or beyond)
                # phi is [batch, 1, text_len]
                if phis is not None:
                    last_char_phi = phis[0, 0, -1].item()
                    # If most of the attention mass is on the last character 
                    if last_char_phi > 0.8 and i > len(text) * 4: 
                         # Check if the pen is up (EOS) before stopping for a clean end
                         if params["eos"][0, -1, 0].item() > 0.3:
                             # Add a few more points to finish the stroke if necessary
                             break
                
                # Sample next point
                dx, dy, eos = sample_from_mixtures(params, bias=bias)
                
                # Heuristic: If we are getting 'flat lines', we might need more gain on dy
                # but better to let the model learn. We'll stick to raw for now.
                
                strokes.append([dx, dy, eos])
                
                # Update current stroke for next iteration
                current_stroke = torch.tensor([[[dx, dy, float(eos)]]], dtype=torch.float32).to(self.device)
                
        return np.array(strokes)
