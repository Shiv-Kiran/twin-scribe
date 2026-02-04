import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from .model import HandwritingRNN, StyleEncoder
from .mdn import mdn_loss
from .dataset import HandwritingDataset, collate_fn
import os
import glob
import matplotlib.pyplot as plt

def train_one_epoch(model, encoder, loader, optimizer, device):
    model.train()
    encoder.train()
    total_loss = 0
    last_phis = None
    
    for batch in loader:
        strokes = batch["strokes"].to(device)
        text = batch["text"].to(device)
        mask = batch["mask"].to(device)
        style_img = batch["style_img"].to(device)
        
        optimizer.zero_grad()
        
        # In actual synthesis, targets are strokes shifted by 1
        # Input: [0...N-1], Target: [1...N]
        inputs = strokes[:, :-1, :]
        targets = strokes[:, 1:, :]
        train_mask = mask[:, 1:]
        
        # 1. Get Style Vector from Encoder
        style_vector = encoder(style_img)
        
        # 2. Forward pass through RNN with Attention
        # model returns (params, (h, c), kappa, phis)
        params, _, _, phis = model(inputs, text, style_vector=style_vector)
        last_phis = phis
        
        loss = mdn_loss(params, targets, mask=train_mask)
        
        loss.backward()
        # Gradient clipping is CRITICAL for RNN stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        
        total_loss += loss.item()
        
    return total_loss / len(loader), last_phis

def save_checkpoint(model, encoder, path_prefix):
    os.makedirs(os.path.dirname(path_prefix), exist_ok=True)
    torch.save(model.state_dict(), f"{path_prefix}_rnn.pt")
    torch.save(encoder.state_dict(), f"{path_prefix}_encoder.pt")
    print(f"Checkpoints saved to {path_prefix}_*.pt")

def plot_attention(phis, epoch, save_path="checkpoints"):
    if phis is None: return
    # phis: [batch, seq_len, text_len]
    phi = phis[0].detach().cpu().numpy()
    plt.figure(figsize=(10, 8))
    plt.imshow(phi.T, aspect='auto', origin='lower', cmap='viridis')
    plt.xlabel("Stroke Timestep")
    plt.ylabel("Text Character Index")
    plt.title(f"Attention Alignment (Epoch {epoch})")
    plt.colorbar(label="Attention Weight")
    
    os.makedirs(save_path, exist_ok=True)
    plt.savefig(os.path.join(save_path, f"alignment_epoch_{epoch}.png"))
    plt.close()

def discover_form_ids(xml_root="data/xml"):
    """
    Finds all XML files in the directory and returns their basenames as Form IDs.
    """
    path_pattern = os.path.join(xml_root, "**", "*.xml")
    xml_files = glob.glob(path_pattern, recursive=True)
    form_ids = [os.path.splitext(os.path.basename(f))[0] for f in xml_files]
    return sorted(list(set(form_ids)))

if __name__ == "__main__":
    # Example usage / local testing
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    VECTOR_METHOD = os.getenv("VECTOR_METHOD", "trace")

    # Dynamically find available forms
    form_ids = discover_form_ids("data/xml")
    if not form_ids:
        print("Error: No XML forms found in data/xml. Check your dataset path.")
        exit(1)
        
    print(f"Discovered {len(form_ids)} forms for training.")
    # Limit to top N for testing if needed, or use all
    # form_ids = form_ids[:10] 
    
    dataset = HandwritingDataset(
        form_ids,
        data_root="data",
        vectorization_method=VECTOR_METHOD,
    )
    loader = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collate_fn)
    
    model = HandwritingRNN(vocab_size=dataset.vocab_size).to(DEVICE)
    encoder = StyleEncoder().to(DEVICE)
    
    # Combined parameters
    optimizer = optim.Adam(
        list(model.parameters()) + list(encoder.parameters()), 
        lr=0.0005
    )
    
    print(
        f"Starting extended writer-centric training on {len(form_ids)} forms "
        f"(vectorization={VECTOR_METHOD})..."
    )
    for epoch in range(1, 51): # 50 Epochs for cohesion
        loss, phis = train_one_epoch(model, encoder, loader, optimizer, DEVICE)
        print(f"Epoch {epoch}/50 - Loss: {loss:.4f}")
        
        if epoch % 5 == 0:
            plot_attention(phis, epoch)
            save_checkpoint(model, encoder, f"checkpoints/writer_centric_e{epoch}")
