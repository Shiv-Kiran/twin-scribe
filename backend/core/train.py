import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from .model import HandwritingRNN
from .mdn import mdn_loss
from .dataset import HandwritingDataset, collate_fn
import os

def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0
    
    for batch in loader:
        strokes = batch["strokes"].to(device)
        text = batch["text"].to(device)
        mask = batch["mask"].to(device)
        
        optimizer.zero_grad()
        
        # In actual synthesis, targets are strokes shifted by 1
        # Input: [0...N-1], Target: [1...N]
        inputs = strokes[:, :-1, :]
        targets = strokes[:, 1:, :]
        train_mask = mask[:, 1:]
        
        # For simplicity in this demo, we handle context in the model forward
        params, _ = model(inputs, text)
        
        loss = mdn_loss(params, targets, mask=train_mask)
        
        loss.backward()
        # Gradient clipping is CRITICAL for RNN stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        
        total_loss += loss.item()
        
    return total_loss / len(loader)

def save_checkpoint(model, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"Checkpoint saved to {path}")

if __name__ == "__main__":
    # Example usage / local testing
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # We would normally get these from the filesystem
    test_ids = ["r03-002", "a01-000u"] 
    
    dataset = HandwritingDataset(test_ids, data_root="data")
    loader = DataLoader(dataset, batch_size=2, shuffle=True, collate_fn=collate_fn)
    
    model = HandwritingRNN(vocab_size=dataset.vocab_size).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    print("Starting training test...")
    for epoch in range(1):
        loss = train_one_epoch(model, loader, optimizer, DEVICE)
        print(f"Epoch 1 Loss: {loss:.4f}")
