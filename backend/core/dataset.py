import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import string
from ..utils.iam_parser import IAMOfflineParser

class HandwritingDataset(Dataset):
    """
    PyTorch Dataset for IAM Handwriting data.
    Converts (strokes, text) pairs into tensors.
    """
    def __init__(self, sample_ids, data_root="../data", max_seq_len=200):
        self.parser = IAMOfflineParser(data_root=data_root)
        self.sample_ids = sample_ids
        self.max_seq_len = max_seq_len
        
        # Define vocabulary
        self.chars = " " + string.ascii_letters + string.digits + string.punctuation
        self.char_to_id = {c: i for i, c in enumerate(self.chars)}
        self.vocab_size = len(self.chars)

    def __len__(self):
        return len(self.sample_ids)

    def _text_to_ids(self, text, max_len=50):
        ids = [self.char_to_id.get(c, 0) for c in text]
        # Pad or truncate
        if len(ids) > max_len:
            ids = ids[:max_len]
        else:
            ids = ids + [0] * (max_len - len(ids))
        return torch.tensor(ids, dtype=torch.long)

    def __getitem__(self, idx):
        sample_id = self.sample_ids[idx]
        try:
            strokes_list, text = self.parser.parse_sample(sample_id)
            
            # strokes_list is List[List[Tuple(x,y)]]
            # Flatten into [seq_len, 3] (dx, dy, pen_state)
            flat_strokes = []
            prev_x, prev_y = None, None
            
            for stroke in strokes_list:
                for i, (x, y) in enumerate(stroke):
                    if prev_x is None:
                        dx, dy = 0, 0
                    else:
                        dx, dy = x - prev_x, y - prev_y
                    
                    # eos = 1 if it's the last point of a stroke
                    eos = 1.0 if i == len(stroke) -1 else 0.0
                    flat_strokes.append([dx, dy, eos])
                    prev_x, prev_y = x, y
            
            # Padding/Truncating strokes
            if len(flat_strokes) > self.max_seq_len:
                flat_strokes = flat_strokes[:self.max_seq_len]
            
            seq_len = len(flat_strokes)
            padded_strokes = np.zeros((self.max_seq_len, 3))
            padded_strokes[:seq_len] = flat_strokes
            
            # Mask for loss calculation
            mask = np.zeros(self.max_seq_len)
            mask[:seq_len] = 1.0
            
            return {
                "strokes": torch.tensor(padded_strokes, dtype=torch.float32),
                "text": self._text_to_ids(text),
                "mask": torch.tensor(mask, dtype=torch.float32),
                "seq_len": seq_len
            }
            
        except Exception as e:
            # If a sample fails, return a dummy or recursively try another (for simplicity, dummy here)
            print(f"Warning: Failed to load {sample_id}: {e}")
            return self.__getitem__((idx + 1) % len(self.sample_ids))

def collate_fn(batch):
    return {
        "strokes": torch.stack([x["strokes"] for x in batch]),
        "text": torch.stack([x["text"] for x in batch]),
        "mask": torch.stack([x["mask"] for x in batch]),
        "seq_len": torch.tensor([x["seq_len"] for x in batch])
    }
