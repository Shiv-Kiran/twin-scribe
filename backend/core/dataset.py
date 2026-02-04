import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import string
from PIL import Image
import torchvision.transforms as transforms
from ..utils.iam_parser import IAMOfflineParser

class HandwritingDataset(Dataset):
    """
    PyTorch Dataset for IAM Handwriting data.
    Converts (strokes, text) pairs into tensors.
    """
    def __init__(
        self,
        form_ids,
        data_root="data",
        max_seq_len=512,
        max_text_len=100,
        vectorization_method: str = "trace",
    ):
        self.parser = IAMOfflineParser(
            data_root=data_root,
            vectorization_method=vectorization_method,
        )
        self.form_ids = form_ids
        self.max_seq_len = max_seq_len
        self.max_text_len = max_text_len
        self.vectorization_method = vectorization_method
        
        # Define vocabulary
        self.chars = " " + string.ascii_letters + string.digits + string.punctuation
        self.char_to_id = {c: i for i, c in enumerate(self.chars)}
        self.vocab_size = len(self.chars)

        # Style Image Transform
        self.transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])

    def __len__(self):
        return len(self.form_ids)

    def _text_to_ids(self, text):
        ids = [self.char_to_id.get(c, 0) for c in text]
        if len(ids) > self.max_text_len:
            ids = ids[:self.max_text_len]
        else:
            ids = ids + [0] * (self.max_text_len - len(ids))
        return torch.tensor(ids, dtype=torch.long)

    def __getitem__(self, idx):
        form_id = self.form_ids[idx]
        try:
            # 1. Get all words in form
            words_data = self.parser.parse_form(form_id)
            if not words_data:
                raise ValueError(f"No valid words found in {form_id}")
            
            # 2. Stitch a random slice of words (to keep lengths reasonable)
            # We'll pick a random starting word and take as many as fit max_seq_len
            start_word_idx = np.random.randint(0, len(words_data))
            
            full_strokes = []
            full_text = ""
            current_x, current_y = None, None
            
            for i in range(start_word_idx, len(words_data)):
                word = words_data[i]
                word_strokes = word['strokes'] # List[List[(x,y)]]
                
                # Global alignment: Convert to absolute coordinates
                # and then to relative dx, dy starting from previous word end
                word_x, word_y = word['x'], word['y']
                
                # Flatten word strokes and apply absolute offset
                abs_strokes = []
                for stroke in word_strokes:
                    for px, py in stroke:
                        abs_strokes.append((word_x + px, word_y + py))
                
                # Convert to relative dx, dy, eos
                # If it's not the first word, add a 'jump' from the previous point
                for j, (ax, ay) in enumerate(abs_strokes):
                    if current_x is None:
                        dx, dy = 0, 0
                    else:
                        dx, dy = ax - current_x, ay - current_y
                    
                    # eos is 1 at the end of EACH component/stroke within the word
                    # But we also need to know the end of the WORD
                    # Actually, Graves uses eos=1 only at the end of a physical stroke.
                    # We'll stick to that.
                    eos = 0.0 # Will determine after re-packing
                    full_strokes.append([dx, dy, ax, ay]) # Temporary store absolute for eos calc
                    current_x, current_y = ax, ay
                
                full_text += word['text'] + " "
                
                if len(full_strokes) > self.max_seq_len:
                    break
            
            # Now properly format full_strokes to [dx, dy, eos]
            final_strokes = []
            # We need to re-find the eos points. 
            # A word's strokes list already has the boundaries.
            # Let's rebuild more carefully.
            
            rebuilt_strokes = []
            curr_x, curr_y = None, None
            
            # To handle text accurately, we rebuild the text and strokes together
            final_text = ""
            for i in range(start_word_idx, len(words_data)):
                word = words_data[i]
                word_x, word_y = word['x'], word['y']
                
                for stroke_idx, stroke in enumerate(word['strokes']):
                    for pt_idx, (px, py) in enumerate(stroke):
                        ax, ay = word_x + px, word_y + py
                        if curr_x is None:
                            dx, dy = 0, 0
                        else:
                            dx, dy = ax - curr_x, ay - curr_y
                        
                        eos = 1.0 if pt_idx == len(stroke) - 1 else 0.0
                        rebuilt_strokes.append([dx, dy, eos])
                        curr_x, curr_y = ax, ay
                
                final_text += word['text'] + " "
                if len(rebuilt_strokes) >= self.max_seq_len:
                    break
            
            # Truncate
            rebuilt_strokes = rebuilt_strokes[:self.max_seq_len]
            seq_len = len(rebuilt_strokes)
            
            padded_strokes = np.zeros((self.max_seq_len, 3))
            padded_strokes[:seq_len] = rebuilt_strokes
            
            mask = np.zeros(self.max_seq_len)
            mask[:seq_len] = 1.0
            
            # 3. Sample Style Image (Random word from SAME form)
            # This forces the model to learn writer-style, not just word-content
            style_idx = np.random.randint(0, len(words_data))
            style_word_id = words_data[style_idx]['id']
            style_img_path = self.parser._find_img_path(style_word_id)
            
            if style_img_path:
                style_img = Image.open(style_img_path).convert('L')
                style_img = self.transform(style_img)
            else:
                style_img = torch.zeros(1, 128, 128)

            return {
                "strokes": torch.tensor(padded_strokes, dtype=torch.float32),
                "text": self._text_to_ids(final_text.strip()),
                "mask": torch.tensor(mask, dtype=torch.float32),
                "style_img": style_img,
                "seq_len": seq_len
            }
            
        except Exception as e:
            print(f"Warning: Failed to load form {form_id}: {e}")
            return self.__getitem__((idx + 1) % len(self.form_ids))

def collate_fn(batch):
    return {
        "strokes": torch.stack([x["strokes"] for x in batch]),
        "text": torch.stack([x["text"] for x in batch]),
        "mask": torch.stack([x["mask"] for x in batch]),
        "style_img": torch.stack([x["style_img"] for x in batch]),
        "seq_len": torch.tensor([x["seq_len"] for x in batch])
    }
