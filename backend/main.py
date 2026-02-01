from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
import torch
import os
import sys

# Ensure local imports work
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.core.model import HandwritingRNN
from backend.core.dataset import HandwritingDataset
from backend.core.generate import HandwritingGenerator
from backend.utils import strokes_to_svg_path

app = FastAPI(title="Bio-Stroke Handwriting Synthesis API")

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Model Singleton ---
class ModelManager:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.generator = None
        self.char_to_id = None
        
    def load_model(self):
        # 1. Get vocab mapping (Using dummy list as we depend on fixed char set)
        temp_ds = HandwritingDataset([]) 
        self.char_to_id = temp_ds.char_to_id
        
        # 2. Initialize Model
        self.model = HandwritingRNN(vocab_size=temp_ds.vocab_size).to(self.device)
        
        # 3. Load Weights (Optional check for existing file)
        weights_path = os.path.join(os.path.dirname(__file__), "weights", "model.pt")
        if os.path.exists(weights_path):
            print(f"Loading weights from {weights_path}")
            self.model.load_state_dict(torch.load(weights_path, map_location=self.device))
        else:
            print("Running with un-trained weights (for testing connectivity)")
            
        self.model.eval()
        self.generator = HandwritingGenerator(self.model, self.char_to_id, self.device)

manager = ModelManager()

@app.on_event("startup")
async def startup_event():
    manager.load_model()

# --- Request/Response Schemas ---
class SynthesisRequest(BaseModel):
    text: str
    bias: float = 1.0
    max_len: int = 500

class SynthesisResponse(BaseModel):
    text: str
    strokes: List[List[float]]
    svg_path: str

# --- Endpoints ---
@app.get("/health")
def health_check():
    return {"status": "healthy", "device": str(manager.device)}

@app.post("/synthesize", response_model=SynthesisResponse)
async def synthesize(request: SynthesisRequest):
    if not request.text:
        raise HTTPException(status_code=400, detail="Text cannot be empty")
        
    try:
        # Generate strokes
        strokes = manager.generator.generate(
            text=request.text, 
            max_len=request.max_len, 
            bias=request.bias
        )
        
        # Convert to SVG for easier frontend rendering
        svg_path = strokes_to_svg_path(strokes)
        
        return SynthesisResponse(
            text=request.text,
            strokes=strokes.tolist(),
            svg_path=svg_path
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
