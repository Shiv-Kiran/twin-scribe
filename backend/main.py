from fastapi import FastAPI

app = FastAPI()

@app.get("/")
async def root():
    return {"message": "Bio-Stroke Backend is running"}
