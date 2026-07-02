from fastapi import FastAPI
from app.models import ChatRequest

app = FastAPI(
    title="SHL Assessment Recommender",
    version="1.0"
)


@app.get("/")
def root():
    return {
        "message": "SHL Assessment Recommender API"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


@app.post("/chat")
def chat(request: ChatRequest):
    return {
        "answer": "API is working!",
        "user_message": request.message,
        "recommendations": []
    }