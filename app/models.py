from pydantic import BaseModel
from typing import List, Optional


class ChatRequest(BaseModel):
    message: str
    history: Optional[List[dict]] = []


class Assessment(BaseModel):
    name: str
    url: str
    duration: Optional[str] = None
    languages: Optional[List[str]] = []
    test_type: Optional[str] = None
    description: Optional[str] = None


class ChatResponse(BaseModel):
    answer: str
    recommendations: List[Assessment] = []