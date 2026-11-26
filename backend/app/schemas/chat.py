from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime

# Citation structure
class CitationInfo(BaseModel):
    source_id: str
    name: str
    page: Optional[int] = None
    text: Optional[str] = None

class ChatMessageBase(BaseModel):
    role: str  # 'user', 'assistant'
    content: str

class ChatMessageCreate(ChatMessageBase):
    citations: Optional[List[CitationInfo]] = None

class ChatMessageOut(ChatMessageBase):
    id: str
    session_id: str
    citations: Optional[List[CitationInfo]] = None
    created_at: datetime

    class Config:
        from_attributes = True

class ChatSessionBase(BaseModel):
    title: str

class ChatSessionCreate(BaseModel):
    notebook_id: str
    title: Optional[str] = "New Study Session"

class ChatSessionOut(ChatSessionBase):
    id: str
    notebook_id: str
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True

# Client chat message input query schema
class ChatQueryRequest(BaseModel):
    message: str = Field(..., max_length=4000)
    language: Optional[str] = "en"
    # If the user toggles specific source filters, we support it:
    filter_source_ids: Optional[List[str]] = None
