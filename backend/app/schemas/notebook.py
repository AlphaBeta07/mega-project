from pydantic import BaseModel
from typing import Optional
from datetime import datetime

class NotebookBase(BaseModel):
    title: str
    description: Optional[str] = None

class NotebookCreate(NotebookBase):
    pass

class NotebookUpdate(BaseModel):
    title: Optional[str] = None
    description: Optional[str] = None

class NotebookOut(NotebookBase):
    id: str
    user_id: str
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True
        
class NotebookDetails(NotebookOut):
    pass
