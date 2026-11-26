from pydantic import BaseModel, field_validator
from typing import Optional, Dict, Any
from datetime import datetime

class SourceBase(BaseModel):
    name: str
    source_type: str  # PDF, DOCX, PPTX, AUDIO, TRANSCRIPT, NOTE, PYQ

    @field_validator('source_type')
    @classmethod
    def validate_source_type(cls, v: str) -> str:
        valid_types = {'PDF', 'DOCX', 'PPTX', 'AUDIO', 'TRANSCRIPT', 'NOTE', 'PYQ'}
        upper_v = v.upper()
        if upper_v not in valid_types:
            raise ValueError(f"source_type must be one of {valid_types}")
        return upper_v

class SourceCreate(SourceBase):
    notebook_id: str
    file_path: Optional[str] = None
    status: Optional[str] = "READY"
    metadata_json: Optional[Dict[str, Any]] = None

    @field_validator('status')
    @classmethod
    def validate_status(cls, v: str) -> str:
        valid_statuses = {'UPLOADING', 'PROCESSING', 'READY', 'FAILED'}
        upper_v = v.upper()
        if upper_v not in valid_statuses:
            raise ValueError(f"status must be one of {valid_statuses}")
        return upper_v

class SourceOut(SourceBase):
    id: str
    notebook_id: str
    file_path: Optional[str] = None
    status: str
    metadata_json: Optional[Dict[str, Any]] = None
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True
