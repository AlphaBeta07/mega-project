from typing import List, Optional
from sqlalchemy.orm import Session
from fastapi import HTTPException, status
from app.repositories.source import source_repo
from app.services.notebook import NotebookService
from app.models.source import Source
from app.schemas.source import SourceCreate

class SourceService:
    @staticmethod
    def list_notebook_sources(db: Session, notebook_id: str, user_id: str) -> List[Source]:
        # Validate that the notebook belongs to the user first
        NotebookService.get_notebook_by_id(db, notebook_id=notebook_id, user_id=user_id)
        return source_repo.get_by_notebook(db, notebook_id=notebook_id)

    @staticmethod
    def get_source_by_id(db: Session, source_id: str, user_id: str) -> Source:
        source = source_repo.get(db, id=source_id)
        if not source:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Source not found"
            )
        # Validate ownership of the parent notebook
        NotebookService.get_notebook_by_id(db, notebook_id=source.notebook_id, user_id=user_id)
        return source

    @staticmethod
    def create_source(db: Session, source_in: SourceCreate, user_id: str) -> Source:
        # Validate that target notebook belongs to the user
        NotebookService.get_notebook_by_id(db, notebook_id=source_in.notebook_id, user_id=user_id)
        return source_repo.create(db, obj_in=source_in)

    @staticmethod
    def delete_source(db: Session, source_id: str, user_id: str) -> None:
        # Validate existence and ownership
        SourceService.get_source_by_id(db, source_id=source_id, user_id=user_id)
        source_repo.remove(db, id=source_id)
