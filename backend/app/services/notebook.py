from typing import List, Optional
from sqlalchemy.orm import Session
from fastapi import HTTPException, status
from app.repositories.notebook import notebook_repo
from app.models.notebook import Notebook
from app.schemas.notebook import NotebookCreate, NotebookUpdate

class NotebookService:
    @staticmethod
    def list_user_notebooks(db: Session, user_id: str) -> List[Notebook]:
        return notebook_repo.get_by_user(db, user_id=user_id)

    @staticmethod
    def get_notebook_by_id(db: Session, notebook_id: str, user_id: str) -> Notebook:
        notebook = notebook_repo.get_by_user_and_id(db, id=notebook_id, user_id=user_id)
        if not notebook:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Notebook not found or you do not have permission to access it"
            )
        return notebook

    @staticmethod
    def create_user_notebook(db: Session, notebook_in: NotebookCreate, user_id: str) -> Notebook:
        notebook_data = {
            "user_id": user_id,
            "title": notebook_in.title,
            "description": notebook_in.description
        }
        return notebook_repo.create(db, obj_in=notebook_data)

    @staticmethod
    def update_user_notebook(
        db: Session, notebook_id: str, notebook_in: NotebookUpdate, user_id: str
    ) -> Notebook:
        # Validate existence and ownership first
        notebook = NotebookService.get_notebook_by_id(db, notebook_id=notebook_id, user_id=user_id)
        return notebook_repo.update(db, db_obj=notebook, obj_in=notebook_in)

    @staticmethod
    def delete_user_notebook(db: Session, notebook_id: str, user_id: str) -> None:
        # Validate existence and ownership first
        NotebookService.get_notebook_by_id(db, notebook_id=notebook_id, user_id=user_id)
        notebook_repo.remove(db, id=notebook_id)
