from typing import List, Optional
from sqlalchemy.orm import Session
from app.repositories.base import CRUDBase
from app.models.notebook import Notebook
from app.schemas.notebook import NotebookCreate, NotebookUpdate

class CRUDNotebook(CRUDBase[Notebook]):
    """
    Notebook repository scoped to authenticated user operations.
    """
    def get_by_user(self, db: Session, *, user_id: str, skip: int = 0, limit: int = 100) -> List[Notebook]:
        return (
            db.query(self.model)
            .filter(self.model.user_id == user_id)
            .offset(skip)
            .limit(limit)
            .all()
        )

    def get_by_user_and_id(self, db: Session, *, id: str, user_id: str) -> Optional[Notebook]:
        return (
            db.query(self.model)
            .filter(self.model.id == id, self.model.user_id == user_id)
            .first()
        )

notebook_repo = CRUDNotebook(Notebook)
