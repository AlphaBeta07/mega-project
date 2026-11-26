from typing import List, Optional
from sqlalchemy.orm import Session
from app.repositories.base import CRUDBase
from app.models.source import Source

class CRUDSource(CRUDBase[Source]):
    """
    Source repository dealing with files metadata retrieval.
    """
    def get_by_notebook(self, db: Session, *, notebook_id: str) -> List[Source]:
        return (
            db.query(self.model)
            .filter(self.model.notebook_id == notebook_id)
            .all()
        )

source_repo = CRUDSource(Source)
