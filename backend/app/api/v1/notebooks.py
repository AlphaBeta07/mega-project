from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session
from typing import List
from app.schemas.notebook import NotebookOut, NotebookCreate, NotebookUpdate
from app.services.notebook import NotebookService
from app.api.dependencies import get_current_user
from app.core.database import get_db

router = APIRouter()

@router.get("/", response_model=List[NotebookOut])
async def list_notebooks(
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    List all notebooks belonging to the current authenticated user.
    """
    return NotebookService.list_user_notebooks(db, user_id=current_user["id"])

@router.post("/", response_model=NotebookOut, status_code=status.HTTP_201_CREATED)
async def create_notebook(
    notebook_in: NotebookCreate,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Create a new study notebook.
    """
    return NotebookService.create_user_notebook(db, notebook_in=notebook_in, user_id=current_user["id"])

@router.get("/{notebook_id}", response_model=NotebookOut)
async def get_notebook(
    notebook_id: str,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Retrieve details of a specific notebook.
    Secured by user ownership checks.
    """
    return NotebookService.get_notebook_by_id(db, notebook_id=notebook_id, user_id=current_user["id"])

@router.patch("/{notebook_id}", response_model=NotebookOut)
async def update_notebook(
    notebook_id: str,
    notebook_in: NotebookUpdate,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Update/rename notebook title or description.
    """
    return NotebookService.update_user_notebook(
        db, notebook_id=notebook_id, notebook_in=notebook_in, user_id=current_user["id"]
    )

@router.delete("/{notebook_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_notebook(
    notebook_id: str,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Delete a notebook.
    """
    NotebookService.delete_user_notebook(db, notebook_id=notebook_id, user_id=current_user["id"])
    return
