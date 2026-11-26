from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel
from typing import List, Dict, Any, Optional

from app.services.math_solver import MathSolverService

router = APIRouter(tags=["Math Solver"])

class MathSolveRequest(BaseModel):
    problem: str

class FormulaItem(BaseModel):
    name: str
    latex: str

class StepItem(BaseModel):
    step: int
    explanation: str
    formula: Optional[str] = ""
    calculation: Optional[str] = ""
    result: Optional[str] = ""

class VerificationItem(BaseModel):
    performed: bool
    result: str
    status: str

class MathSolveResponse(BaseModel):
    problem: str
    problem_type: str
    concept: str
    given: List[str]
    required: str
    formulas: List[FormulaItem]
    steps: List[StepItem]
    final_answer: str
    verification: VerificationItem
    explanation: str

@router.post("/solve", response_model=MathSolveResponse)
async def solve_math_problem(payload: MathSolveRequest):
    """
    Solve and analyze a mathematical problem with SymPy verification and step-by-step breakdown.
    """
    if not payload.problem or not payload.problem.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Mathematical problem text cannot be empty."
        )
    
    try:
        result = await MathSolverService.solve_problem(payload.problem)
        return result
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process math problem: {str(e)}"
        )
