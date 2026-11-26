import pytest
from fastapi.testclient import TestClient
from app.services.math_solver import SymPyEngine, MathSolverService
from app.main import app

client = TestClient(app)

def test_sympy_linear_equation():
    res = SymPyEngine.solve_linear_or_quadratic("2x + 5 = 15")
    assert res is not None
    assert res["success"] is True
    assert "5" in res["solutions"]

def test_sympy_quadratic_equation():
    res = SymPyEngine.solve_linear_or_quadratic("x^2 - 5x + 6 = 0")
    assert res is not None
    assert res["success"] is True
    assert set(res["solutions"]) == {"2", "3"}

def test_sympy_system_of_equations():
    res = SymPyEngine.solve_system_of_equations("2x + y = 7, x - y = 2")
    assert res is not None
    assert res["success"] is True
    assert "x = 3" in res["formatted"]
    assert "y = 1" in res["formatted"]

def test_sympy_circle_area():
    res = SymPyEngine.solve_geometry("Find the area of a circle with radius 7 cm.")
    assert res is not None
    assert "49" in res["formatted"]
    assert "153.94" in res["formatted"]

def test_sympy_pythagorean_hypotenuse():
    res = SymPyEngine.solve_geometry("A right triangle has sides 3 cm and 4 cm. Find the hypotenuse.")
    assert res is not None
    assert "5" in res["formatted"]

def test_sympy_calculus_differentiate():
    res = SymPyEngine.solve_calculus("Differentiate: x^3 + 2*x^2 + x")
    assert res is not None
    assert "3*x**2 + 4*x + 1" in res["result_expr"] or "3*x^2 + 4*x + 1" in res["formatted"]

@pytest.mark.asyncio
async def test_math_solver_service_case1():
    res = await MathSolverService.solve_problem("2x + 5 = 15")
    assert res["problem"] == "2x + 5 = 15"
    assert "5" in res["final_answer"]
    assert res["verification"]["status"] in ["verified", "reasoned"]

@pytest.mark.asyncio
async def test_math_solver_service_case2():
    res = await MathSolverService.solve_problem("x^2 - 5x + 6 = 0")
    assert "2" in res["final_answer"]
    assert "3" in res["final_answer"]

@pytest.mark.asyncio
async def test_math_solver_service_case3():
    res = await MathSolverService.solve_problem("Find the area of a circle with radius 7 cm.")
    assert "49" in res["final_answer"] or "153.94" in res["final_answer"]

@pytest.mark.asyncio
async def test_math_solver_service_case4():
    res = await MathSolverService.solve_problem("A right triangle has sides 3 cm and 4 cm. Find the hypotenuse.")
    assert "5" in res["final_answer"]

@pytest.mark.asyncio
async def test_math_solver_service_case5():
    res = await MathSolverService.solve_problem("Differentiate: x^3 + 2*x^2 + x")
    assert "3" in res["final_answer"]

@pytest.mark.asyncio
async def test_math_solver_service_case6():
    res = await MathSolverService.solve_problem("2x + y = 7, x - y = 2")
    assert "3" in res["final_answer"]
    assert "1" in res["final_answer"]

def test_math_solver_api_endpoint():
    response = client.post("/api/v1/math/solve", json={"problem": "2x + 5 = 15"})
    assert response.status_code == 200
    data = response.json()
    assert data["problem"] == "2x + 5 = 15"
    assert "final_answer" in data
    assert "steps" in data
    assert "verification" in data
