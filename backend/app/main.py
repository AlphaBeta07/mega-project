from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.core.config import settings
from app.api.v1 import health, notebooks, sources, chat, search, lectures, notes, pyq, study_tool, quiz, learning, adaptive_quiz, diagrams, exports, math_solver

app = FastAPI(
    title=settings.PROJECT_NAME,
    description="Backend API modular monolith for StudySnap AI - Smart Lecture Notes & RAG Chatbot",
    version="0.1.0",
)

# CORS middleware config to allow cross-origin requests from frontend
origins = settings.BACKEND_CORS_ORIGINS
if not origins:
    origins = ["http://localhost:3000", "http://127.0.0.1:3000"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Custom middleware to inject secure HTTP response headers
@app.middleware("http")
async def add_security_headers(request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response

# Register routers
app.include_router(health.router, prefix=f"{settings.API_V1_STR}")
app.include_router(notebooks.router, prefix=f"{settings.API_V1_STR}/notebooks")
app.include_router(sources.router, prefix=f"{settings.API_V1_STR}")
app.include_router(chat.router, prefix=f"{settings.API_V1_STR}/chat")
app.include_router(search.router, prefix=f"{settings.API_V1_STR}/search")
app.include_router(lectures.router, prefix=f"{settings.API_V1_STR}/lectures")
app.include_router(notes.router, prefix=f"{settings.API_V1_STR}/notes")
app.include_router(pyq.router, prefix=f"{settings.API_V1_STR}/pyq")
app.include_router(study_tool.router, prefix=f"{settings.API_V1_STR}/study-tools")
app.include_router(quiz.router, prefix=f"{settings.API_V1_STR}/quiz")
app.include_router(learning.router, prefix=f"{settings.API_V1_STR}")
app.include_router(adaptive_quiz.router, prefix=f"{settings.API_V1_STR}/adaptive-quiz")
app.include_router(diagrams.router, prefix=f"{settings.API_V1_STR}/diagrams")
app.include_router(exports.router, prefix=f"{settings.API_V1_STR}/exports")
app.include_router(math_solver.router, prefix=f"{settings.API_V1_STR}/math")

@app.on_event("startup")
def on_startup():
    """
    Apply seed data for dev student account when server boots.
    """
    from app.core.database import SessionLocal
    from app.core.seed import seed_db
    db = SessionLocal()
    try:
        seed_db(db)
    except Exception as e:
        print(f"Error seeding database on startup: {e}")
    finally:
        db.close()

from fastapi.responses import JSONResponse
from app.core.security import sanitize_error_message

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    import traceback
    print(f"Unhandled server error intercepted: {exc}")
    traceback.print_exc()
    sanitized = sanitize_error_message(exc)
    return JSONResponse(
        status_code=500,
        content={"detail": sanitized}
    )

@app.get("/")
async def root():
    return {
        "message": f"Welcome to the {settings.PROJECT_NAME} Backend API.",
        "documentation": "/docs"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
