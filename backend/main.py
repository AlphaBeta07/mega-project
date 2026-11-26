from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import uvicorn
import asyncio
import os
import shutil
import uuid
from fastapi.staticfiles import StaticFiles

from rag import (
    ingest_document, 
    chat_with_context, 
    get_all_sources, 
    delete_source, 
    generate_podcast_script, 
    generate_tts_audio, 
    generate_infographic_image, 
    generate_mind_map_data
)
from app.main import app as v1_app
from app.core.config import settings
from app.api.v1 import health, notebooks, sources, chat, search, lectures, notes, pyq, study_tool, quiz, learning, adaptive_quiz, diagrams, exports, math_solver

app = FastAPI(
    title="StudySnap AI Backend",
    description="Smart Lecture Notes Generator & Source-Grounded RAG Workspace API",
    version="0.1.0"
)

# Allow CORS for the frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5174", "http://127.0.0.1:5174",
        "http://localhost:5173", "http://127.0.0.1:5173",
        "http://localhost:3000", "http://127.0.0.1:3000"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs("uploads", exist_ok=True)
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")

# Include v1 modular API routers for full workspace compatibility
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
app.include_router(math_solver.router, prefix="/api/math")

class ChatRequest(BaseModel):
    message: str
    history: List[dict] = []
    selected_source_ids: Optional[List[str]] = None
    response_language: Optional[str] = "English"

class AudioOverviewRequest(BaseModel):
    selected_source_ids: Optional[List[str]] = None
    response_language: Optional[str] = "English"

class InfographicRequest(BaseModel):
    selected_source_ids: Optional[List[str]] = None
    style: str = "Bento Grid"
    detail_level: str = "Standard"
    custom_prompt: str = ""
    response_language: Optional[str] = "English"

class MindMapRequest(BaseModel):
    selected_source_ids: Optional[List[str]] = None
    custom_prompt: str = ""
    response_language: Optional[str] = "English"

class UrlRequest(BaseModel):
    url: str

@app.post("/api/sources/upload")
async def upload_sources(files: List[UploadFile] = File(...)):
    """Upload multiple files, process them, and store embeddings in ChromaDB."""
    uploaded_sources = []
    for file in files:
        try:
            file_id = str(uuid.uuid4())
            file_path = f"uploads/{file_id}_{file.filename}"
            
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
                
            # Process and ingest document into ChromaDB in worker thread
            doc_meta = await asyncio.to_thread(ingest_document, file_path, file.filename, file_id)
            uploaded_sources.append(doc_meta)
        except Exception as e:
            print(f"Error processing {file.filename}: {e}")
            pass
            
    if not uploaded_sources:
        raise HTTPException(status_code=400, detail="Failed to process any of the uploaded files.")
        
    return {"success": True, "sources": uploaded_sources}

@app.post("/api/sources/url")
async def add_url_source(request: UrlRequest):
    """Add a URL or YouTube link as a source."""
    try:
        url = request.url
        file_id = str(uuid.uuid4())
        doc_meta = await asyncio.to_thread(ingest_document, "", url, file_id)
        return {"success": True, "source": doc_meta}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/sources")
async def list_sources():
    """List all ingested sources from the database."""
    sources = await asyncio.to_thread(get_all_sources)
    return {"sources": sources}

@app.delete("/api/sources/{file_id}")
async def remove_source(file_id: str):
    """Delete a source from ChromaDB."""
    try:
        await asyncio.to_thread(delete_source, file_id)
        for filename in os.listdir("uploads"):
            if filename.startswith(file_id):
                try:
                    os.remove(os.path.join("uploads", filename))
                except Exception:
                    pass
        return {"success": True}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/chat")
async def chat(request: ChatRequest):
    """Chat with the AI using context retrieved from ChromaDB via LM Studio."""
    try:
        response_text, sources_used = await chat_with_context(
            request.message, 
            request.history, 
            request.selected_source_ids,
            request.response_language
        )
        return {"response": response_text, "sources": sources_used}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/audio-overview")
async def create_audio_overview(request: AudioOverviewRequest):
    """Generate a podcast-style audio overview from selected sources."""
    try:
        script_json = await generate_podcast_script(request.selected_source_ids, request.response_language)
        audio_filename = await generate_tts_audio(script_json)
        return {"success": True, "audio_url": f"http://localhost:8000/uploads/{audio_filename}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/infographic")
async def create_infographic(request: InfographicRequest):
    """Generate an infographic image from selected sources."""
    try:
        image_filename = await generate_infographic_image(
            request.selected_source_ids,
            request.style,
            request.detail_level,
            request.custom_prompt,
            request.response_language
        )
        return {"success": True, "image_url": f"http://localhost:8000/uploads/{image_filename}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/mindmap")
async def create_mind_map(request: MindMapRequest):
    """Generate structured JSON Mind Map from selected sources."""
    try:
        mind_map_data = await generate_mind_map_data(
            request.selected_source_ids,
            request.custom_prompt,
            request.response_language
        )
        return {"success": True, "mind_map": mind_map_data}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
async def root():
    return {
        "message": "Welcome to StudySnap AI Backend API",
        "documentation": "/docs"
    }

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
