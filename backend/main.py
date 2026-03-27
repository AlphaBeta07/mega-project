import os
import shutil
import uuid
from typing import List, Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="AI Notes Generator Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Set GROQ API KEY or expect it in .env
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
client = Groq(api_key=GROQ_API_KEY)

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[ChatMessage]
    context: Optional[str] = None

@app.post("/api/upload_audio")
async def process_audio(file: UploadFile = File(...)):
    if not GROQ_API_KEY:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY is not set")
    
    # Save file temporarily
    file_ext = file.filename.split('.')[-1]
    temp_file_name = f"temp_{uuid.uuid4()}.{file_ext}"
    with open(temp_file_name, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    try:
        # 1. Transcribe audio using Whisper
        with open(temp_file_name, "rb") as audio_file:
            transcription = client.audio.transcriptions.create(
                file=(temp_file_name, audio_file.read()),
                model="whisper-large-v3",
                response_format="json"
            )
        
        transcript_text = transcription.text
        
        # 2. Generate structured notes using LLM
        prompt = f"""
        You are a smart AI Note Generator. I will provide you with a raw lecture transcript.
        Please create beautifully structured notes in the following specific format exactly. Use Markdown.

        📚 Lecture Title: [Generate an appropriate title based on context]
        
        🔹 Key Topics:
        - [Topic 1]
        - [Topic 2]
        
        🔹 Important Definitions:
        - **Term**: Definition
        
        🔹 Detailed Notes (Bullet Points):
        - Include important details from the lecture
        
        🔹 Examples Discussed:
        - If any
        
        🔹 Summary:
        - A short paragraph summarizing the lecture
        
        🔹 Possible Exam Questions:
        1. [Question 1]
        2. [Question 2]
        
        Here is the transcript:
        {transcript_text}
        """

        completion = client.chat.completions.create(
            model="llama-3.1-8b-instant", # or mixtral-8x7b-32768
            messages=[
                {"role": "system", "content": "You are a helpful study assistant that takes excellent notes."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.4,
            max_tokens=2048
        )
        
        notes = completion.choices[0].message.content

        return {
            "transcript": transcript_text,
            "notes": notes
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Clean up temporary file
        if os.path.exists(temp_file_name):
            os.remove(temp_file_name)


@app.post("/api/chat")
async def chat_with_bot(request: ChatRequest):
    if not GROQ_API_KEY:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY is not set")

    system_prompt = "You are a helpful study assistant. Answer the user's questions based on their provided context/notes if any."
    if request.context:
        system_prompt += f"\n\nContext/Lecture Transcript to use:\n{request.context}"
    
    messages = [{"role": "system", "content": system_prompt}]
    
    for msg in request.messages:
        messages.append({"role": msg.role, "content": msg.content})

    try:
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            temperature=0.7,
            max_tokens=1024
        )
        
        response_text = completion.choices[0].message.content
        return {"response": response_text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
