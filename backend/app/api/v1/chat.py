from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from typing import List
from app.schemas.chat import ChatSessionOut, ChatSessionCreate, ChatMessageOut, ChatQueryRequest
from app.api.dependencies import get_current_user
from app.core.database import get_db
from app.models.chat import ChatSession, ChatMessage
from app.models.source import Source
from app.services.notebook import NotebookService
from app.services.rag import RAGService
import uuid
from datetime import datetime

router = APIRouter()

@router.get("/sessions/notebook/{notebook_id}", response_model=List[ChatSessionOut])
async def list_sessions(
    notebook_id: str,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    List all chat sessions associated with a specific notebook.
    Secured by user ownership checks.
    """
    # Verify notebook ownership
    NotebookService.get_notebook_by_id(db, notebook_id=notebook_id, user_id=current_user["id"])
    return db.query(ChatSession).filter(ChatSession.notebook_id == notebook_id).all()

@router.post("/sessions", response_model=ChatSessionOut, status_code=status.HTTP_201_CREATED)
async def create_session(
    session_in: ChatSessionCreate,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Create a new chat session under a notebook.
    """
    # Verify notebook ownership
    NotebookService.get_notebook_by_id(db, notebook_id=session_in.notebook_id, user_id=current_user["id"])
    
    new_sess = ChatSession(
        id=f"session-{uuid.uuid4().hex[:6]}",
        notebook_id=session_in.notebook_id,
        title=session_in.title or "New Study Session"
    )
    db.add(new_sess)
    db.commit()
    db.refresh(new_sess)
    return new_sess

@router.get("/sessions/{id}/messages", response_model=List[ChatMessageOut])
async def list_messages(
    id: str,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Retrieve message history for a specific chat session.
    """
    session = db.query(ChatSession).filter(ChatSession.id == id).first()
    if not session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found"
        )
    # Verify notebook ownership
    NotebookService.get_notebook_by_id(db, notebook_id=session.notebook_id, user_id=current_user["id"])
    
    return db.query(ChatMessage).filter(ChatMessage.session_id == id).order_by(ChatMessage.created_at.asc()).all()

@router.post("/sessions/{id}/query", response_model=ChatMessageOut)
async def query_chatbot(
    id: str,
    request: ChatQueryRequest,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Send a message to the chatbot.
    Returns a response grounded in the notebook sources.
    """
    from app.core.languages import validate_language_code
    language = validate_language_code(request.language)

    session = db.query(ChatSession).filter(ChatSession.id == id).first()
    if not session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found"
        )
    # Verify notebook ownership
    NotebookService.get_notebook_by_id(db, notebook_id=session.notebook_id, user_id=current_user["id"])
        
    # 1. Save user query message to DB
    user_msg = ChatMessage(
        id=f"msg-{uuid.uuid4().hex[:6]}",
        session_id=id,
        role="user",
        content=request.message,
        citations=[]
    )
    db.add(user_msg)
    db.commit()

    # 2. Retrieve recent chat history to pass as RAG memory
    history_messages = (
        db.query(ChatMessage)
        .filter(ChatMessage.session_id == id)
        .order_by(ChatMessage.created_at.asc())
        .all()
    )
    history_dicts = [{"role": m.role, "content": m.content} for m in history_messages]

    # 3. Execute live retrieval-augmented generation query
    rag_result = await RAGService.execute_rag_query(
        db=db,
        notebook_id=session.notebook_id,
        query_text=request.message,
        history_messages=history_dicts,
        language=language
    )

    # 4. Save assistant response and citation references to database
    assistant_msg = ChatMessage(
        id=f"msg-{uuid.uuid4().hex[:6]}",
        session_id=id,
        role="assistant",
        content=rag_result["answer"],
        citations=rag_result["citations"]
    )
    db.add(assistant_msg)
    db.commit()
    db.refresh(assistant_msg)

    return assistant_msg


@router.delete("/sessions/{id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_session(
    id: str,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Delete a chat session and cascade delete all messages logs.
    """
    session = db.query(ChatSession).filter(ChatSession.id == id).first()
    if not session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found"
        )
    # Verify notebook ownership
    NotebookService.get_notebook_by_id(db, notebook_id=session.notebook_id, user_id=current_user["id"])
    
    db.delete(session)
    db.commit()
    return


@router.post("/sessions/{id}/regenerate", response_model=ChatMessageOut)
async def regenerate_last_response(
    id: str,
    language: str = "en",
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Regenerate the last assistant response inside a chat session.
    Re-runs RAG similarity queries on the latest user question.
    """
    from app.core.languages import validate_language_code
    lang = validate_language_code(language)

    # 1. Verify notebook/session ownership
    session = db.query(ChatSession).filter(ChatSession.id == id).first()
    if not session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found"
        )
    NotebookService.get_notebook_by_id(db, notebook_id=session.notebook_id, user_id=current_user["id"])
    
    # 2. Get last message in the session
    all_messages = (
        db.query(ChatMessage)
        .filter(ChatMessage.session_id == id)
        .order_by(ChatMessage.created_at.desc())
        .all()
    )
    
    if not all_messages:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No message history exists in this session to regenerate."
        )
        
    last_assistant = None
    last_user = None
    
    # If the last message is assistant, we will replace/delete it
    if all_messages[0].role == "assistant":
        last_assistant = all_messages[0]
        # Search for the user message before it
        for msg in all_messages[1:]:
            if msg.role == "user":
                last_user = msg
                break
    else:
        # If the last message is user, we just treat it as the query
        last_user = all_messages[0]
        
    if not last_user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Could not identify user query to run regeneration."
        )
        
    # 3. Retrieve session history context (excluding the last assistant message)
    chrono_msgs = list(reversed(all_messages))
    if last_assistant:
        chrono_msgs = [m for m in chrono_msgs if m.id != last_assistant.id]
        
    history_dicts = [{"role": m.role, "content": m.content} for m in chrono_msgs]
    
    # 4. Re-run semantic RAG query
    rag_result = await RAGService.execute_rag_query(
        db=db,
        notebook_id=session.notebook_id,
        query_text=last_user.content,
        history_messages=history_dicts,
        language=lang
    )
    
    # 5. Delete the old assistant message if it exists
    if last_assistant:
        db.delete(last_assistant)
        db.commit()
        
    # 6. Save new assistant message
    new_assistant = ChatMessage(
        id=f"msg-{uuid.uuid4().hex[:6]}",
        session_id=id,
        role="assistant",
        content=rag_result["answer"],
        citations=rag_result["citations"]
    )
    db.add(new_assistant)
    db.commit()
    db.refresh(new_assistant)
    
    return new_assistant


@router.post("/sessions/{id}/translate", response_model=List[ChatMessageOut])
async def translate_session(
    id: str,
    language: str = "en",
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Live translates assistant responses in a chat session into the requested language (en, hi, mr).
    """
    from app.core.languages import validate_language_code
    from app.services.ai_provider import LLMProviderFactory
    lang = validate_language_code(language)

    session = db.query(ChatSession).filter(ChatSession.id == id).first()
    if not session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found"
        )
    NotebookService.get_notebook_by_id(db, notebook_id=session.notebook_id, user_id=current_user["id"])

    messages = (
        db.query(ChatMessage)
        .filter(ChatMessage.session_id == id)
        .order_by(ChatMessage.created_at.asc())
        .all()
    )

    if not messages:
        return []

    llm = LLMProviderFactory.get_provider()
    lang_names = {"en": "English", "hi": "Hindi (हिन्दी)", "mr": "Marathi (मराठी)"}
    target_name = lang_names.get(lang, "English")

    for msg in messages:
        if msg.role == "assistant" and msg.content:
            sys_prompt = f"You are a professional academic translator. Translate the text accurately into {target_name}. Preserve technical terms (e.g., Virtualization, Cloud, IaaS, PaaS) in standard or transliterated forms."
            prompt = f"Translate this assistant text into {target_name}:\n\n{msg.content}"
            try:
                translated_text = await llm.generate_response(prompt, sys_prompt)
                if translated_text and len(translated_text.strip()) > 10:
                    msg.content = translated_text.strip()
            except Exception as e:
                print(f"Error translating message {msg.id}: {e}")

    db.commit()
    return messages


