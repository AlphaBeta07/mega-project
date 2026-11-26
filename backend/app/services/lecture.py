import os
import asyncio
from datetime import datetime
from sqlalchemy.orm import Session
from fastapi import HTTPException, status

from app.core.config import settings
from app.models.lecture import Lecture, Transcript
from app.models.source import Source
from app.services.transcription import TranscriptionProviderFactory
from app.services.chunking import ChunkingService
from app.services.embedding import EmbeddingProviderFactory
from app.repositories.chunk import chunk_repo
from app.services.notebook import NotebookService

def transcribe_lecture_in_background(lecture_id: str, file_path: str, db_session_factory):
    """
    Background task executing audio transcription, segment mapping, chunking,
    vector embedding generation, and DB updates.
    """
    db = db_session_factory()
    try:
        lecture = db.query(Lecture).filter(Lecture.id == lecture_id).first()
        if not lecture:
            return

        # 1. Update status to TRANSCRIBING
        lecture.status = "TRANSCRIBING"
        db.add(lecture)
        db.commit()

        # 2. Run Whisper speech recognition via async event loop call
        provider = TranscriptionProviderFactory.get_provider()
        transcript_data = asyncio.run(provider.transcribe(file_path))
        
        # 3. Update status to CHUNKING
        lecture.status = "CHUNKING"
        lecture.duration = transcript_data.get("duration", 0.0)
        db.add(lecture)
        db.commit()

        # 4. CreateTranscript RAG searchable Source record
        transcript_source = Source(
            notebook_id=lecture.notebook_id,
            name=f"{lecture.title} Transcript",
            source_type="TRANSCRIPT",
            status="PROCESSING",
            metadata_json={
                "lecture_id": lecture.id,
                "duration": transcript_data.get("duration", 0.0),
                "language": transcript_data.get("language", "english")
            }
        )
        db.add(transcript_source)
        db.commit()
        db.refresh(transcript_source)

        # 5. Create Transcript record
        new_transcript = Transcript(
            lecture_id=lecture.id,
            source_id=transcript_source.id,
            text=transcript_data.get("text", ""),
            language=transcript_data.get("language", "english"),
            duration=transcript_data.get("duration", 0.0),
            segments=transcript_data.get("segments", [])
        )
        db.add(new_transcript)
        db.commit()

        # 6. Group Whisper timestamps into larger 600-character blocks for semantic density
        segments = transcript_data.get("segments", [])
        blocks = []
        current_text = ""
        current_start = None
        current_end = None
        group_idx = 1

        for seg in segments:
            if current_start is None:
                current_start = seg.get("start", 0.0)
            current_end = seg.get("end", 0.0)
            
            seg_text = seg.get("text", "").strip()
            if not seg_text:
                continue
                
            if current_text:
                current_text += " " + seg_text
            else:
                current_text = seg_text
                
            if len(current_text) >= 600:
                blocks.append({
                    "page_number": group_idx,
                    "text": current_text,
                    "location_metadata": {
                        "start_time": current_start,
                        "end_time": current_end
                    }
                })
                group_idx += 1
                current_text = ""
                current_start = None
                current_end = None
                
        if current_text:
            blocks.append({
                "page_number": group_idx,
                "text": current_text,
                "location_metadata": {
                    "start_time": current_start,
                    "end_time": current_end
                }
            })

        # 7. Chunk and embed using the existing pipeline
        chunks_data = ChunkingService.chunk_document(blocks)
        
        # Set status EMBEDDING
        lecture.status = "EMBEDDING"
        db.add(lecture)
        db.commit()

        # Generate vectors
        embed_provider = EmbeddingProviderFactory.get_provider()
        batch_size = settings.EMBEDDING_BATCH_SIZE
        
        for i in range(0, len(chunks_data), batch_size):
            batch_chunks = chunks_data[i:i+batch_size]
            texts = [c["text"] for c in batch_chunks]
            vectors = embed_provider.get_embeddings(texts)
            
            for idx, vec in enumerate(vectors):
                batch_chunks[idx]["embedding"] = vec

        # Save to chunks table
        db_chunks = []
        for chunk in chunks_data:
            db_chunks.append({
                "source_id": transcript_source.id,
                "text": chunk["text"],
                "chunk_index": chunk["chunk_index"],
                "page_number": chunk["page_number"],
                "location_metadata": chunk["location_metadata"],
                "embedding": chunk.get("embedding")
            })
            
        chunk_repo.create_batch(db, chunks_in=db_chunks)

        # 8. Mark both READY
        lecture.status = "READY"
        transcript_source.status = "READY"
        transcript_source.metadata_json = {
            **(transcript_source.metadata_json or {}),
            "chunk_count": len(chunks_data),
            "embedded_count": len(chunks_data),
            "processed_at": datetime.utcnow().isoformat() + "Z"
        }
        db.add(lecture)
        db.add(transcript_source)
        db.commit()

    except Exception as e:
        print(f"Error background transcribing lecture {lecture_id}: {e}")
        db.rollback()
        
        # Mark as FAILED
        lecture = db.query(Lecture).filter(Lecture.id == lecture_id).first()
        if lecture:
            lecture.status = "FAILED"
            lecture.processing_error = str(e)[:250]
            db.add(lecture)
            db.commit()
    finally:
        db.close()


class LectureService:
    """
    Lecture Service mapping APIs and DB transactions.
    """
    @staticmethod
    def get_lecture_by_id(db: Session, lecture_id: str, user_id: str) -> Lecture:
        """
        Fetches an owned lecture by ID, enforcing notebook user ownership.
        """
        lecture = db.query(Lecture).filter(Lecture.id == lecture_id).first()
        if not lecture:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Lecture not found"
            )
        # Verify notebook ownership
        NotebookService.get_notebook_by_id(db, notebook_id=lecture.notebook_id, user_id=user_id)
        return lecture

    @staticmethod
    def list_notebook_lectures(db: Session, notebook_id: str, user_id: str) -> list[Lecture]:
        """
        Lists all lectures in a notebook, enforcing ownership.
        """
        NotebookService.get_notebook_by_id(db, notebook_id=notebook_id, user_id=user_id)
        return db.query(Lecture).filter(Lecture.id.like("lecture-%"), Lecture.notebook_id == notebook_id).all()
