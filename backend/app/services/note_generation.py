import os
import json
import asyncio
from datetime import datetime
from sqlalchemy.orm import Session
from pydantic import ValidationError

from app.core.config import settings
from app.models.lecture import Lecture, Transcript
from app.models.source import Source
from app.models.note import Note
from app.schemas.note import NoteGenerationSchema
from app.services.ai_provider import LLMProviderFactory
from app.services.chunking import ChunkingService
from app.services.embedding import EmbeddingProviderFactory
from app.repositories.chunk import chunk_repo

def clean_json_response(raw: str) -> str:
    """
    Cleans wrapping markdown block characters from LLM responses if present.
    """
    cleaned = raw.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    return cleaned.strip()


def compile_to_markdown(note_data: dict) -> str:
    """
    Converts structured notes JSON into a clean academic Markdown document
    for RAG indexing.
    """
    md = []
    md.append(f"# {note_data.get('title', 'Lecture Notes')}\n")
    md.append(f"## Overview\n{note_data.get('summary', '')}\n")
    
    md.append("## Topics\n")
    for topic in note_data.get("topics", []):
        md.append(f"### {topic.get('title', '')}\n")
        md.append(f"{topic.get('explanation', '')}\n")
        if topic.get("important_points"):
            md.append("**Key Points:**")
            for pt in topic["important_points"]:
                md.append(f"- {pt}")
            md.append("")
        if topic.get("examples"):
            md.append("**Examples:**")
            for ex in topic["examples"]:
                md.append(f"- {ex}")
            md.append("")
            
    if note_data.get("key_terms"):
        md.append("## Key Terms")
        for term in note_data["key_terms"]:
            md.append(f"- {term}")
        md.append("")
        
    if note_data.get("important_concepts"):
        md.append("## Important Concepts")
        for concept in note_data["important_concepts"]:
            md.append(f"- {concept}")
        md.append("")

    if note_data.get("exam_points"):
        md.append("## Exam-Oriented Points")
        for pt in note_data["exam_points"]:
            md.append(f"- {pt}")
        md.append("")

    if note_data.get("quick_revision"):
        md.append("## Quick Revision")
        for pt in note_data["quick_revision"]:
            md.append(f"- {pt}")
        md.append("")
        
    return "\n".join(md)


def generate_notes_in_background(note_id: str, transcript_id: str, db_session_factory):
    """
    Background worker that runs Note Generation, schema validation, Markdown compilation,
    chunking, vector embedding generation, and DB updates.
    """
    db = db_session_factory()
    try:
        note = db.query(Note).filter(Note.id == note_id).first()
        transcript = db.query(Transcript).filter(Transcript.id == transcript_id).first()
        
        if not note or not transcript:
            return

        note.status = "GENERATING"
        db.add(note)
        db.commit()

        # Instantiate LLM provider
        llm = LLMProviderFactory.get_provider()
        transcript_text = transcript.text

        # Build prompt instructions
        lang_code = getattr(note, "language_code", "en")
        lang_instruction = ""
        if lang_code == "hi":
            lang_instruction = (
                "\nIMPORTANT: You must write all human-readable text values (titles, summaries, explanations, terms, concepts) "
                "in HINDI (हिन्दी). Technical terms (like Virtualization, Docker, PaaS, IaaS, API) must be kept in their standard form or written "
                "in standard technical spelling (e.g. 'Virtualization'), but explain them in Hindi. "
                "Do NOT translate JSON keys."
            )
        elif lang_code == "mr":
            lang_instruction = (
                "\nIMPORTANT: You must write all human-readable text values (titles, summaries, explanations, terms, concepts) "
                "in MARATHI (मराठी). Technical terms (like Virtualization, Docker, PaaS, IaaS, API) must be kept in their standard form or written "
                "in standard technical spelling (e.g. 'Virtualization'), but explain them in Marathi. "
                "Do NOT translate JSON keys."
            )

        sys_instruction = (
            "You are a professional software architect and academic notes generation assistant. "
            "You must compile the lecture transcript into a structured notes outline. "
            "IMPORTANT: Base your notes ONLY on the provided lecture transcript text. Do NOT invent concepts, "
            "definitions, or examples. If a section has no backing transcript data, say 'No detail in lecture' or omit it. "
            "You must respond ONLY with a valid JSON object matching the requested schema. "
            "No extra preamble or explanation outside the JSON."
            f"{lang_instruction}"
        )

        schema_json_format = """
        {
          "title": "Topic title",
          "summary": "High-level lecture overview",
          "topics": [
            {
              "title": "Subtopic title",
              "explanation": "Detailed explanation based strictly on transcript",
              "important_points": ["Point A", "Point B"],
              "examples": ["Example 1"]
            }
          ],
          "key_terms": ["Term A: Definition"],
          "important_concepts": ["Concept X"],
          "exam_points": ["Exam target A"],
          "quick_revision": ["Summary tip A"]
        }
        """

        prompt = (
            f"Please generate structured exam notes for this lecture transcript.\n\n"
            f"--- START LECTURE TRANSCRIPT ---\n{transcript_text}\n--- END LECTURE TRANSCRIPT ---\n\n"
            f"Adhere strictly to this JSON format and schema structure:\n{schema_json_format}\n\n"
            f"Return the JSON object only."
        )

        # Long Transcripts Map-Reduce Synthesis Strategy
        if len(transcript_text) > 15000:
            # Split transcript into 12000-character segments
            chunk_size = 12000
            segments = [transcript_text[i:i+chunk_size] for i in range(0, len(transcript_text), chunk_size)]
            
            intermediate_summaries = []
            for idx, seg in enumerate(segments):
                part_prompt = (
                    f"Extract all primary topics, key terms, definitions, and exam points from this segment "
                    f"of a long lecture transcript (Part {idx+1}/{len(segments)}).\n\n"
                    f"--- SEGMENT CONTENT ---\n{seg}\n--- END SEGMENT CONTENT ---\n\n"
                    f"Return a structured list of bullet points detailing the contents. Be thorough."
                    f"{lang_instruction}"
                )
                part_response = asyncio.run(llm.generate_response(part_prompt, "Extract facts from the transcript segment."))
                intermediate_summaries.append(part_response)

            # Consolidated Synthesis prompt
            synth_prompt = (
                f"Combine and synthesize the following segment extracts into a single unified notes structure. "
                f"Ensure there is no duplication and all concepts are organized logically.\n\n"
                f"--- EXTRACTS ---\n" + "\n\n".join(intermediate_summaries) + "\n--- END EXTRACTS ---\n\n"
                f"Structure your final synthesized output exactly in this JSON format:\n{schema_json_format}\n\n"
                f"Return JSON only."
                f"{lang_instruction}"
            )
            raw_response = asyncio.run(llm.generate_response(synth_prompt, sys_instruction))
        else:
            # Single-pass execution
            raw_response = asyncio.run(llm.generate_response(prompt, sys_instruction))

        # Parse and Validate JSON output
        cleaned_str = clean_json_response(raw_response)
        try:
            structured_data = json.loads(cleaned_str)
            # Validate schema
            validated_note = NoteGenerationSchema(**structured_data)
            note.structured_content = validated_note.model_dump()
        except Exception as json_err:
            print(f"Schema validation failed on first pass: {json_err}. Attempting recovery once...")
            # Simple retry recovery logic
            retry_prompt = (
                f"Your previous response failed JSON/Schema validation. Parse details: {str(json_err)}\n\n"
                f"Raw output was:\n{cleaned_str}\n\n"
                f"Correct it and output ONLY a valid JSON conforming to this schema:\n{schema_json_format}"
            )
            retry_res = asyncio.run(llm.generate_response(retry_prompt, sys_instruction))
            cleaned_retry = clean_json_response(retry_res)
            structured_data = json.loads(cleaned_retry)
            validated_note = NoteGenerationSchema(**structured_data)
            note.structured_content = validated_note.model_dump()

        # Update note status to INDEXING
        note.status = "INDEXING"
        db.add(note)
        db.commit()

        # Compile JSON to Markdown text
        markdown_text = compile_to_markdown(note.structured_content)

        # Create RAG Source representation
        note_source = Source(
            notebook_id=note.notebook_id,
            name=f"{note.title} Source Note",
            source_type="NOTE",
            status="PROCESSING",
            metadata_json={
                "note_id": note.id,
                "generated_at": datetime.utcnow().isoformat() + "Z"
            }
        )
        db.add(note_source)
        db.commit()
        db.refresh(note_source)

        # Update note source linkage
        note.source_id = note_source.id
        db.add(note)
        db.commit()

        # Chunk markdown text using existing ChunkingService
        blocks = [{
            "page_number": 1,
            "text": markdown_text,
            "location_metadata": {
                "note_id": note.id,
                "source_type": "NOTE"
            }
        }]
        chunks_data = ChunkingService.chunk_document(blocks)

        # Generate embeddings in batches using existing EmbeddingProvider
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
                "source_id": note_source.id,
                "text": chunk["text"],
                "chunk_index": chunk["chunk_index"],
                "page_number": chunk["page_number"],
                "location_metadata": chunk["location_metadata"],
                "embedding": chunk.get("embedding")
            })
            
        chunk_repo.create_batch(db, chunks_in=db_chunks)

        # Update statuses to READY
        note.status = "READY"
        note_source.status = "READY"
        note_source.metadata_json = {
            **(note_source.metadata_json or {}),
            "chunk_count": len(chunks_data),
            "embedded_count": len(chunks_data),
            "processed_at": datetime.utcnow().isoformat() + "Z"
        }
        db.add(note)
        db.add(note_source)
        db.commit()

    except Exception as e:
        print(f"Error background generating notes for {note_id}: {e}")
        db.rollback()
        
        # Mark Note as FAILED
        note = db.query(Note).filter(Note.id == note_id).first()
        if note:
            note.status = "FAILED"
            note.processing_error = str(e)[:250]
            db.add(note)
            db.commit()
    finally:
        db.close()


class NoteGenerationService:
    """
    Service class managing note fetch operations.
    """
    @staticmethod
    def get_note_by_id(db: Session, note_id: str, user_id: str) -> Note:
        """
        Fetches an owned note by ID, verifying notebook ownership.
        """
        note = db.query(Note).filter(Note.id == note_id).first()
        if not note:
            from fastapi import HTTPException
            raise HTTPException(status_code=404, detail="Note not found")
            
        from app.services.notebook import NotebookService
        NotebookService.get_notebook_by_id(db, notebook_id=note.notebook_id, user_id=user_id)
        return note
