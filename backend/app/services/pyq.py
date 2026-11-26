import os
import json
import math
import asyncio
from datetime import datetime
from sqlalchemy.orm import Session
from fastapi import HTTPException, status

from app.core.config import settings
from app.models.pyq import PYQ, Question, Topic, QuestionSimilarity
from app.models.source import Source
from app.services.storage import LocalStorageProvider
from app.services.document import DocumentProcessorFactory
from app.services.ai_provider import LLMProviderFactory
from app.services.embedding import EmbeddingProviderFactory
from app.services.notebook import NotebookService
from app.schemas.pyq import LLMQuestionExtractionSchema

def calculate_cosine_similarity(vec1: list[float], vec2: list[float]) -> float:
    """
    Computes cosine similarity between two float vectors.
    """
    if not vec1 or not vec2 or len(vec1) != len(vec2):
        return 0.0
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    norm_a = math.sqrt(sum(a * a for a in vec1))
    norm_b = math.sqrt(sum(b * b for b in vec2))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot_product / (norm_a * norm_b)


def normalize_question_text(text: str) -> str:
    """
    Normalizes text for basic similarity comparison checks.
    """
    import re
    # Lowercase and strip numeric question tags
    cleaned = text.lower().strip()
    cleaned = re.sub(r'^(q\s*[\.\-]?\s*\d+|question\s*\d+|\d+)([\)\.\-\s]+)?\s*', '', cleaned)
    # Remove extra spaces and special marks
    cleaned = re.sub(r'\s+', ' ', cleaned)
    return cleaned.strip()


def process_pyq_in_background(pyq_id: str, file_path: str, filename: str, db_session_factory):
    """
    Background worker coordinates: text parsing, LLM-assisted question extraction,
    topic mapping, cosine similarity calculations, and db updates.
    """
    db = db_session_factory()
    try:
        pyq = db.query(PYQ).filter(PYQ.id == pyq_id).first()
        if not pyq:
            return

        pyq.status = "PROCESSING"
        db.add(pyq)
        db.commit()

        # 1. Parse Document Text
        processor = DocumentProcessorFactory.get_processor(filename)
        blocks = processor.extract_text_with_metadata(file_path)
        paper_text = "\n".join([b["text"] for b in blocks])

        # 2. Extract Questions using LLM
        pyq.status = "EXTRACTING_QUESTIONS"
        db.add(pyq)
        db.commit()

        llm = LLMProviderFactory.get_provider()
        sys_instruction = (
            "You are a professional software architect and academic question parser. "
            "Examine the text of this previous year exam question paper and extract all questions. "
            "Do NOT invent questions. Extract the original question number, question text, and marks. "
            "Conform strictly to the requested JSON schema. Return JSON only."
        )

        schema_json_format = """
        {
          "questions": [
            {
              "question_number": "Q1",
              "question_text": "Original text of the question",
              "marks": 10,
              "question_type": "Descriptive / Multiple Choice",
              "subquestions": ["Subquestion 1", "Subquestion 2"]
            }
          ]
        }
        """

        prompt = (
            f"Analyze this exam paper and extract its questions.\n\n"
            f"--- START EXAM TEXT ---\n{paper_text}\n--- END EXAM TEXT ---\n\n"
            f"Adhere strictly to this JSON schema structure:\n{schema_json_format}\n\n"
            f"Return JSON only."
        )

        # Dispatch extraction request
        raw_res = asyncio.run(llm.generate_response(prompt, sys_instruction))
        
        # Clean markdown code blocks from response
        from app.services.note_generation import clean_json_response
        cleaned_res = clean_json_response(raw_res)
        
        # Parse and validate JSON structure
        try:
            parsed_data = json.loads(cleaned_res)
            validated_data = LLMQuestionExtractionSchema(**parsed_data)
        except Exception as parse_err:
            print(f"JSON validation failed: {parse_err}. Retrying once...")
            retry_prompt = (
                f"Your previous response failed validation: {str(parse_err)}\n"
                f"Output was:\n{cleaned_res}\n\n"
                f"Correct it and output ONLY valid JSON matching this schema:\n{schema_json_format}"
            )
            retry_res = asyncio.run(llm.generate_response(retry_prompt, sys_instruction))
            cleaned_retry = clean_json_response(retry_res)
            parsed_data = json.loads(cleaned_retry)
            validated_data = LLMQuestionExtractionSchema(**parsed_data)

        # 3. Analyze extracted questions (Embeddings + Similarity + Topics)
        pyq.status = "ANALYZING"
        db.add(pyq)
        db.commit()

        embed_provider = EmbeddingProviderFactory.get_provider()
        
        # Save questions and compute characteristics
        db_questions = []
        for q in validated_data.questions:
            # Generate Embedding vector
            q_emb = embed_provider.get_embedding(q.question_text)
            
            # Combine subquestions into text if present
            full_text = q.question_text
            if q.subquestions:
                full_text += "\n" + "\n".join(q.subquestions)
                
            db_q = Question(
                pyq_id=pyq.id,
                question_number=q.question_number,
                question_text=full_text,
                normalized_text=normalize_question_text(full_text),
                marks=q.marks,
                question_type=q.question_type or "Descriptive",
                year=pyq.year,
                page_number=1, # Default 1
                embedding=q_emb
            )
            db.add(db_q)
            db.commit()
            db.refresh(db_q)
            db_questions.append(db_q)

        # Extract topics for each question in a single call to optimize performance
        topics_prompt = (
            "Identify the core academic topics or concepts associated with each of the following exam questions.\n"
            "Respond strictly in this JSON format mapping question numbers to a list of topic names (camelcase or standard text, e.g. 'Virtualization', 'Cloud Service Models'):\n"
            "{\n"
            "  \"topics_mapping\": [\n"
            "    { \"question_number\": \"Q1\", \"topics\": [\"Topic A\", \"Topic B\"] }\n"
            "  ]\n"
            "}\n\n"
            "--- QUESTIONS ---\n" +
            "\n".join([f"{q.question_number}: {q.question_text}" for q in db_questions]) +
            "\n--- END QUESTIONS ---\n\n"
            "Return JSON only."
        )
        
        topics_res = asyncio.run(llm.generate_response(topics_prompt, "You are a topic classifier helper. Output JSON only."))
        cleaned_topics = clean_json_response(topics_res)
        
        try:
            topics_data = json.loads(cleaned_topics)
            mappings = topics_data.get("topics_mapping", [])
            for item in mappings:
                q_num = item.get("question_number")
                t_list = item.get("topics", [])
                
                # Link topics to matched question
                target_q = next((x for x in db_questions if x.question_number == q_num), None)
                if target_q and t_list:
                    for t_name in t_list:
                        t_name_clean = t_name.strip()
                        if not t_name_clean:
                            continue
                        # Find or create Topic
                        topic = db.query(Topic).filter(Topic.name == t_name_clean).first()
                        if not topic:
                            topic = Topic(name=t_name_clean)
                            db.add(topic)
                            db.commit()
                            db.refresh(topic)
                        if topic not in target_q.topics:
                            target_q.topics.append(topic)
                            db.add(target_q)
                            db.commit()
        except Exception as e:
            print(f"Failed to extract and link topics: {e}")

        # Compute semantic similarities against all other questions in the notebook
        # Query all other questions in this notebook (excluding the ones from the active PYQ)
        other_questions = (
            db.query(Question)
            .join(PYQ)
            .filter(PYQ.notebook_id == pyq.notebook_id, Question.pyq_id != pyq.id)
            .all()
        )

        for q in db_questions:
            q_emb = q.embedding
            if not q_emb:
                continue
                
            for other_q in other_questions:
                other_emb = other_q.embedding
                if not other_emb:
                    continue
                    
                sim_score = calculate_cosine_similarity(q_emb, other_emb)
                
                # Threshold classifications
                if sim_score >= 0.60:
                    sim_type = "RELATED"
                    if sim_score >= 0.90:
                        sim_type = "EXACT"
                    elif sim_score >= 0.75:
                        sim_type = "SIMILAR"
                        
                    # Save similarities
                    similarity = QuestionSimilarity(
                        question_id=q.id,
                        similar_question_id=other_q.id,
                        similarity_score=sim_score,
                        similarity_type=sim_type
                    )
                    db.add(similarity)
            db.commit()

        # Mark PYQ as READY
        pyq.status = "READY"
        db.add(pyq)
        db.commit()

    except Exception as e:
        print(f"Error background processing PYQ {pyq_id}: {e}")
        db.rollback()
        
        pyq = db.query(PYQ).filter(PYQ.id == pyq_id).first()
        if pyq:
            pyq.status = "FAILED"
            pyq.processing_error = str(e)[:250]
            db.add(pyq)
            db.commit()
    finally:
        db.close()


class PYQService:
    """
    Service layer for PYQ analysis and CRUD actions.
    """
    @staticmethod
    def get_pyq_by_id(db: Session, pyq_id: str, user_id: str) -> PYQ:
        """
        Fetches an owned PYQ, checking notebook access security.
        """
        pyq = db.query(PYQ).filter(PYQ.id == pyq_id).first()
        if not pyq:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="PYQ not found"
            )
        NotebookService.get_notebook_by_id(db, notebook_id=pyq.notebook_id, user_id=user_id)
        return pyq

    @staticmethod
    def list_notebook_pyqs(db: Session, notebook_id: str, user_id: str) -> list[PYQ]:
        """
        Lists all uploaded PYQ papers, checking notebook access.
        """
        NotebookService.get_notebook_by_id(db, notebook_id=notebook_id, user_id=user_id)
        return db.query(PYQ).filter(PYQ.notebook_id == notebook_id).all()

    @staticmethod
    def analyze_pyq(db: Session, pyq_id: str, user_id: str) -> dict:
        """
        Aggregates frequency logs, most repeated question structures, and important topics.
        """
        pyq = PYQService.get_pyq_by_id(db, pyq_id=pyq_id, user_id=user_id)
        notebook_id = pyq.notebook_id

        # 1. Gather all questions in this notebook
        notebook_questions = (
            db.query(Question)
            .join(PYQ)
            .filter(PYQ.notebook_id == notebook_id)
            .all()
        )
        total_questions = len(notebook_questions)

        # 2. Extract years
        years_list = sorted(list(set([q.year for q in notebook_questions if q.year is not None])), reverse=True)

        # 3. Topic Frequency analysis
        # Count occurrences of topics in notebook questions
        topic_frequency = {}
        for q in notebook_questions:
            for topic in q.topics:
                if topic.name not in topic_frequency:
                    topic_frequency[topic.name] = {
                        "topic": topic.name,
                        "frequency": 0,
                        "years": set()
                    }
                topic_frequency[topic.name]["frequency"] += 1
                if q.year is not None:
                    topic_frequency[topic.name]["years"].add(q.year)

        # Convert sets to sorted lists and rank topics using the scoring formula:
        # score = occurrences * 2 + len(years_list) * 3
        important_topics = []
        for tf in topic_frequency.values():
            tf_years = sorted(list(tf["years"]), reverse=True)
            score = tf["frequency"] * 2 + len(tf_years) * 3
            important_topics.append({
                "topic": tf["topic"],
                "frequency": tf["frequency"],
                "years": tf_years,
                "score": score
            })
            
        important_topics.sort(key=lambda x: x["score"], reverse=True)

        # Remove score key before returning (matches PYQAnalysisTopic schema)
        for t in important_topics:
            del t["score"]

        # 4. Repeated/Similar Questions aggregation
        # Find questions in the active PYQ that have similarity links to questions in other years
        active_questions = db.query(Question).filter(Question.pyq_id == pyq_id).all()
        repeated_questions = []
        seen_matched_texts = set()

        for q in active_questions:
            # Query similarities linked to this question
            sims = (
                db.query(QuestionSimilarity)
                .filter(QuestionSimilarity.question_id == q.id)
                .all()
            )
            
            if sims:
                matched_years = {q.year} if q.year is not None else set()
                similarity_types = []
                for sim in sims:
                    # Find the matched similar question
                    other_q = db.query(Question).filter(Question.id == sim.similar_question_id).first()
                    if other_q and other_q.year is not None:
                        matched_years.add(other_q.year)
                        similarity_types.append(sim.similarity_type)
                
                # Check for duplicates to prevent listing similar concepts twice
                norm_text = q.normalized_text or normalize_question_text(q.question_text)
                if norm_text not in seen_matched_texts and len(matched_years) > 1:
                    seen_matched_texts.add(norm_text)
                    # Find highest similarity category
                    best_sim = "RELATED"
                    if "EXACT" in similarity_types:
                        best_sim = "EXACT"
                    elif "SIMILAR" in similarity_types:
                        best_sim = "SIMILAR"
                        
                    repeated_questions.append({
                        "question_text": q.question_text,
                        "frequency": len(matched_years),
                        "years": sorted(list(matched_years), reverse=True),
                        "similarity_type": best_sim
                    })
                    
        repeated_questions.sort(key=lambda x: x["frequency"], reverse=True)

        return {
            "pyq_id": pyq.id,
            "total_questions": total_questions,
            "years": years_list,
            "important_topics": important_topics[:10], # Top 10
            "repeated_questions": repeated_questions
        }
