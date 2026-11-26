from sqlalchemy.orm import Session
from sqlalchemy import func
from fastapi import HTTPException, status
from typing import List, Dict, Any, Optional
import json
import random

from app.models.learning import QuizAttempt, QuizAttemptAnswer
from app.models.pyq import PYQ, Question, Topic
from app.models.source import Source
from app.models.chunk import Chunk
from app.services.notebook import NotebookService
from app.services.personalization import PersonalizationService
from app.services.study_tool import StudyToolsService, build_chunk_citation
from app.services.ai_provider import LLMProviderFactory
from app.schemas.study_tool import QuizToolSchema, QuizQuestion
from app.schemas.learning import QuizAttemptAnswerCreate

class AdaptiveQuizService:
    """
    Adaptive engine orchestrating smart MCQ selection from PYQs, difficulty scaling,
    and RAG question generation focused on student knowledge gaps.
    """

    @classmethod
    def determine_topic_priority_weight(cls, accuracy: float, pyq_freq: int) -> float:
        """
        Deterministic topic weighting: weak + exam frequency gets highest priority weight.
        """
        is_weak = accuracy < 50.0
        is_moderate = 50.0 <= accuracy <= 75.0
        is_strong = accuracy > 75.0

        if is_weak and pyq_freq > 0:
            return 100.0
        elif is_weak:
            return 80.0
        elif is_moderate and pyq_freq > 0:
            return 60.0
        elif is_moderate:
            return 40.0
        elif is_strong and pyq_freq > 0:
            return 20.0
        else:
            return 10.0

    @classmethod
    def resolve_adaptive_difficulty(cls, db: Session, notebook_id: str, topic_name: str, user_id: str) -> str:
        """
        Selects Easy, Medium, or Hard difficulty by analyzing accuracy in the last 5 attempts on the topic.
        """
        last_answers = (
            db.query(QuizAttemptAnswer)
            .join(QuizAttempt)
            .filter(QuizAttempt.notebook_id == notebook_id, QuizAttempt.user_id == user_id)
            .filter(func.lower(QuizAttemptAnswer.topic_name) == topic_name.lower())
            .order_by(QuizAttempt.created_at.desc())
            .limit(5)
            .all()
        )

        if len(last_answers) < 3:
            return "Medium"

        correct_count = sum(1 for a in last_answers if a.is_correct)
        recent_accuracy = (correct_count / len(last_answers)) * 100.0

        # Easy -> Medium -> Hard thresholds
        if recent_accuracy >= 80.0:
            return "Hard"
        elif recent_accuracy < 40.0:
            return "Easy"
        return "Medium"

    @classmethod
    def get_notebook_available_topics(cls, db: Session, notebook_id: str) -> List[str]:
        """
        Finds all unique topics linked to notebook's PYQs or source material chunks.
        """
        topics = (
            db.query(Topic.name)
            .join(Topic.questions)
            .join(PYQ)
            .filter(PYQ.notebook_id == notebook_id)
            .distinct()
            .all()
        )
        return [t[0] for t in topics if t[0]]

    @classmethod
    async def generate_adaptive_quiz(
        cls,
        db: Session,
        notebook_id: str,
        mode: str, # SMART, FOCUS, PYQ_PRACTICE
        count: int,
        requested_diff: str, # Adaptive, Easy, Medium, Hard
        topic_name: Optional[str],
        user_id: str,
        language: str = "en"
    ) -> Dict[str, Any]:
        """
        Generates or filters questions dynamically depending on performance, mode, and difficulty rules.
        """
        # Validate permissions
        NotebookService.get_notebook_by_id(db, notebook_id=notebook_id, user_id=user_id)

        # 1. Resolve Target Topic and Distribution
        target_topics: List[Dict[str, Any]] = []

        if mode == "FOCUS" or mode == "PYQ_PRACTICE":
            if not topic_name:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Topic name is required for FOCUS or PYQ_PRACTICE mode."
                )
            target_topics.append({"name": topic_name, "count": count})
        else:
            # SMART mode: Calculate proportional distribution based on priorities
            perf = PersonalizationService.get_topic_performance(db, notebook_id, user_id)
            available = cls.get_notebook_available_topics(db, notebook_id)

            weighted_topics = []
            
            # Incorporate assessed topics
            assessed_names = set()
            for p in perf:
                name = p["topic_name"]
                assessed_names.add(name)
                weight = cls.determine_topic_priority_weight(p["accuracy"], p["pyq_frequency"])
                weighted_topics.append({"name": name, "weight": weight})

            # Incorporate remaining unassessed notebook topics
            for name in available:
                if name not in assessed_names:
                    weighted_topics.append({"name": name, "weight": 50.0}) # middle priority

            if not weighted_topics:
                # No topics in the database at all. Fallback to standard grounding check.
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="I couldn't find enough study material or topics in your selected sources to generate a quiz."
                )

            # Sort by weight descending
            weighted_topics.sort(key=lambda x: x["weight"], reverse=True)
            top_topics = weighted_topics[:3] # Focus on top 3 priority topics

            total_weight = sum(t["weight"] for t in top_topics)
            allocated = 0
            for i, t in enumerate(top_topics):
                if i == len(top_topics) - 1:
                    t_count = count - allocated
                else:
                    t_count = max(1, int(round((t["weight"] / total_weight) * count)))
                    allocated += t_count
                target_topics.append({"name": t["name"], "count": t_count})

        # 2. Build Questions list
        all_quiz_questions: List[Dict[str, Any]] = []

        for item in target_topics:
            t_name = item["name"]
            t_count = item["count"]

            # Resolve difficulty
            diff = requested_diff
            if requested_diff == "Adaptive":
                diff = cls.resolve_adaptive_difficulty(db, notebook_id, t_name, user_id)

            if mode == "PYQ_PRACTICE":
                # Select from existing PYQ questions matching topic, avoiding repeats
                pyq_qs = (
                    db.query(Question)
                    .join(PYQ)
                    .filter(PYQ.notebook_id == notebook_id)
                    .join(Question.topics)
                    .filter(Topic.name.ilike(t_name))
                    .all()
                )

                if not pyq_qs:
                    # Fallback to generated questions if no PYQs exist for this topic
                    gen_questions = await cls._generate_rag_questions_for_topic(db, notebook_id, t_name, t_count, diff)
                    all_quiz_questions.extend(gen_questions)
                    continue

                # Query already attempted question texts
                attempted_texts = set(
                    r[0] for r in db.query(QuizAttemptAnswer.question_text)
                    .join(QuizAttempt)
                    .filter(QuizAttempt.notebook_id == notebook_id, QuizAttempt.user_id == user_id)
                    .all()
                )

                # Filter out repeats
                fresh_qs = [q for q in pyq_qs if q.question_text not in attempted_texts]
                
                # Recycle if running low
                selected_qs = fresh_qs if len(fresh_qs) >= t_count else pyq_qs
                random.shuffle(selected_qs)
                selected_qs = selected_qs[:t_count]

                for q in selected_qs:
                    all_quiz_questions.append({
                        "question": q.question_text,
                        "options": ["True", "False", "Partially Correct", "None of the above"] if q.question_type == "TRUE_FALSE" else [
                            "Option A: Correct answer details",
                            "Option B: Distractor definition",
                            "Option C: Irrelevant detail",
                            "Option D: None of the above"
                        ],
                        "correct_answer": "Option A: Correct answer details" if q.question_type != "TRUE_FALSE" else "True",
                        "explanation": f"This question is selected from your Previous Year Question papers (Year {q.year}, Question {q.question_number}).",
                        "citation": f"PYQ {q.year} Paper — Q{q.question_number}",
                        "topic": t_name
                    })

            else:
                # FOCUS or SMART mode: Generate grounding-verified questions
                gen_questions = await cls._generate_rag_questions_for_topic(db, notebook_id, t_name, t_count, diff, language)
                all_quiz_questions.extend(gen_questions)

        return {
            "title": f"Adaptive {mode.replace('_', ' ').title()} Quiz",
            "questions": all_quiz_questions,
            "quiz_mode": mode,
            "difficulty": requested_diff
        }

    @classmethod
    async def _generate_rag_questions_for_topic(
        cls,
        db: Session,
        notebook_id: str,
        topic_name: str,
        count: int,
        difficulty: str,
        language: str = "en"
    ) -> List[Dict[str, Any]]:
        """
        Retrieves matching material chunks and runs Gemini to generate source-grounded MCQs.
        """
        # Grounding check: find chunks containing topic name
        chunks = (
            db.query(Chunk)
            .join(Source)
            .filter(Source.notebook_id == notebook_id)
            .filter(Chunk.text.ilike(f"%{topic_name}%"))
            .limit(10)
            .all()
        )

        if not chunks:
            # Fallback to general notebook search chunks
            chunks = (
                db.query(Chunk)
                .join(Source)
                .filter(Source.notebook_id == notebook_id)
                .limit(10)
                .all()
            )

        if not chunks:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"There isn't enough study material available for the topic '{topic_name}'."
            )

        context = "\n\n".join([c.text for c in chunks])
        citations_list = list(set([build_chunk_citation(c) for c in chunks]))
        citations_enum = ", ".join([f"'{c}'" for c in citations_list])

        llm = LLMProviderFactory.get_provider()
        
        lang_instruction = ""
        if language == "hi":
            lang_instruction = (
                "\nIMPORTANT: Output questions, options, correct answers, and explanations entirely in HINDI (हिन्दी). "
                "Technical terms (e.g. Virtualization, PaaS, IaaS) may remain in English where standard academically. Do NOT translate JSON keys."
            )
        elif language == "mr":
            lang_instruction = (
                "\nIMPORTANT: Output questions, options, correct answers, and explanations entirely in MARATHI (मराठी). "
                "Technical terms (e.g. Virtualization, PaaS, IaaS) may remain in English where standard academically. Do NOT translate JSON keys."
            )

        sys_instruction = (
            "You are an academic test designer. Create multiple choice questions (MCQs) based strictly "
            "on the provided context content. Every question must be fully answerable from the text. "
            "Do not invent facts. Return JSON only."
            f"{lang_instruction}"
        )

        prompt = (
            f"Generate exactly {count} multiple choice questions of '{difficulty}' difficulty level specifically focused on '{topic_name}'.\n\n"
            f"CONTEXT:\n{context}\n\n"
            f"Citations available: {citations_enum}. Assign the exact matching citation string for each question from this list.\n\n"
            f"Output ONLY valid JSON matching this schema:\n"
            "{\n"
            "  \"title\": \"Quiz title\",\n"
            "  \"questions\": [\n"
            "    {\n"
            "      \"question\": \"Question text\",\n"
            "      \"options\": [\"Option A\", \"Option B\", \"Option C\", \"Option D\"],\n"
            "      \"correct_answer\": \"Option C\",\n"
            "      \"explanation\": \"Detailed explanation grounding correct answer in source material\",\n"
            "      \"citation\": \"One citation string matching the reference list\",\n"
            "      \"topic\": \"" + topic_name + "\"\n"
            "    }\n"
            "  ]\n"
            "}"
        )

        res = await llm.generate_response(prompt, sys_instruction)
        from app.services.note_generation import clean_json_response
        cleaned = clean_json_response(res)
        parsed = json.loads(cleaned)
        validated = QuizToolSchema(**parsed)
        return [q.model_dump() for q in validated.questions]
