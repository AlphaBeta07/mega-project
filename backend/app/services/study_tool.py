import os
import json
import asyncio
from typing import List, Dict, Any, Tuple, Optional
from sqlalchemy.orm import Session
from fastapi import HTTPException, status

from app.core.config import settings
from app.models.source import Source
from app.models.chunk import Chunk
from app.models.lecture import Lecture, Transcript
from app.models.pyq import PYQ, Question
from app.models.chat import ChatMessage
from app.services.ai_provider import LLMProviderFactory
from app.services.notebook import NotebookService
from app.services.note_generation import clean_json_response

from app.schemas.study_tool import (
    SummaryToolSchema,
    ExplainSimplyToolSchema,
    ExplainExampleToolSchema,
    QuizToolSchema,
    FlashcardToolSchema,
    ExamAnswerToolSchema,
    ImportantQuestionsToolSchema,
    StudyGuideToolSchema,
    AudioOverviewToolSchema,
    SlideDeckToolSchema,
    VideoOverviewToolSchema,
    MindMapToolSchema,
    ReportsToolSchema,
    InfographicToolSchema,
    DataTableToolSchema
)

def format_seconds(secs: float) -> str:
    """
    Formats seconds into MM:SS format.
    """
    m = int(secs // 60)
    s = int(secs % 60)
    return f"{m:02d}:{s:02d}"


def build_chunk_citation(chunk: Chunk) -> str:
    """
    Builds citation text mapping to page numbers or audio timestamps.
    """
    if not chunk or not chunk.source:
        return "Unknown Reference"
    
    src = chunk.source
    src_name = src.name
    
    if src.source_type == "TRANSCRIPT" and chunk.location_metadata:
        meta = chunk.location_metadata
        start = meta.get("start_time")
        end = meta.get("end_time")
        if start is not None and end is not None:
            return f"{src_name} — {format_seconds(start)}–{format_seconds(end)}"
            
    if chunk.page_number:
        return f"{src_name} — Page {chunk.page_number}"
        
    return src_name


class StudyToolsService:
    """
    Service layer providing source-grounded summaries, simplifications,
    quizzes, flashcards, study guides, and important questions.
    """
    @staticmethod
    def resolve_context_chunks(
        db: Session,
        notebook_id: str,
        source_id: Optional[str],
        lecture_id: Optional[str],
        user_id: str
    ) -> List[Chunk]:
        """
        Gathers chunks based on selected source/lecture scope and notebook owner boundaries.
        """
        # Verify notebook access
        NotebookService.get_notebook_by_id(db, notebook_id=notebook_id, user_id=user_id)

        if source_id:
            # Check source exists in notebook
            source = db.query(Source).filter(Source.id == source_id, Source.notebook_id == notebook_id).first()
            if not source:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Specified source material not found in this workspace."
                )
            return db.query(Chunk).filter(Chunk.source_id == source_id).order_by(Chunk.chunk_index).all()

        elif lecture_id:
            lecture = db.query(Lecture).filter(Lecture.id == lecture_id, Lecture.notebook_id == notebook_id).first()
            if not lecture:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Specified lecture audio not found in this workspace."
                )
            transcript = db.query(Transcript).filter(Transcript.lecture_id == lecture_id).first()
            if not transcript or not transcript.source_id:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Lecture transcript is not processed yet."
                )
            return db.query(Chunk).filter(Chunk.source_id == transcript.source_id).order_by(Chunk.chunk_index).all()

        else:
            # Notebook-wide: fetch all chunks from all sources
            sources = db.query(Source).filter(Source.notebook_id == notebook_id).all()
            if not sources:
                return []
            source_ids = [s.id for s in sources]
            return db.query(Chunk).filter(Chunk.source_id.in_(source_ids)).order_by(Chunk.created_at).all()

    @staticmethod
    def get_language_instruction(language: str) -> str:
        lang_names = {
            "hi": "HINDI (हिन्दी)",
            "bn": "BENGALI (বাংলা)",
            "gu": "GUJARATI (ગુજરાતી)",
            "kn": "KANNADA (કನ್ನಡ)",
            "ml": "MALAYALAM (മലയാളം)",
            "mr": "MARATHI (मराठी)",
            "pa": "PUNJABI (ਪੰਜਾਬੀ)",
            "ta": "TAMIL (தமிழ்)",
            "te": "TELUGU (తెలుగు)",
            "en": "ENGLISH"
        }
        name = lang_names.get(language, "ENGLISH")
        if language != "en":
            return (
                f"\nIMPORTANT: Output the human-readable text entirely in {name}. Technical terms "
                "(e.g. Virtualization, Cloud Computing, IaaS, PaaS, SaaS, Docker) may be kept in standard form or transliterated, "
                "but all conversational text, explanations, dialogue script lines, titles, and questions "
                f"MUST be generated in natural {name}. Do NOT translate JSON schema keys."
            )
        return ""

    @classmethod
    async def generate_tool_content(
        cls,
        db: Session,
        notebook_id: str,
        source_id: Optional[str],
        lecture_id: Optional[str],
        tool: str,
        parameters: Optional[Dict[str, Any]],
        user_id: str,
        language: str = "en",
        session_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Dispatches request to appropriate study helper.
        """
        params = parameters or {}
        
        # 1. Retrieve study material context
        chunks = cls.resolve_context_chunks(db, notebook_id, source_id, lecture_id, user_id)

        # Build combined context block
        context_parts = []
        for c in chunks:
            cite_str = build_chunk_citation(c)
            context_parts.append(f"REFERENCE: {cite_str}\nContent: {c.text}\n---")
            
        # If session_id is provided, include the active chat conversation transcript
        if session_id:
            session_msgs = (
                db.query(ChatMessage)
                .filter(ChatMessage.session_id == session_id)
                .order_by(ChatMessage.created_at.asc())
                .all()
            )
            if session_msgs:
                chat_transcript = ["ACTIVE CONVERSATION TRANSCRIPT & DISCUSSION CONTEXT:"]
                for msg in session_msgs:
                    role_name = "STUDENT" if msg.role == "user" else "AI ASSISTANT"
                    chat_transcript.append(f"{role_name}: {msg.content}")
                context_parts.insert(0, "\n".join(chat_transcript) + "\n---")

        full_context = "\n\n".join(context_parts)
        
        # If content size is very small
        if len(full_context.strip()) < 50:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="I couldn't find enough information in your selected sources to generate this."
            )

        # 2. Query PYQ context to prioritize topics if available in notebook
        pyq_questions = (
            db.query(Question)
            .join(PYQ)
            .filter(PYQ.notebook_id == notebook_id)
            .all()
        )
        pyq_context_summary = ""
        if pyq_questions:
            pyq_lines = []
            for pq in pyq_questions:
                pyq_lines.append(f"- Question: {pq.question_text} (Year: {pq.year}, Marks: {pq.marks})")
            pyq_context_summary = "PREVIOUS EXAM QUESTIONS RECORDED:\n" + "\n".join(pyq_lines)

        llm = LLMProviderFactory.get_provider()

        # 3. Handle Study Tool Strategy
        if tool == "summarize":
            return await cls._run_summarize(llm, full_context, params, language)
        elif tool == "explain_simply":
            return await cls._run_explain_simply(llm, full_context, params, language)
        elif tool == "explain_with_example":
            return await cls._run_explain_with_example(llm, full_context, params, language)
        elif tool == "quiz":
            return await cls._run_generate_quiz(llm, full_context, chunks, params, language)
        elif tool == "flashcards":
            return await cls._run_generate_flashcards(llm, full_context, chunks, params, language)
        elif tool == "exam_answer":
            return await cls._run_generate_exam_answer(llm, full_context, params, language)
        elif tool == "study_guide":
            return await cls._run_generate_study_guide(llm, full_context, pyq_context_summary, params, language)
        elif tool == "important_questions":
            return await cls._run_generate_important_questions(llm, full_context, pyq_context_summary, params, language)
        elif tool == "audio_overview":
            return await cls._run_generate_audio_overview(llm, full_context, params, language)
        elif tool == "slide_deck":
            return await cls._run_generate_slide_deck(llm, full_context, params, language)
        elif tool == "video_overview":
            return await cls._run_generate_video_overview(llm, full_context, params, language)
        elif tool == "mind_map":
            return await cls._run_generate_mind_map(llm, full_context, params, language)
        elif tool == "reports":
            return await cls._run_generate_reports(llm, full_context, params, language)
        elif tool == "infographic":
            return await cls._run_generate_infographic(llm, full_context, params, language)
        elif tool == "data_table":
            return await cls._run_generate_data_table(llm, full_context, params, language)
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Study tool '{tool}' is not supported."
            )

    # ================= INDIVIDUAL study helpers prompt managers =================

    @classmethod
    async def _run_summarize(cls, llm, context: str, params: dict, language: str) -> dict:
        sys_instruction = (
            "You are an academic summarization helper. Use ONLY the provided context content. "
            "Do NOT assume external facts. Conform to the requested JSON schema. Output JSON only."
            f"{cls.get_language_instruction(language)}"
        )
        prompt = (
            f"Generate a concise summary from the following content.\n\n"
            f"CONTEXT:\n{context}\n\n"
            f"Output ONLY valid JSON matching this schema:\n"
            "{\n"
            "  \"concise_summary\": \"Concise overview summary paragraph\",\n"
            "  \"important_points\": [\"Bullet point 1\", \"Bullet point 2\"],\n"
            "  \"key_concepts\": [\"Concept A\", \"Concept B\"]\n"
            "}"
        )
        res = await llm.generate_response(prompt, sys_instruction)
        cleaned = clean_json_response(res)
        parsed = json.loads(cleaned)
        validated = SummaryToolSchema(**parsed)
        return validated.dict()

    @classmethod
    async def _run_explain_simply(cls, llm, context: str, params: dict, language: str) -> dict:
        sys_instruction = (
            "You are a tutoring assistant. Explain the following text simply and concisely. "
            "Use simple vocabulary, but do not change the underlying facts or meanings. "
            "Base your explanation strictly on the context. Conform to schema. Output JSON only."
            f"{cls.get_language_instruction(language)}"
        )
        prompt = (
            f"Explain this content simply.\n\n"
            f"CONTEXT:\n{context}\n\n"
            f"Output ONLY valid JSON matching this schema:\n"
            "{\n"
            "  \"explanation\": \"Simple and clear explanation text\"\n"
            "}"
        )
        res = await llm.generate_response(prompt, sys_instruction)
        cleaned = clean_json_response(res)
        parsed = json.loads(cleaned)
        validated = ExplainSimplyToolSchema(**parsed)
        return validated.dict()

    @classmethod
    async def _run_explain_with_example(cls, llm, context: str, params: dict, language: str) -> dict:
        sys_instruction = (
            "You are a tutoring assistant. Explain the concept and provide an example. "
            "If the example is present in the source material, use it and set example_is_source_provided to true. "
            "If not, provide an illustrative example and set it to false. Do not claim illustrative examples are from the source. "
            "Output JSON only."
            f"{cls.get_language_instruction(language)}"
        )
        prompt = (
            f"Explain and provide examples for this content.\n\n"
            f"CONTEXT:\n{context}\n\n"
            f"Output ONLY valid JSON matching this schema:\n"
            "{\n"
            "  \"explanation\": \"Core explanation\",\n"
            "  \"example\": \"Specific example text\",\n"
            "  \"example_is_source_provided\": false\n"
            "}"
        )
        res = await llm.generate_response(prompt, sys_instruction)
        cleaned = clean_json_response(res)
        parsed = json.loads(cleaned)
        validated = ExplainExampleToolSchema(**parsed)
        return validated.dict()

    @classmethod
    async def _run_generate_quiz(cls, llm, context: str, chunks: List[Chunk], params: dict, language: str) -> dict:
        count = min(int(params.get("count", 5)), 10)
        difficulty = params.get("difficulty", "Medium")
        
        # Build reference citations list to feed the LLM
        citations_list = list(set([build_chunk_citation(c) for c in chunks]))
        citations_enum = ", ".join([f"'{c}'" for c in citations_list])

        sys_instruction = (
            "You are an academic test designer. Create multiple choice questions (MCQs) based strictly "
            "on the provided context content. Every question must be fully answerable from the text. "
            "Do not invent facts. Return JSON only."
            f"{cls.get_language_instruction(language)}"
        )
        
        prompt = (
            f"Generate a quiz containing {count} multiple choice questions of '{difficulty}' difficulty level.\n\n"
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
            "      \"topic\": \"Single concept name (e.g. 'Virtualization' or 'Process Scheduling')\"\n"
            "    }\n"
            "  ]\n"
            "}"
        )
        res = await llm.generate_response(prompt, sys_instruction)
        cleaned = clean_json_response(res)
        parsed = json.loads(cleaned)
        validated = QuizToolSchema(**parsed)
        return validated.dict()

    @classmethod
    async def _run_generate_flashcards(cls, llm, context: str, chunks: List[Chunk], params: dict, language: str) -> dict:
        count = min(int(params.get("count", 8)), 12)
        citations_list = list(set([build_chunk_citation(c) for c in chunks]))
        citations_enum = ", ".join([f"'{c}'" for c in citations_list])

        sys_instruction = (
            "You are an academic study assistant. Create exam revision flashcards from the text. "
            "Keep the front as a short question or concept definition prompt, and the back as the detailed answer. "
            "Use only the references. Output JSON only."
            f"{cls.get_language_instruction(language)}"
        )
        prompt = (
            f"Generate {count} flashcards from this content.\n\n"
            f"CONTEXT:\n{context}\n\n"
            f"Citations available: {citations_enum}. Assign the exact matching citation string for each card.\n\n"
            f"Output ONLY valid JSON matching this schema:\n"
            "{\n"
            "  \"cards\": [\n"
            "    {\n"
            "      \"front\": \"Question or Concept name\",\n"
            "      \"back\": \"Answer or explanation text\",\n"
            "      \"citation\": \"One citation string from the reference list\"\n"
            "    }\n"
            "  ]\n"
            "}"
        )
        res = await llm.generate_response(prompt, sys_instruction)
        cleaned = clean_json_response(res)
        parsed = json.loads(cleaned)
        validated = FlashcardToolSchema(**parsed)
        return validated.dict()

    @classmethod
    async def _run_generate_exam_answer(cls, llm, context: str, params: dict, language: str) -> dict:
        user_question = params.get("user_instruction", "Explain the core concepts in the text.")
        
        sys_instruction = (
            "You are an exam evaluator and study guide writer. Write a detailed exam-style answer "
            "to the user's question, grounded strictly in the provided context content. "
            "If the context does not contain enough information, explain that limitations prevent full answer creation. "
            "Output JSON only."
            f"{cls.get_language_instruction(language)}"
        )
        prompt = (
            f"User Question: '{user_question}'\n\n"
            f"CONTEXT:\n{context}\n\n"
            f"Provide a structured response strictly matching this JSON schema:\n"
            "{\n"
            "  \"introduction\": \"Introductory paragraph\",\n"
            "  \"definition\": \"Formal definitions paragraph\",\n"
            "  \"main_explanation\": \"Extended core explanations body\",\n"
            "  \"important_points\": [\"Point 1\", \"Point 2\"],\n"
            "  \"example\": \"Example illustration if found in text, else blank\",\n"
            "  \"conclusion\": \"Concluding paragraph\"\n"
            "}"
        )
        res = await llm.generate_response(prompt, sys_instruction)
        cleaned = clean_json_response(res)
        parsed = json.loads(cleaned)
        validated = ExamAnswerToolSchema(**parsed)
        return validated.dict()

    @classmethod
    async def _run_generate_study_guide(cls, llm, context: str, pyq_context: str, params: dict, language: str) -> dict:
        sys_instruction = (
            "You are a study guide compiler. Organize the context material into topics. "
            "If previous exam question data is provided, identify which topics are HIGH importance (asked in past papers) "
            "vs MEDIUM/LOW. Assign suggested study orders. Return JSON only."
            f"{cls.get_language_instruction(language)}"
        )
        prompt = (
            f"Generate a study guide organizing the text concepts.\n\n"
            f"CONTEXT:\n{context}\n\n"
            f"{pyq_context}\n\n"
            f"Output ONLY valid JSON matching this schema:\n"
            "{\n"
            "  \"suggested_study_order\": [\"Topic Name A\", \"Topic Name B\"],\n"
            "  \"topics\": [\n"
            "    {\n"
            "      \"topic_name\": \"Topic name\",\n"
            "      \"importance_level\": \"HIGH\",\n"
            "      \"core_concepts\": [\"Concept description A\", \"Concept description B\"],\n"
            "      \"revision_points\": [\"Revision point A\", \"Revision point B\"]\n"
            "    }\n"
            "  ]\n"
            "}"
        )
        res = await llm.generate_response(prompt, sys_instruction)
        cleaned = clean_json_response(res)
        parsed = json.loads(cleaned)
        validated = StudyGuideToolSchema(**parsed)
        return validated.dict()

    @classmethod
    async def _run_generate_important_questions(cls, llm, context: str, pyq_context: str, params: dict, language: str) -> dict:
        sys_instruction = (
            "You are an exam reviewer. Formulate important questions from the text. "
            "If previous exam question records are present, flag matching questions as is_pyq_repeated=true "
            "and list their frequency and years. For other questions generated from notes, flag them as false. "
            "Return JSON only."
            f"{cls.get_language_instruction(language)}"
        )
        prompt = (
            f"Formulate important study questions from the text.\n\n"
            f"CONTEXT:\n{context}\n\n"
            f"{pyq_context}\n\n"
            f"Output ONLY valid JSON matching this schema:\n"
            "{\n"
            "  \"important_questions\": [\n"
            "    {\n"
            "      \"question\": \"Question text\",\n"
            "      \"is_pyq_repeated\": true,\n"
            "      \"pyq_frequency\": 3,\n"
            "      \"pyq_years\": [2024, 2023],\n"
            "      \"expected_concept_marks\": 10\n"
            "    }\n"
            "  ]\n"
            "}"
        )
        res = await llm.generate_response(prompt, sys_instruction)
        cleaned = clean_json_response(res)
        parsed = json.loads(cleaned)
        validated = ImportantQuestionsToolSchema(**parsed)
        return validated.dict()

    @classmethod
    async def _run_generate_audio_overview(cls, llm, context: str, params: dict, language: str) -> dict:
        sys_instruction = (
            "You are a podcast producer and academic host team (Host A and Host B). "
            "Generate an engaging, natural two-person Audio Overview conversation discussing the context material. "
            "Output JSON strictly matching the schema."
            f"{cls.get_language_instruction(language)}"
        )
        prompt = (
            f"Generate an Audio Overview podcast conversation discussing this content in depth.\n\n"
            f"CONTEXT:\n{context}\n\n"
            f"Output ONLY valid JSON matching this schema:\n"
            "{\n"
            "  \"title\": \"Audio Overview Title\",\n"
            "  \"summary\": \"Brief 2-sentence podcast summary\",\n"
            "  \"language_code\": \"" + language + "\",\n"
            "  \"language_native\": \"Native Language Name\",\n"
            "  \"speakers\": [\n"
            "    {\"name\": \"Host A\", \"role\": \"Lead Explainer\"},\n"
            "    {\"name\": \"Host B\", \"role\": \"Curious Co-Host\"}\n"
            "  ],\n"
            "  \"dialogue\": [\n"
            "    {\"speaker\": \"Host A\", \"text\": \"Welcome to our study overview! Today we are diving into...\", \"timestamp\": \"00:05\"},\n"
            "    {\"speaker\": \"Host B\", \"text\": \"That's fascinating! So how does that relate to...\", \"timestamp\": \"00:15\"}\n"
            "  ],\n"
            "  \"full_audio_script\": \"Complete continuous spoken text combining all speaker dialogue lines for text-to-speech audio synthesis.\"\n"
            "}"
        )
        res = await llm.generate_response(prompt, sys_instruction)
        cleaned = clean_json_response(res)
        parsed = json.loads(cleaned)
        validated = AudioOverviewToolSchema(**parsed)
        return validated.dict()

    @classmethod
    async def _run_generate_slide_deck(cls, llm, context: str, params: dict, language: str) -> dict:
        sys_instruction = (
            "You are a presentation designer. Create a multi-slide deck breakdown from the context. "
            "Output JSON strictly matching the schema."
            f"{cls.get_language_instruction(language)}"
        )
        prompt = (
            f"Generate a slide deck (5-8 slides) summarizing key points.\n\n"
            f"CONTEXT:\n{context}\n\n"
            f"Output ONLY valid JSON matching this schema:\n"
            "{\n"
            "  \"title\": \"Slide Deck Title\",\n"
            "  \"slides\": [\n"
            "    {\n"
            "      \"slide_number\": 1,\n"
            "      \"title\": \"Slide Title\",\n"
            "      \"bullet_points\": [\"Point 1\", \"Point 2\", \"Point 3\"],\n"
            "      \"speaker_notes\": \"Detailed speaker explanation notes for this slide.\"\n"
            "    }\n"
            "  ]\n"
            "}"
        )
        res = await llm.generate_response(prompt, sys_instruction)
        cleaned = clean_json_response(res)
        parsed = json.loads(cleaned)
        validated = SlideDeckToolSchema(**parsed)
        return validated.dict()

    @classmethod
    async def _run_generate_video_overview(cls, llm, context: str, params: dict, language: str) -> dict:
        sys_instruction = (
            "You are a video script director. Create a video storyboard and narration script from the context. "
            "Output JSON strictly matching the schema."
            f"{cls.get_language_instruction(language)}"
        )
        prompt = (
            f"Generate a video overview script with visual scene cues.\n\n"
            f"CONTEXT:\n{context}\n\n"
            f"Output ONLY valid JSON matching this schema:\n"
            "{\n"
            "  \"title\": \"Video Overview Title\",\n"
            "  \"summary\": \"Video narrative summary\",\n"
            "  \"scenes\": [\n"
            "    {\n"
            "      \"scene_number\": 1,\n"
            "      \"title\": \"Scene Title\",\n"
            "      \"visual_description\": \"Detailed visual graphics and animation cues\",\n"
            "      \"narration_script\": \"Voiceover narration script line for this scene\",\n"
            "      \"duration_sec\": 15\n"
            "    }\n"
            "  ]\n"
            "}"
        )
        res = await llm.generate_response(prompt, sys_instruction)
        cleaned = clean_json_response(res)
        parsed = json.loads(cleaned)
        validated = VideoOverviewToolSchema(**parsed)
        return validated.dict()

    @classmethod
    async def _run_generate_mind_map(cls, llm, context: str, params: dict, language: str) -> dict:
        sys_instruction = (
            "You are a concept mapping specialist. Build a hierarchical mind map network of concepts from the context. "
            "Output JSON strictly matching the schema."
            f"{cls.get_language_instruction(language)}"
        )
        prompt = (
            f"Generate a Mind Map concept structure.\n\n"
            f"CONTEXT:\n{context}\n\n"
            f"Output ONLY valid JSON matching this schema:\n"
            "{\n"
            "  \"root_topic\": \"Central Main Topic Name\",\n"
            "  \"nodes\": [\n"
            "    {\"id\": \"root\", \"label\": \"Central Topic\", \"parent_id\": null, \"description\": \"Main subject overview\"},\n"
            "    {\"id\": \"node_1\", \"label\": \"Branch Concept 1\", \"parent_id\": \"root\", \"description\": \"Sub-concept details\"},\n"
            "    {\"id\": \"node_2\", \"label\": \"Sub-item 1.1\", \"parent_id\": \"node_1\", \"description\": \"Specific aspect\"}\n"
            "  ]\n"
            "}"
        )
        res = await llm.generate_response(prompt, sys_instruction)
        cleaned = clean_json_response(res)
        parsed = json.loads(cleaned)
        validated = MindMapToolSchema(**parsed)
        return validated.dict()

    @classmethod
    async def _run_generate_reports(cls, llm, context: str, params: dict, language: str) -> dict:
        sys_instruction = (
            "You are an academic research analyst. Write a comprehensive study report with structured sections. "
            "Output JSON strictly matching the schema."
            f"{cls.get_language_instruction(language)}"
        )
        prompt = (
            f"Generate an academic report based on the study context.\n\n"
            f"CONTEXT:\n{context}\n\n"
            f"Output ONLY valid JSON matching this schema:\n"
            "{\n"
            "  \"title\": \"Report Title\",\n"
            "  \"executive_summary\": \"High-level executive overview paragraph\",\n"
            "  \"sections\": [\n"
            "    {\n"
            "      \"section_title\": \"Section Heading\",\n"
            "      \"content\": \"Detailed paragraph explaining concepts in depth\",\n"
            "      \"key_takeaways\": [\"Takeaway 1\", \"Takeaway 2\"]\n"
            "    }\n"
            "  ],\n"
            "  \"conclusion\": \"Concluding synthesis summary\"\n"
            "}"
        )
        res = await llm.generate_response(prompt, sys_instruction)
        cleaned = clean_json_response(res)
        parsed = json.loads(cleaned)
        validated = ReportsToolSchema(**parsed)
        return validated.dict()

    @classmethod
    async def _run_generate_infographic(cls, llm, context: str, params: dict, language: str) -> dict:
        sys_instruction = (
            "You are an infographic content designer. Extract key statistics, step timeline, and takeaways. "
            "Output JSON strictly matching the schema."
            f"{cls.get_language_instruction(language)}"
        )
        prompt = (
            f"Generate Infographic content breakdown from this context.\n\n"
            f"CONTEXT:\n{context}\n\n"
            f"Output ONLY valid JSON matching this schema:\n"
            "{\n"
            "  \"title\": \"Infographic Title\",\n"
            "  \"main_stats\": [\n"
            "    {\"metric\": \"99.9%\", \"value\": \"High Availability\", \"label\": \"System SLA guarantee\"},\n"
            "    {\"metric\": \"3 Tiers\", \"value\": \"Architecture\", \"label\": \"IaaS, PaaS, SaaS layers\"}\n"
            "  ],\n"
            "  \"timeline_steps\": [\n"
            "    {\"step_number\": 1, \"title\": \"Step Title\", \"description\": \"Operational description\"}\n"
            "  ],\n"
            "  \"key_takeaways\": [\"Key visual point 1\", \"Key visual point 2\"]\n"
            "}"
        )
        res = await llm.generate_response(prompt, sys_instruction)
        cleaned = clean_json_response(res)
        parsed = json.loads(cleaned)
        validated = InfographicToolSchema(**parsed)
        return validated.dict()

    @classmethod
    async def _run_generate_data_table(cls, llm, context: str, params: dict, language: str) -> dict:
        sys_instruction = (
            "You are a data analyst. Organize comparisons, features, types, or categories into a clean structured table. "
            "Output JSON strictly matching the schema."
            f"{cls.get_language_instruction(language)}"
        )
        prompt = (
            f"Generate a Data Table comparison dataset from this context.\n\n"
            f"CONTEXT:\n{context}\n\n"
            f"Output ONLY valid JSON matching this schema:\n"
            "{\n"
            "  \"title\": \"Comparative Data Table\",\n"
            "  \"columns\": [\"Category / Feature\", \"Description / Type\", \"Key Metric / Advantage\", \"Use Case\"],\n"
            "  \"rows\": [\n"
            "    [\"Row Item 1\", \"Details col 2\", \"Details col 3\", \"Details col 4\"],\n"
            "    [\"Row Item 2\", \"Details col 2\", \"Details col 3\", \"Details col 4\"]\n"
            "  ],\n"
            "  \"summary_insight\": \"Analytical summary insight derived from this table comparison.\"\n"
            "}"
        )
        res = await llm.generate_response(prompt, sys_instruction)
        cleaned = clean_json_response(res)
        parsed = json.loads(cleaned)
        validated = DataTableToolSchema(**parsed)
        return validated.dict()

