from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

class StudyToolRequest(BaseModel):
    notebook_id: str
    source_id: Optional[str] = None
    lecture_id: Optional[str] = None
    session_id: Optional[str] = None
    tool: str # summarize, explain_simply, explain_with_example, quiz, flashcards, exam_answer, study_guide, important_questions, audio_overview, slide_deck, video_overview, mind_map, reports, infographic, data_table
    parameters: Optional[Dict[str, Any]] = None
    language: Optional[str] = "en"


class SummaryToolSchema(BaseModel):
    concise_summary: str
    important_points: List[str]
    key_concepts: List[str]


class ExplainSimplyToolSchema(BaseModel):
    explanation: str


class ExplainExampleToolSchema(BaseModel):
    explanation: str
    example: str
    example_is_source_provided: bool


class QuizQuestion(BaseModel):
    question: str
    options: List[str]
    correct_answer: str
    explanation: str
    citation: str
    topic: Optional[str] = None


class QuizToolSchema(BaseModel):
    title: str
    questions: List[QuizQuestion]


class Flashcard(BaseModel):
    front: str
    back: str
    citation: str


class FlashcardToolSchema(BaseModel):
    cards: List[Flashcard]


class ExamAnswerToolSchema(BaseModel):
    introduction: str
    definition: str
    main_explanation: str
    important_points: List[str]
    example: str
    conclusion: str


class ImportantQuestionItem(BaseModel):
    question: str
    is_pyq_repeated: bool
    pyq_frequency: int = 0
    pyq_years: List[int] = []
    expected_concept_marks: int = 5


class ImportantQuestionsToolSchema(BaseModel):
    important_questions: List[ImportantQuestionItem]


class StudyGuideTopic(BaseModel):
    topic_name: str
    importance_level: str # HIGH, MEDIUM, LOW
    core_concepts: List[str]
    revision_points: List[str]


class StudyGuideToolSchema(BaseModel):
    suggested_study_order: List[str]
    topics: List[StudyGuideTopic]


class AudioOverviewSpeaker(BaseModel):
    name: str
    role: str


class AudioOverviewDialogue(BaseModel):
    speaker: str
    text: str
    timestamp: str


class AudioOverviewToolSchema(BaseModel):
    title: str
    summary: str
    language_code: str
    language_native: str
    speakers: List[AudioOverviewSpeaker]
    dialogue: List[AudioOverviewDialogue]
    full_audio_script: str


class SlideItem(BaseModel):
    slide_number: int
    title: str
    bullet_points: List[str]
    speaker_notes: str


class SlideDeckToolSchema(BaseModel):
    title: str
    slides: List[SlideItem]


class VideoSceneItem(BaseModel):
    scene_number: int
    title: str
    visual_description: str
    narration_script: str
    duration_sec: int = 15


class VideoOverviewToolSchema(BaseModel):
    title: str
    summary: str
    scenes: List[VideoSceneItem]


class MindMapNodeItem(BaseModel):
    id: str
    label: str
    parent_id: Optional[str] = None
    description: Optional[str] = ""


class MindMapToolSchema(BaseModel):
    root_topic: str
    nodes: List[MindMapNodeItem]


class ReportSectionItem(BaseModel):
    section_title: str
    content: str
    key_takeaways: List[str]


class ReportsToolSchema(BaseModel):
    title: str
    executive_summary: str
    sections: List[ReportSectionItem]
    conclusion: str


class InfographicStat(BaseModel):
    metric: str
    value: str
    label: str


class InfographicStep(BaseModel):
    step_number: int
    title: str
    description: str


class InfographicToolSchema(BaseModel):
    title: str
    main_stats: List[InfographicStat]
    timeline_steps: List[InfographicStep]
    key_takeaways: List[str]


class DataTableToolSchema(BaseModel):
    title: str
    columns: List[str]
    rows: List[List[str]]
    summary_insight: str

