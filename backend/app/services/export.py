import os
import io
import re
from typing import Dict, Any, List, Optional
from sqlalchemy.orm import Session
from fastapi import HTTPException, status

from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors

from app.models.note import Note
from app.models.learning import QuizAttempt
from app.services.pyq import PYQService
from app.services.notebook import NotebookService

# Initialize Font registration
FONT_NAME = "Devanagari"
FONT_PATH = os.path.join(os.path.dirname(__file__), "..", "assets", "fonts", "NotoSansDevanagari-Regular.ttf")

if os.path.exists(FONT_PATH):
    try:
        pdfmetrics.registerFont(TTFont(FONT_NAME, FONT_PATH))
    except Exception as e:
        print(f"Failed to register NotoSansDevanagari font: {e}")
        FONT_NAME = "Helvetica"
else:
    FONT_NAME = "Helvetica"

class ExportService:
    @staticmethod
    def get_pdf_styles() -> Dict[str, ParagraphStyle]:
        styles = getSampleStyleSheet()
        
        title_style = ParagraphStyle(
            name="AcademicTitle",
            fontName=FONT_NAME,
            fontSize=22,
            leading=28,
            textColor=colors.HexColor("#1A202C"),
            alignment=1, # Center
            spaceAfter=15
        )
        subtitle_style = ParagraphStyle(
            name="AcademicSubtitle",
            fontName=FONT_NAME,
            fontSize=10,
            leading=14,
            textColor=colors.HexColor("#718096"),
            alignment=1, # Center
            spaceAfter=30
        )
        h1_style = ParagraphStyle(
            name="AcademicH1",
            fontName=FONT_NAME,
            fontSize=16,
            leading=22,
            textColor=colors.HexColor("#2B6CB0"),
            spaceBefore=15,
            spaceAfter=8,
            keepWithNext=True
        )
        h2_style = ParagraphStyle(
            name="AcademicH2",
            fontName=FONT_NAME,
            fontSize=12,
            leading=16,
            textColor=colors.HexColor("#2D3748"),
            spaceBefore=10,
            spaceAfter=5,
            keepWithNext=True
        )
        body_style = ParagraphStyle(
            name="AcademicBody",
            fontName=FONT_NAME,
            fontSize=10,
            leading=15,
            textColor=colors.HexColor("#2D3748"),
            spaceAfter=8
        )
        bullet_style = ParagraphStyle(
            name="AcademicBullet",
            fontName=FONT_NAME,
            fontSize=10,
            leading=15,
            textColor=colors.HexColor("#2D3748"),
            leftIndent=15,
            firstLineIndent=-10,
            spaceAfter=4
        )
        citation_style = ParagraphStyle(
            name="AcademicCitation",
            fontName=FONT_NAME,
            fontSize=9,
            leading=12,
            textColor=colors.HexColor("#4A5568"),
            leftIndent=20,
            spaceAfter=6
        )
        
        return {
            "title": title_style,
            "subtitle": subtitle_style,
            "h1": h1_style,
            "h2": h2_style,
            "body": body_style,
            "bullet": bullet_style,
            "citation": citation_style
        }

    @classmethod
    def export_notes(cls, db: Session, note_id: Optional[str], format_type: str, user_id: str, content_json: Optional[Dict[str, Any]] = None) -> io.BytesIO:
        note_data = None
        note_title = "Smart Notes"
        
        if content_json:
            note_data = content_json
            note_title = note_data.get("title", "Smart Notes")
        elif note_id:
            note = db.query(Note).filter(Note.id == note_id).first()
            if not note:
                raise HTTPException(status_code=404, detail="Smart Notes not found.")
            NotebookService.get_notebook_by_id(db, notebook_id=note.notebook_id, user_id=user_id)
            note_data = note.structured_content
            note_title = note.title
        else:
            raise HTTPException(status_code=400, detail="Missing resource parameters.")

        if format_type.upper() == "PDF":
            return cls._build_notes_pdf(note_title, note_data)
        elif format_type.upper() == "MD":
            return cls._build_notes_markdown(note_title, note_data)
        elif format_type.upper() == "TXT":
            return cls._build_notes_text(note_title, note_data)
        else:
            raise HTTPException(status_code=400, detail="Unsupported format for notes.")

    @classmethod
    def _build_notes_pdf(cls, title: str, data: Dict[str, Any]) -> io.BytesIO:
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=letter, rightMargin=54, leftMargin=54, topMargin=54, bottomMargin=54)
        
        styles = cls.get_pdf_styles()
        story = []
        
        story.append(Paragraph("STUDYSNAP AI", styles["subtitle"]))
        story.append(Paragraph(title, styles["title"]))
        story.append(Spacer(1, 10))
        
        if "summary" in data:
            story.append(Paragraph("Summary", styles["h1"]))
            story.append(Paragraph(data["summary"], styles["body"]))
            story.append(Spacer(1, 10))
            
        if "topics" in data and data["topics"]:
            story.append(Paragraph("Topics", styles["h1"]))
            for topic in data["topics"]:
                t_title = topic.get("title", "")
                t_exp = topic.get("explanation", "")
                story.append(Paragraph(t_title, styles["h2"]))
                story.append(Paragraph(t_exp, styles["body"]))
                
                if topic.get("important_points"):
                    story.append(Paragraph("<b>Key Points:</b>", styles["body"]))
                    for pt in topic["important_points"]:
                        story.append(Paragraph(f"• {pt}", styles["bullet"]))
                        
                if topic.get("examples"):
                    story.append(Paragraph("<b>Examples:</b>", styles["body"]))
                    for ex in topic["examples"]:
                        story.append(Paragraph(f"• {ex}", styles["bullet"]))
                story.append(Spacer(1, 10))
                
        if data.get("key_terms"):
            story.append(Paragraph("Key Terms", styles["h1"]))
            for term in data["key_terms"]:
                story.append(Paragraph(f"• {term}", styles["bullet"]))
            story.append(Spacer(1, 10))
            
        if data.get("important_concepts"):
            story.append(Paragraph("Important Concepts", styles["h1"]))
            for concept in data["important_concepts"]:
                story.append(Paragraph(f"• {concept}", styles["bullet"]))
            story.append(Spacer(1, 10))
            
        if data.get("exam_points"):
            story.append(Paragraph("Exam-Oriented Points", styles["h1"]))
            for pt in data["exam_points"]:
                story.append(Paragraph(f"• {pt}", styles["bullet"]))
            story.append(Spacer(1, 10))
            
        if data.get("quick_revision"):
            story.append(Paragraph("Quick Revision", styles["h1"]))
            for pt in data["quick_revision"]:
                story.append(Paragraph(f"• {pt}", styles["bullet"]))
                
        doc.build(story)
        buffer.seek(0)
        return buffer

    @classmethod
    def _build_notes_markdown(cls, title: str, data: Dict[str, Any]) -> io.BytesIO:
        md = []
        md.append(f"# {title}\n")
        
        if "summary" in data:
            md.append("## Summary\n")
            md.append(f"{data['summary']}\n")
            
        if "topics" in data and data["topics"]:
            md.append("## Topics\n")
            for topic in data["topics"]:
                md.append(f"### {topic.get('title', '')}\n")
                md.append(f"{topic.get('explanation', '')}\n")
                if topic.get("important_points"):
                    md.append("**Key Points:**\n")
                    for pt in topic["important_points"]:
                        md.append(f"- {pt}")
                    md.append("")
                if topic.get("examples"):
                    md.append("**Examples:**\n")
                    for ex in topic["examples"]:
                        md.append(f"- {ex}")
                    md.append("")
                    
        if data.get("key_terms"):
            md.append("## Key Terms\n")
            for term in data["key_terms"]:
                md.append(f"- {term}")
            md.append("")
            
        if data.get("important_concepts"):
            md.append("## Important Concepts\n")
            for concept in data["important_concepts"]:
                md.append(f"- {concept}")
            md.append("")
            
        if data.get("exam_points"):
            md.append("## Exam-Oriented Points\n")
            for pt in data["exam_points"]:
                md.append(f"- {pt}")
            md.append("")
            
        if data.get("quick_revision"):
            md.append("## Quick Revision\n")
            for pt in data["quick_revision"]:
                md.append(f"- {pt}")
            md.append("")
            
        buffer = io.BytesIO()
        buffer.write("\n".join(md).encode("utf-8"))
        buffer.seek(0)
        return buffer

    @classmethod
    def _build_notes_text(cls, title: str, data: Dict[str, Any]) -> io.BytesIO:
        txt = []
        txt.append(f"{title.upper()}\n{'=' * len(title)}\n")
        
        if "summary" in data:
            txt.append("SUMMARY")
            txt.append("-" * 7)
            txt.append(f"{data['summary']}\n")
            
        if "topics" in data and data["topics"]:
            txt.append("TOPICS")
            txt.append("-" * 6)
            for topic in data["topics"]:
                txt.append(f"* {topic.get('title', '')}")
                txt.append(f"  Explanation: {topic.get('explanation', '')}")
                if topic.get("important_points"):
                    txt.append("  Key Points:")
                    for pt in topic["important_points"]:
                        txt.append(f"    - {pt}")
                if topic.get("examples"):
                    txt.append("  Examples:")
                    for ex in topic["examples"]:
                        txt.append(f"    - {ex}")
                txt.append("")
                
        if data.get("key_terms"):
            txt.append("KEY TERMS")
            txt.append("-" * 9)
            for term in data["key_terms"]:
                txt.append(f"* {term}")
            txt.append("")
            
        if data.get("important_concepts"):
            txt.append("IMPORTANT CONCEPTS")
            txt.append("-" * 18)
            for concept in data["important_concepts"]:
                txt.append(f"* {concept}")
            txt.append("")
            
        if data.get("exam_points"):
            txt.append("EXAM-ORIENTED POINTS")
            txt.append("-" * 20)
            for pt in data["exam_points"]:
                txt.append(f"* {pt}")
            txt.append("")
            
        if data.get("quick_revision"):
            txt.append("QUICK REVISION")
            txt.append("-" * 14)
            for pt in data["quick_revision"]:
                txt.append(f"* {pt}")
            txt.append("")
            
        buffer = io.BytesIO()
        buffer.write("\n".join(txt).encode("utf-8"))
        buffer.seek(0)
        return buffer

    @classmethod
    def export_study_guide(cls, db: Session, user_id: str, content_json: Optional[Dict[str, Any]] = None) -> io.BytesIO:
        if not content_json:
            raise HTTPException(status_code=400, detail="Study guide content must be generated before export.")

        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=letter, rightMargin=54, leftMargin=54, topMargin=54, bottomMargin=54)
        
        styles = cls.get_pdf_styles()
        story = []
        
        story.append(Paragraph("STUDYSNAP AI", styles["subtitle"]))
        story.append(Paragraph("Personalized Study Guide", styles["title"]))
        story.append(Spacer(1, 10))
        
        order = content_json.get("suggested_study_order", [])
        if order:
            story.append(Paragraph("Suggested Study Priority Order", styles["h1"]))
            order_text = " ➔ ".join(order)
            story.append(Paragraph(order_text, styles["body"]))
            story.append(Spacer(1, 15))
            
        topics = content_json.get("topics", [])
        if topics:
            story.append(Paragraph("Topic Checklists", styles["h1"]))
            for t in topics:
                name = t.get("topic_name", "")
                imp = t.get("importance_level", "MEDIUM")
                story.append(Paragraph(f"{name} (Priority: <b>{imp}</b>)", styles["h2"]))
                
                concepts = t.get("core_concepts", [])
                if concepts:
                    story.append(Paragraph("<b>Core Concepts:</b>", styles["body"]))
                    for c in concepts:
                        story.append(Paragraph(f"• {c}", styles["bullet"]))
                        
                rev = t.get("revision_points", [])
                if rev:
                    story.append(Paragraph("<b>Revision Action Points:</b>", styles["body"]))
                    for r in rev:
                        story.append(Paragraph(f"• {r}", styles["bullet"]))
                story.append(Spacer(1, 10))
                
        doc.build(story)
        buffer.seek(0)
        return buffer

    @classmethod
    def export_quiz(cls, db: Session, resource_id: Optional[str], include_answers: bool, user_id: str, content_json: Optional[Dict[str, Any]] = None) -> io.BytesIO:
        quiz_data = None
        quiz_title = "Practice Quiz"
        
        if content_json:
            quiz_data = content_json
            quiz_title = quiz_data.get("title", "Practice Quiz")
        elif resource_id:
            attempt = db.query(QuizAttempt).filter(QuizAttempt.id == resource_id).first()
            if not attempt:
                raise HTTPException(status_code=404, detail="Quiz Attempt not found.")
            NotebookService.get_notebook_by_id(db, notebook_id=attempt.notebook_id, user_id=user_id)
            
            questions = []
            for ans in attempt.answers:
                options = [ans.correct_answer]
                if ans.selected_answer and ans.selected_answer != ans.correct_answer:
                    options.append(ans.selected_answer)
                placeholders = ["Alternative A", "Alternative B", "Alternative C", "Alternative D"]
                for ph in placeholders:
                    if len(options) >= 4:
                        break
                    if ph not in options:
                        options.append(ph)
                
                questions.append({
                    "question": ans.question_text,
                    "options": options,
                    "correct_answer": ans.correct_answer,
                    "explanation": f"This is an answer key reference for topic: {ans.topic_name or 'General'}.",
                    "citation": "Quiz reference review paper"
                })
            quiz_data = {
                "title": f"Quiz Review - {attempt.quiz_mode or 'Adaptive'}",
                "questions": questions
            }
            quiz_title = quiz_data["title"]
        else:
            raise HTTPException(status_code=400, detail="Missing resource parameters.")

        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=letter, rightMargin=54, leftMargin=54, topMargin=54, bottomMargin=54)
        
        styles = cls.get_pdf_styles()
        story = []
        
        story.append(Paragraph("STUDYSNAP AI", styles["subtitle"]))
        
        if include_answers:
            story.append(Paragraph(f"{quiz_title} — Answer Key", styles["title"]))
            story.append(Spacer(1, 10))
            
            for idx, q in enumerate(quiz_data.get("questions", [])):
                q_text = q.get("question", "")
                correct = q.get("correct_answer", "")
                exp = q.get("explanation", "")
                cite = q.get("citation", "")
                
                story.append(Paragraph(f"<b>Question {idx + 1}:</b> {q_text}", styles["h2"]))
                story.append(Paragraph(f"<b>Correct Answer:</b> {correct}", styles["body"]))
                story.append(Paragraph(f"<b>Explanation:</b> {exp}", styles["body"]))
                if cite:
                    story.append(Paragraph(f"<b>Source:</b> {cite}", styles["citation"]))
                story.append(Spacer(1, 8))
        else:
            story.append(Paragraph(f"{quiz_title} — Practice Paper", styles["title"]))
            story.append(Spacer(1, 10))
            
            for idx, q in enumerate(quiz_data.get("questions", [])):
                q_text = q.get("question", "")
                opts = q.get("options", [])
                cite = q.get("citation", "")
                
                story.append(Paragraph(f"<b>Question {idx + 1}:</b> {q_text}", styles["h2"]))
                for opt in opts:
                    story.append(Paragraph(f"[  ] {opt}", styles["bullet"]))
                if cite:
                    story.append(Paragraph(f"<b>Citation Reference:</b> {cite}", styles["citation"]))
                story.append(Spacer(1, 8))
                
        doc.build(story)
        buffer.seek(0)
        return buffer

    @classmethod
    def export_flashcards(cls, db: Session, user_id: str, content_json: Optional[Dict[str, Any]] = None) -> io.BytesIO:
        if not content_json:
            raise HTTPException(status_code=400, detail="Flashcard contents are transient. Please provide cards list in content_json.")

        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=letter, rightMargin=54, leftMargin=54, topMargin=54, bottomMargin=54)
        
        styles = cls.get_pdf_styles()
        story = []
        
        story.append(Paragraph("STUDYSNAP AI", styles["subtitle"]))
        story.append(Paragraph("Printable Index Flashcards", styles["title"]))
        story.append(Spacer(1, 15))
        
        cards = content_json.get("cards", [])
        for idx, card in enumerate(cards):
            front = card.get("front", "")
            back = card.get("back", "")
            cite = card.get("citation", "")
            
            cell_content = [
                Paragraph(f"<b>CARD {idx + 1}</b>", styles["h2"]),
                Paragraph(f"<b>FRONT:</b> {front}", styles["body"]),
                Paragraph(f"<b>BACK:</b> {back}", styles["body"]),
            ]
            if cite:
                cell_content.append(Paragraph(f"<b>SOURCE:</b> {cite}", styles["citation"]))
                
            card_table = Table([[cell_content]], colWidths=[480])
            card_table.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#F7FAFC")),
                ('BOX', (0,0), (-1,-1), 1, colors.HexColor("#CBD5E0")),
                ('TOPPADDING', (0,0), (-1,-1), 12),
                ('BOTTOMPADDING', (0,0), (-1,-1), 12),
                ('LEFTPADDING', (0,0), (-1,-1), 15),
                ('RIGHTPADDING', (0,0), (-1,-1), 15),
            ]))
            
            story.append(card_table)
            story.append(Spacer(1, 15))
            
        doc.build(story)
        buffer.seek(0)
        return buffer

    @classmethod
    def export_quiz_result(cls, db: Session, resource_id: str, user_id: str) -> io.BytesIO:
        attempt = db.query(QuizAttempt).filter(QuizAttempt.id == resource_id).first()
        if not attempt:
            raise HTTPException(status_code=404, detail="Quiz attempt not found.")
        NotebookService.get_notebook_by_id(db, notebook_id=attempt.notebook_id, user_id=user_id)
        
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=letter, rightMargin=54, leftMargin=54, topMargin=54, bottomMargin=54)
        
        styles = cls.get_pdf_styles()
        story = []
        
        story.append(Paragraph("STUDYSNAP AI", styles["subtitle"]))
        story.append(Paragraph("Quiz Performance Report", styles["title"]))
        story.append(Spacer(1, 10))
        
        date_str = attempt.created_at.strftime("%Y-%m-%d %H:%M:%S UTC")
        story.append(Paragraph(f"<b>Date/Time:</b> {date_str}", styles["body"]))
        story.append(Paragraph(f"<b>Quiz Mode:</b> {attempt.quiz_mode or 'Adaptive'}", styles["body"]))
        story.append(Paragraph(f"<b>Difficulty:</b> {attempt.difficulty or 'Medium'}", styles["body"]))
        story.append(Spacer(1, 8))
        
        score_text = f"<b>Score:</b> {attempt.score} / {attempt.total_questions} (Accuracy: {attempt.percentage:.1f}%)"
        story.append(Paragraph(score_text, styles["h2"]))
        story.append(Spacer(1, 15))
        
        story.append(Paragraph("Topic Performance Breakdown", styles["h1"]))
        topic_counts = {}
        topic_corrects = {}
        for ans in attempt.answers:
            t_name = ans.topic_name or "General"
            topic_counts[t_name] = topic_counts.get(t_name, 0) + 1
            if ans.is_correct:
                topic_corrects[t_name] = topic_corrects.get(t_name, 0) + 1
                
        table_data = [[Paragraph("<b>Topic Name</b>", styles["body"]), Paragraph("<b>Accuracy</b>", styles["body"])]]
        for t_name, count in topic_counts.items():
            correct = topic_corrects.get(t_name, 0)
            acc = (correct / count) * 100
            table_data.append([
                Paragraph(t_name, styles["body"]),
                Paragraph(f"{correct}/{count} ({acc:.1f}%)", styles["body"])
            ])
            
        t_table = Table(table_data, colWidths=[240, 240])
        t_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#EDF2F7")),
            ('BOTTOMPADDING', (0,0), (-1,-1), 8),
            ('TOPPADDING', (0,0), (-1,-1), 8),
            ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#E2E8F0")),
        ]))
        story.append(t_table)
        story.append(Spacer(1, 15))
        
        weak_topics = [t_name for t_name, count in topic_counts.items() if (topic_corrects.get(t_name, 0) / count) < 0.6]
        if weak_topics:
            story.append(Paragraph("Recommended Focus Areas for Revision", styles["h1"]))
            for wt in weak_topics:
                story.append(Paragraph(f"• <b>{wt}</b> (Needs Practice Loop revision)", styles["bullet"]))
        else:
            story.append(Paragraph("Recommended Focus Areas for Revision", styles["h1"]))
            story.append(Paragraph("Outstanding job! No weak topics detected. Maintain your consistency.", styles["body"]))
            
        story.append(Spacer(1, 20))
        story.append(Paragraph("<i>Disclaimer: This feedback report is designed for study reinforcement. Frequencies and scores do not provide predictive exam success guarantees.</i>", styles["citation"]))
        
        doc.build(story)
        buffer.seek(0)
        return buffer

    @classmethod
    def export_pyq_analysis(cls, db: Session, resource_id: str, user_id: str) -> io.BytesIO:
        analysis = PYQService.analyze_pyq(db, pyq_id=resource_id, user_id=user_id)
        
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=letter, rightMargin=54, leftMargin=54, topMargin=54, bottomMargin=54)
        
        styles = cls.get_pdf_styles()
        story = []
        
        story.append(Paragraph("STUDYSNAP AI", styles["subtitle"]))
        story.append(Paragraph("Previous Year Question Paper Analysis", styles["title"]))
        story.append(Spacer(1, 10))
        
        story.append(Paragraph(f"<b>Subject:</b> {analysis.get('subject', 'N/A')}", styles["body"]))
        story.append(Paragraph(f"<b>Year:</b> {analysis.get('year', 'N/A')}", styles["body"]))
        story.append(Paragraph(f"<b>Total Questions Extracted:</b> {analysis.get('questions_count', 0)}", styles["body"]))
        story.append(Spacer(1, 10))
        
        topics = analysis.get("topics", [])
        if topics:
            story.append(Paragraph("Topic Frequency Distribution", styles["h1"]))
            table_data = [[Paragraph("<b>Topic Concept</b>", styles["body"]), Paragraph("<b>Exam Occurrences</b>", styles["body"])]]
            for t in topics:
                table_data.append([
                    Paragraph(t.get("topic_name", ""), styles["body"]),
                    Paragraph(str(t.get("frequency", 0)), styles["body"])
                ])
                
            t_table = Table(table_data, colWidths=[300, 180])
            t_table.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#EDF2F7")),
                ('BOTTOMPADDING', (0,0), (-1,-1), 8),
                ('TOPPADDING', (0,0), (-1,-1), 8),
                ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#E2E8F0")),
            ]))
            story.append(t_table)
            story.append(Spacer(1, 15))
            
        similar = analysis.get("similar_questions", [])
        if similar:
            story.append(Paragraph("Repeated & Similar Question Groups", styles["h1"]))
            for item in similar:
                q_text = item.get("question_text", "")
                match_text = item.get("matched_text", "")
                score = item.get("similarity_score", 0.0)
                story.append(Paragraph(f"• <b>Original:</b> {q_text}<br/><b>Matches:</b> {match_text} (Similarity: {score * 100:.1f}%)", styles["bullet"]))
                story.append(Spacer(1, 5))
                
        story.append(Spacer(1, 20))
        story.append(Paragraph("<i>Note: This priority ranking is based on past exam paper frequencies. StudySnap analysis provides learning prioritization tips; future exam appearances are not guaranteed.</i>", styles["citation"]))
        
        doc.build(story)
        buffer.seek(0)
        return buffer

    @classmethod
    def export_diagram(cls, db: Session, user_id: str, content_json: Optional[Dict[str, Any]] = None) -> io.BytesIO:
        if not content_json:
            raise HTTPException(status_code=400, detail="Diagram content is transient. Please provide diagram schema in content_json.")
            
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=letter, rightMargin=54, leftMargin=54, topMargin=54, bottomMargin=54)
        
        styles = cls.get_pdf_styles()
        story = []
        
        story.append(Paragraph("STUDYSNAP AI", styles["subtitle"]))
        story.append(Paragraph(content_json.get("title", "Study Diagram"), styles["title"]))
        story.append(Spacer(1, 10))
        
        dtype = content_json.get("diagram_type", "CONCEPT_MAP")
        story.append(Paragraph(f"<b>Diagram Type:</b> {dtype}", styles["body"]))
        story.append(Spacer(1, 15))
        
        nodes = content_json.get("nodes", [])
        if nodes:
            story.append(Paragraph("Nodes & Definitions", styles["h1"]))
            table_data = [[
                Paragraph("<b>ID</b>", styles["body"]),
                Paragraph("<b>Label</b>", styles["body"]),
                Paragraph("<b>Type</b>", styles["body"]),
                Paragraph("<b>Description</b>", styles["body"])
            ]]
            for n in nodes:
                table_data.append([
                    Paragraph(n.get("id", ""), styles["body"]),
                    Paragraph(n.get("label", ""), styles["body"]),
                    Paragraph(n.get("type", ""), styles["body"]),
                    Paragraph(n.get("description", "") or "", styles["body"])
                ])
                
            n_table = Table(table_data, colWidths=[60, 120, 80, 220])
            n_table.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#EDF2F7")),
                ('BOTTOMPADDING', (0,0), (-1,-1), 8),
                ('TOPPADDING', (0,0), (-1,-1), 8),
                ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#E2E8F0")),
                ('VALIGN', (0,0), (-1,-1), 'TOP'),
            ]))
            story.append(n_table)
            story.append(Spacer(1, 15))
            
        edges = content_json.get("edges", [])
        if edges:
            node_map = {n.get("id"): n.get("label") for n in nodes}
            story.append(Paragraph("Directed Edge Connections", styles["h1"]))
            for edge in edges:
                src_lbl = node_map.get(edge.get("source"), edge.get("source"))
                tgt_lbl = node_map.get(edge.get("target"), edge.get("target"))
                lbl = edge.get("label")
                lbl_str = f" ──({lbl})──➔ " if lbl else " ➔ "
                story.append(Paragraph(f"• <b>{src_lbl}</b>{lbl_str}<b>{tgt_lbl}</b>", styles["bullet"]))
                
        doc.build(story)
        buffer.seek(0)
        return buffer

    @staticmethod
    def sanitize_filename(title: str, extension: str) -> str:
        clean = re.sub(r'[\\/*?:"<>|]', "", title)
        clean = re.sub(r'\.\.+', "", clean) # path traversal guard
        clean = clean.replace(" ", "_")
        clean = clean[:50]
        return f"StudySnap_{clean}.{extension}"
