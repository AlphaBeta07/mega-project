from sqlalchemy.orm import Session
from sqlalchemy import func
from fastapi import HTTPException, status
from typing import List, Dict, Any, Optional
from datetime import datetime

from app.models.learning import QuizAttempt, QuizAttemptAnswer
from app.models.pyq import PYQ, Question, Topic
from app.models.source import Source
from app.models.chunk import Chunk
from app.services.notebook import NotebookService
from app.schemas.learning import QuizAttemptCreate

class PersonalizationService:
    """
    Analytics service generating personalized learning dashboards, topic accuracy rankings,
    confidence metrics, and exam recommendations based on student quiz histories.
    """
    
    # Configurable performance thresholds
    ACCURACY_THRESHOLD_WEAK = 50.0
    ACCURACY_THRESHOLD_STRONG = 75.0

    @classmethod
    def record_quiz_attempt(
        cls,
        db: Session,
        attempt_data: QuizAttemptCreate,
        user_id: str
    ) -> QuizAttempt:
        """
        Persists a student quiz run and validates notebook permissions boundary.
        """
        # Verify notebook access
        NotebookService.get_notebook_by_id(db, notebook_id=attempt_data.notebook_id, user_id=user_id)

        # Calculate score percentage
        pct = (attempt_data.score / attempt_data.total_questions) * 100.0 if attempt_data.total_questions > 0 else 0.0

        attempt = QuizAttempt(
            user_id=user_id,
            notebook_id=attempt_data.notebook_id,
            score=attempt_data.score,
            total_questions=attempt_data.total_questions,
            percentage=pct,
            quiz_mode=attempt_data.quiz_mode,
            adaptive_topic=attempt_data.adaptive_topic,
            difficulty=attempt_data.difficulty
        )
        db.add(attempt)
        db.commit()
        db.refresh(attempt)

        for ans in attempt_data.answers:
            ans_db = QuizAttemptAnswer(
                attempt_id=attempt.id,
                question_text=ans.question_text,
                selected_answer=ans.selected_answer,
                correct_answer=ans.correct_answer,
                is_correct=ans.is_correct,
                topic_name=ans.topic_name.strip() if ans.topic_name else None
            )
            db.add(ans_db)
        db.commit()
        db.refresh(attempt)
        return attempt

    @classmethod
    def get_learning_overview(
        cls,
        db: Session,
        notebook_id: str,
        user_id: str
    ) -> Dict[str, Any]:
        """
        Aggregates notebook overall statistics.
        """
        NotebookService.get_notebook_by_id(db, notebook_id=notebook_id, user_id=user_id)

        attempts = (
            db.query(QuizAttempt)
            .filter(QuizAttempt.notebook_id == notebook_id, QuizAttempt.user_id == user_id)
            .all()
        )

        if not attempts:
            return {
                "quizzes_attempted": 0,
                "questions_attempted": 0,
                "overall_accuracy": 0.0,
                "topics_assessed": 0
            }

        total_questions = sum(a.total_questions for a in attempts)
        total_correct = sum(a.score for a in attempts)
        overall_accuracy = (total_correct / total_questions) * 100.0 if total_questions > 0 else 0.0

        # Assess distinct topics count
        attempt_ids = [a.id for a in attempts]
        topics_count = (
            db.query(QuizAttemptAnswer.topic_name)
            .filter(QuizAttemptAnswer.attempt_id.in_(attempt_ids))
            .filter(QuizAttemptAnswer.topic_name.isnot(None))
            .filter(QuizAttemptAnswer.topic_name != "")
            .distinct()
            .count()
        )

        return {
            "quizzes_attempted": len(attempts),
            "questions_attempted": total_questions,
            "overall_accuracy": round(overall_accuracy, 1),
            "topics_assessed": topics_count
        }

    @classmethod
    def get_topic_performance(
        cls,
        db: Session,
        notebook_id: str,
        user_id: str
    ) -> List[Dict[str, Any]]:
        """
        Calculates topic-level breakdown categorizations and low-attempt confidence levels.
        """
        NotebookService.get_notebook_by_id(db, notebook_id=notebook_id, user_id=user_id)

        # Retrieve all user answers in this notebook
        answers = (
            db.query(QuizAttemptAnswer)
            .join(QuizAttempt)
            .filter(QuizAttempt.notebook_id == notebook_id, QuizAttempt.user_id == user_id)
            .filter(QuizAttemptAnswer.topic_name.isnot(None))
            .filter(QuizAttemptAnswer.topic_name != "")
            .all()
        )

        if not answers:
            return []

        # Group by topic
        groups: Dict[str, List[QuizAttemptAnswer]] = {}
        for ans in answers:
            name_normalized = ans.topic_name.strip()
            groups.setdefault(name_normalized, []).append(ans)

        results = []
        for t_name, ans_list in groups.items():
            total = len(ans_list)
            correct = sum(1 for a in ans_list if a.is_correct)
            accuracy = (correct / total) * 100.0

            # 1. Classify topic performance status
            if accuracy < cls.ACCURACY_THRESHOLD_WEAK:
                classification = "WEAK"
            elif accuracy <= cls.ACCURACY_THRESHOLD_STRONG:
                classification = "MODERATE"
            else:
                classification = "STRONG"

            # 2. Determine statistical estimation confidence
            if total < 3:
                confidence = "LOW"
            elif total <= 5:
                confidence = "MEDIUM"
            else:
                confidence = "HIGH"

            # 3. Retrieve PYQ importance metrics
            pyq_frequency = (
                db.query(Question)
                .join(PYQ)
                .filter(PYQ.notebook_id == notebook_id)
                .join(Question.topics)
                .filter(Topic.name.ilike(t_name))
                .count()
            )

            results.append({
                "topic_name": t_name,
                "attempts": total,
                "correct": correct,
                "accuracy": round(accuracy, 1),
                "classification": classification,
                "confidence": confidence,
                "pyq_frequency": pyq_frequency
            })
        return results

    @classmethod
    def get_recommendations(
        cls,
        db: Session,
        notebook_id: str,
        user_id: str
    ) -> List[Dict[str, Any]]:
        """
        Combines accuracy performance with PYQ importance to generate ranked study actions.
        """
        performances = cls.get_topic_performance(db, notebook_id, user_id)
        if not performances:
            return []

        recs = []
        for p in performances:
            t_name = p["topic_name"]
            accuracy = p["accuracy"]
            pyq_freq = p["pyq_frequency"]
            classification = p["classification"]

            if pyq_freq > 0 and classification == "WEAK":
                recs.append({
                    "title": f"🔥 High Priority: {t_name}",
                    "category": "HIGH_PRIORITY_WEAK",
                    "description": f"Prioritize {t_name} because it appears frequently in previous papers ({pyq_freq} questions) and your current accuracy is low ({accuracy}%).",
                    "actions": [
                        f"Revise {t_name} notes and summaries",
                        f"Practice a 10-question quiz focusing on {t_name}",
                        f"Review lecture transcript segments referencing {t_name}"
                    ],
                    "priority_weight": 1,
                    "accuracy": accuracy
                })
            elif pyq_freq > 0 and classification == "STRONG":
                recs.append({
                    "title": f"⭐ High Priority (Mastered): {t_name}",
                    "category": "HIGH_PRIORITY_STRONG",
                    "description": f"High-priority exam topic, and your current quiz performance is strong ({accuracy}%).",
                    "actions": [
                        f"Quickly review key revision points of {t_name} to retain mastery",
                        f"Take a hard difficulty quiz on {t_name} to test advanced cases"
                    ],
                    "priority_weight": 3,
                    "accuracy": accuracy
                })
            elif classification == "WEAK":
                recs.append({
                    "title": f"🔴 Weak Topic: {t_name}",
                    "category": "WEAK",
                    "description": f"Your current accuracy on {t_name} is low ({accuracy}%). We recommend revision.",
                    "actions": [
                        f"Review study guides or notes on {t_name}",
                        f"Generate 5 mock cards or flashcards for {t_name}"
                    ],
                    "priority_weight": 2,
                    "accuracy": accuracy
                })
            elif classification == "MODERATE":
                recs.append({
                    "title": f"🟠 Needs Improvement: {t_name}",
                    "category": "MODERATE",
                    "description": f"Your performance on {t_name} is currently moderate ({accuracy}%). Practicing more questions is recommended.",
                    "actions": [
                        f"Practice 5 more questions on {t_name}",
                        f"Flip through flashcards on {t_name}"
                    ],
                    "priority_weight": 4,
                    "accuracy": accuracy
                })
            elif classification == "STRONG":
                recs.append({
                    "title": f"🟢 Strong Topic: {t_name}",
                    "category": "STRONG",
                    "description": f"Your current performance on {t_name} is strong ({accuracy}%).",
                    "actions": [
                        f"Consider moving to other topics. Review {t_name} before exams."
                    ],
                    "priority_weight": 5,
                    "accuracy": accuracy
                })

        # Rank recommendations: Priority weight ascending, then accuracy ascending
        recs.sort(key=lambda r: (r["priority_weight"], r["accuracy"]))
        
        # Clean temporary sort weights
        for r in recs:
            r.pop("priority_weight", None)
            r.pop("accuracy", None)

        return recs

    @classmethod
    def get_topic_detail_performance(
        cls,
        db: Session,
        notebook_id: str,
        topic_name: str,
        user_id: str
    ) -> Dict[str, Any]:
        """
        Assembles specific detail analytics, past paper years, and related documents links.
        """
        NotebookService.get_notebook_by_id(db, notebook_id=notebook_id, user_id=user_id)

        answers = (
            db.query(QuizAttemptAnswer)
            .join(QuizAttempt)
            .filter(QuizAttempt.notebook_id == notebook_id, QuizAttempt.user_id == user_id)
            .filter(func.lower(QuizAttemptAnswer.topic_name) == topic_name.lower())
            .all()
        )

        total = len(answers)
        correct = sum(1 for a in answers if a.is_correct)
        incorrect = total - correct
        accuracy = (correct / total) * 100.0 if total > 0 else 0.0

        # Query PYQ Questions matching topic
        pyq_questions = (
            db.query(Question)
            .join(PYQ)
            .filter(PYQ.notebook_id == notebook_id)
            .join(Question.topics)
            .filter(Topic.name.ilike(topic_name))
            .all()
        )

        years = sorted(list(set(q.year for q in pyq_questions if q.year is not None)))
        related_q_texts = [q.question_text for q in pyq_questions]

        # Resolve related sources using text matches on chunks
        chunks = (
            db.query(Chunk)
            .join(Source)
            .filter(Source.notebook_id == notebook_id)
            .filter(Chunk.text.ilike(f"%{topic_name}%"))
            .limit(5)
            .all()
        )

        related_sources = []
        seen_source_ids = set()
        for c in chunks:
            if c.source and c.source.id not in seen_source_ids:
                seen_source_ids.add(c.source.id)
                related_sources.append({
                    "id": c.source.id,
                    "name": c.source.name,
                    "type": c.source.source_type
                })

        return {
            "topic_name": topic_name,
            "accuracy": round(accuracy, 1),
            "attempts": total,
            "correct": correct,
            "incorrect": incorrect,
            "pyq_frequency": len(pyq_questions),
            "years_asked": years,
            "related_questions": related_q_texts,
            "related_sources": related_sources
        }

    @classmethod
    def get_revision_priorities(
        cls,
        db: Session,
        notebook_id: str,
        user_id: str
    ) -> List[Dict[str, Any]]:
        """
        Calculates deterministic revision score for each topic to highlight gaps.
        Formula:
          score = (100 - accuracy) * 1.5 + (3 - confidence_val) * 10 + pyq_frequency * 5 + recent_incorrect_count * 8
        """
        NotebookService.get_notebook_by_id(db, notebook_id=notebook_id, user_id=user_id)

        perf = cls.get_topic_performance(db, notebook_id, user_id)
        if not perf:
            return []

        priorities = []
        for p in perf:
            t_name = p["topic_name"]
            accuracy = p["accuracy"]
            pyq_freq = p["pyq_frequency"]
            classification = p["classification"]
            confidence = p["confidence"]

            conf_val = 0
            if confidence == "MEDIUM":
                conf_val = 1
            elif confidence == "HIGH":
                conf_val = 2

            last_answers = (
                db.query(QuizAttemptAnswer)
                .join(QuizAttempt)
                .filter(QuizAttempt.notebook_id == notebook_id, QuizAttempt.user_id == user_id)
                .filter(func.lower(QuizAttemptAnswer.topic_name) == t_name.lower())
                .order_by(QuizAttempt.created_at.desc())
                .limit(5)
                .all()
            )
            recent_incorrect = sum(1 for a in last_answers if not a.is_correct)

            rev_score = (100.0 - accuracy) * 1.5 + (3 - conf_val) * 10.0 + pyq_freq * 5.0 + recent_incorrect * 8.0

            priorities.append({
                "topic_name": t_name,
                "accuracy": accuracy,
                "classification": classification,
                "confidence": confidence,
                "pyq_frequency": pyq_freq,
                "revision_score": round(rev_score, 1),
                "recent_incorrect": recent_incorrect
            })

        priorities.sort(key=lambda x: x["revision_score"], reverse=True)
        return priorities
