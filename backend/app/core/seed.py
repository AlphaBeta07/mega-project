from sqlalchemy.orm import Session
from app.models.user import User
from app.models.notebook import Notebook
from app.models.source import Source
from app.models.chat import ChatSession, ChatMessage
from datetime import datetime

def seed_db(db: Session):
    """
    Seed mock data for dev-user-1234 to verify database persistence.
    """
    # 1. Seed dev user
    dev_user = db.query(User).filter(User.id == "dev-user-1234").first()
    if not dev_user:
        dev_user = User(
            id="dev-user-1234",
            email="dev-student@college.edu",
            name="Dev Student",
            hashed_password="mocked_password_hash"
        )
        db.add(dev_user)
        db.commit()
        db.refresh(dev_user)
        print("Seeded Dev User: dev-user-1234")

    # 2. Seed default notebooks if empty
    user_notebooks_count = db.query(Notebook).filter(Notebook.user_id == dev_user.id).count()
    if user_notebooks_count == 0:
        nb1 = Notebook(
            id="notebook-1",
            user_id=dev_user.id,
            title="Cloud Computing",
            description="Lecture notes, textbook chapters and exam papers for Cloud Systems."
        )
        nb2 = Notebook(
            id="notebook-2",
            user_id=dev_user.id,
            title="Advanced Algorithms",
            description="Notebook for tracking Dynamic Programming, Graph Optimization, and Complexity Analysis."
        )
        nb3 = Notebook(
            id="notebook-3",
            user_id=dev_user.id,
            title="Software Engineering",
            description="Design patterns, clean architectures, testing workflows, and modular deployment."
        )
        db.add_all([nb1, nb2, nb3])
        db.commit()
        print("Seeded Notebooks: notebook-1, notebook-2, notebook-3")

        # 3. Seed default sources under Notebook-1
        src1 = Source(
            id="src-1",
            notebook_id="notebook-1",
            name="Cloud_Computing_Concepts.pdf",
            source_type="PDF",
            status="READY",
            file_path="/uploads/Cloud_Computing_Concepts.pdf",
            metadata_json={"pages": 24, "size_bytes": 1048576}
        )
        src2 = Source(
            id="src-2",
            notebook_id="notebook-1",
            name="Lecture_01_Intro_Virtualization.mp3",
            source_type="AUDIO",
            status="PROCESSING",
            file_path="/uploads/Lecture_01_Intro_Virtualization.mp3",
            metadata_json={"duration_seconds": 2450}
        )
        src3 = Source(
            id="src-3",
            notebook_id="notebook-1",
            name="PYQ_Syllabus_2025.pdf",
            source_type="PYQ",
            status="READY",
            file_path="/uploads/PYQ_Syllabus_2025.pdf",
            metadata_json={"year": 2025, "subject": "Cloud Computing"}
        )
        src4 = Source(
            id="src-4",
            notebook_id="notebook-1",
            name="virtualization_summarized_notes.md",
            source_type="NOTE",
            status="READY",
            file_path="/uploads/virtualization_summarized_notes.md",
            metadata_json={"word_count": 850}
        )
        db.add_all([src1, src2, src3, src4])
        
        # 4. Seed default chat session
        sess1 = ChatSession(
            id="session-1",
            notebook_id="notebook-1",
            title="Virtualization Doubts"
        )
        db.add(sess1)
        db.commit()

        # Seed messages
        msg1 = ChatMessage(
            id="msg-1",
            session_id="session-1",
            role="user",
            content="Explain virtualization in simple terms."
        )
        msg2 = ChatMessage(
            id="msg-2",
            session_id="session-1",
            role="assistant",
            content="Virtualization is a technology that allows you to create multiple simulated environments (Virtual Machines) from a single physical hardware system. Think of it like dividing a large house into multiple independent apartments—each tenant has their own keys, kitchen, and bathroom, but they all share the same building structure and foundation.",
            citations=[
                {
                    "source_id": "src-1",
                    "name": "Cloud_Computing_Concepts.pdf",
                    "page": 12,
                    "text": "Virtualization relies on software called a hypervisor to partition physical resources..."
                }
            ]
        )
        db.add_all([msg1, msg2])
        db.commit()
        print("Seeded default sources and sessions under notebook-1")
