# Initialize database models namespace for SQLAlchemy mapping
# Models will be imported here to enable central metadata tracking.

from app.core.database import Base
from .user import User
from .notebook import Notebook
from .source import Source
from .chat import ChatSession, ChatMessage
from .chunk import Chunk
from .lecture import Lecture, Transcript
from .note import Note
from .pyq import PYQ, Question, Topic, QuestionSimilarity
from .learning import QuizAttempt, QuizAttemptAnswer
