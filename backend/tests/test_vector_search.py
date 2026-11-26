import os
import pytest
from unittest.mock import MagicMock, patch
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.config import settings
from app.core.database import Base
from app.models.user import User
from app.models.notebook import Notebook
from app.models.source import Source
from app.models.chunk import Chunk

from app.services.embedding import EmbeddingProviderFactory, MockEmbeddingProvider, GeminiEmbeddingProvider
from app.repositories.chunk import chunk_repo

DATABASE_URL = "sqlite:///./test_vector_studysnap.db"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

@pytest.fixture(scope="module")
def db_session():
    Base.metadata.create_all(bind=engine)
    db = TestingSessionLocal()
    try:
        # Seed users and notebooks to verify query isolation rules
        u1 = User(id="user-bob", email="bob@student.edu", hashed_password="p1")
        u2 = User(id="user-alice", email="alice@student.edu", hashed_password="p2")
        
        nb1 = Notebook(id="nb-bob-comp", user_id="user-bob", title="Bob Comp Sci")
        nb2 = Notebook(id="nb-alice-bio", user_id="user-alice", title="Alice Bio")
        
        db.add_all([u1, u2, nb1, nb2])
        db.commit()
        yield db
    finally:
        db.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()
        if os.path.exists("./test_vector_studysnap.db"):
            os.remove("./test_vector_studysnap.db")

# 1. Test Embedding Providers and Factory
def test_embedding_providers():
    # If key is missing, factory should fallback to Mock
    with patch.object(settings, "EMBEDDING_API_KEY", None):
        prov = EmbeddingProviderFactory.get_provider()
        assert isinstance(prov, MockEmbeddingProvider)
        
    # If key is present, factory should select Gemini
    with patch.object(settings, "EMBEDDING_API_KEY", "dummy-api-key"):
        prov = EmbeddingProviderFactory.get_provider()
        assert isinstance(prov, GeminiEmbeddingProvider)

def test_mock_embedding_dimensions():
    prov = MockEmbeddingProvider(dimension=256)
    vec1 = prov.get_embedding("hello study")
    assert len(vec1) == 256
    
    # Assert deterministic output (same text generates identical mock vector)
    vec2 = prov.get_embedding("hello study")
    assert vec1 == vec2

def test_batch_embeddings():
    prov = MockEmbeddingProvider(dimension=128)
    texts = ["apple", "banana", "cherry"]
    vectors = prov.get_embeddings(texts)
    
    assert len(vectors) == 3
    assert len(vectors[0]) == 128
    assert vectors[0] != vectors[1]

# 2. Test Chunks Embedding Storage
def test_chunk_vector_storage(db_session):
    src = Source(
        id="src-bob-doc",
        notebook_id="nb-bob-comp",
        name="Operating_Systems.pdf",
        source_type="PDF",
        status="READY"
    )
    db_session.add(src)
    db_session.commit()

    chunk = Chunk(
        id="chunk-bob-1",
        source_id="src-bob-doc",
        text="A kernel manages process allocations.",
        chunk_index=0,
        embedding=[0.1, -0.2, 0.9, 0.4] # 4-dim test vector
    )
    db_session.add(chunk)
    db_session.commit()
    
    retrieved = db_session.query(Chunk).filter(Chunk.id == "chunk-bob-1").first()
    assert retrieved is not None
    # Verify vector serialization and mapping
    assert len(retrieved.embedding) == 4
    assert retrieved.embedding[2] == 0.9

# 3. Test Similarity Cosine Search and Top-K Limits
def test_similarity_search_sqlite(db_session):
    # Register chunks with known vectors
    c1 = Chunk(
        id="c-math-1",
        source_id="src-bob-doc",
        text="Algorithms execute logical commands.",
        chunk_index=1,
        embedding=[1.0, 0.0, 0.0]
    )
    c2 = Chunk(
        id="c-math-2",
        source_id="src-bob-doc",
        text="Machine learning maps patterns.",
        chunk_index=2,
        embedding=[0.0, 1.0, 0.0]
    )
    db_session.add_all([c1, c2])
    db_session.commit()

    # Query vector matching [1.0, 0.0, 0.0] exactly (cosine similarity = 1.0)
    query_vec = [1.0, 0.0, 0.0]
    matches = chunk_repo.search_similarity(db_session, notebook_id="nb-bob-comp", query_vector=query_vec, top_k=5)
    
    assert len(matches) >= 2
    # Verify descending sort order (closest match first)
    first_match, score = matches[0]
    assert first_match.id == "c-math-1"
    assert pytest.approx(score, 0.01) == 1.0

# 4. Test Notebook Security Isolation (Cross-User search block)
def test_notebook_security_isolation(db_session):
    # Bob owns "nb-bob-comp" containing "src-bob-doc"
    # Alice owns "nb-alice-bio" containing "src-alice-doc"
    src_alice = Source(
        id="src-alice-doc",
        notebook_id="nb-alice-bio",
        name="Genetics.pdf",
        source_type="PDF",
        status="READY"
    )
    db_session.add(src_alice)
    db_session.commit()

    chunk_alice = Chunk(
        id="chunk-alice-1",
        source_id="src-alice-doc",
        text="DNA carries inherited instructions.",
        chunk_index=0,
        embedding=[1.0, 0.0, 0.0]
    )
    db_session.add(chunk_alice)
    db_session.commit()

    # Bob searches his notebook "nb-bob-comp" with vector [1.0, 0.0, 0.0]
    bob_matches = chunk_repo.search_similarity(db_session, notebook_id="nb-bob-comp", query_vector=[1.0, 0.0, 0.0], top_k=5)
    
    # Assert Bob's query NEVER returns Alice's Genetics chunk, even though the query vector matches it perfectly!
    match_ids = [c[0].id for c in bob_matches]
    assert "chunk-alice-1" not in match_ids
