import pytest
import os
from unittest.mock import MagicMock, patch
from fastapi import HTTPException
from pydantic import ValidationError
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.database import Base
from app.models.user import User
from app.models.notebook import Notebook
from app.models.chunk import Chunk
from app.models.source import Source
from app.schemas.diagram import DiagramNode, DiagramEdge, DiagramSchema
from app.services.diagram import DiagramGenerationService

DATABASE_URL = "sqlite:///./test_diagrams.db"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

@pytest.fixture(scope="function")
def db_session():
    Base.metadata.create_all(bind=engine)
    db = TestingSessionLocal()
    try:
        # Seed users
        u1 = User(id="user-ada", email="ada@diagrams.edu", hashed_password="pw1")
        u2 = User(id="user-bob", email="bob@diagrams.edu", hashed_password="pw2")
        db.add_all([u1, u2])
        db.commit()

        # Seed notebooks
        n1 = Notebook(id="nb-ada", user_id="user-ada", title="Ada Notebook")
        n2 = Notebook(id="nb-bob", user_id="user-bob", title="Bob Notebook")
        db.add_all([n1, n2])
        db.commit()

        # Seed source and chunks for Ada
        s1 = Source(id="src-ada", notebook_id="nb-ada", name="Ada Source", file_path="ada.pdf", status="READY", source_type="PDF")
        db.add(s1)
        db.commit()

        c1 = Chunk(id="chunk-1", source_id="src-ada", text="Virtualization splits physical hardware into virtual resources. Types include Type 1 bare metal and Type 2 hosted.", chunk_index=0)
        c2 = Chunk(id="chunk-2", source_id="src-ada", text="Cloud Security uses encryption and access control to protect cloud storage from intruders.", chunk_index=1)
        db.add_all([c1, c2])
        db.commit()

        yield db
    finally:
        db.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()
        if os.path.exists("./test_diagrams.db"):
            os.remove("./test_diagrams.db")

# 1. Test Node type validation rules
def test_diagram_node_type_validation():
    # Valid types
    n1 = DiagramNode(id="n1", label="Virtualization", type="concept", description="General idea")
    assert n1.type == "concept"

    n2 = DiagramNode(id="n2", label="Verify User", type="PROCESS", description="Process step")
    assert n2.type == "process"

    # Invalid type
    with pytest.raises(ValidationError):
        DiagramNode(id="n3", label="Wrong", type="unknown_type")

# 2. Test Edge and Schema validation integrity
def test_diagram_schema_integrity_checks():
    # Valid schema
    nodes = [
        DiagramNode(id="n1", label="Ada", type="concept"),
        DiagramNode(id="n2", label="Bob", type="concept")
    ]
    edges = [
        DiagramEdge(source="n1", target="n2", label="calls")
    ]
    schema = DiagramSchema(title="Communication", diagram_type="CONCEPT_MAP", nodes=nodes, edges=edges)
    assert schema.title == "Communication"

    # Duplicate Node IDs
    dup_nodes = [
        DiagramNode(id="n1", label="Ada", type="concept"),
        DiagramNode(id="n1", label="Ada Dup", type="concept")
    ]
    with pytest.raises(ValidationError) as exc_info:
        DiagramSchema(title="Dup", diagram_type="CONCEPT_MAP", nodes=dup_nodes, edges=[])
    assert "Duplicate node IDs" in str(exc_info.value)

    # Edge referencing undefined node ID
    bad_edges = [
        DiagramEdge(source="n1", target="n_undefined")
    ]
    with pytest.raises(ValidationError) as exc_info:
        DiagramSchema(title="Bad Edge", diagram_type="CONCEPT_MAP", nodes=nodes, edges=bad_edges)
    assert "references undefined target node" in str(exc_info.value)

# 3. Test maximum limit rules
def test_diagram_size_limits():
    nodes = [DiagramNode(id=f"n{i}", label=f"N{i}", type="concept") for i in range(45)]
    edges = [DiagramEdge(source="n0", target=f"n{i}") for i in range(1, 45)]

    # Exceeds max 40 nodes limit
    with pytest.raises(ValidationError) as exc_info:
        DiagramSchema(title="Huge nodes", diagram_type="CONCEPT_MAP", nodes=nodes, edges=[])
    assert "exceeds maximum limit of 40 nodes" in str(exc_info.value)

    # Exceeds max 60 edges limit
    valid_nodes = [DiagramNode(id=f"n{i}", label=f"N{i}", type="concept") for i in range(20)]
    excessive_edges = [DiagramEdge(source=f"n{i%10}", target=f"n{i%10 + 1}") for i in range(65)]
    with pytest.raises(ValidationError) as exc_info:
        DiagramSchema(title="Huge edges", diagram_type="CONCEPT_MAP", nodes=valid_nodes, edges=excessive_edges)
    assert "exceeds maximum limit of 60 edges" in str(exc_info.value)

# 4. Test RAG grounding exception fallback
def test_grounding_verification_exception(db_session):
    # Bob trying to generate diagram with Bob's empty notebook
    with pytest.raises(HTTPException) as exc_info:
        DiagramGenerationService.get_grounded_chunks(db_session, "nb-bob", None, "Virtualization")
    assert exc_info.value.status_code == 400
    assert "I couldn't find enough information" in exc_info.value.detail

# 5. Test Notebook security boundaries
def test_security_ownership_boundaries(db_session):
    # Bob trying to run Ada's notebook throws 404
    import asyncio
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(DiagramGenerationService.generate_diagram(
            db_session, "nb-ada", None, "CONCEPT_MAP", "Virtualization", "user-bob"
        ))
    assert exc_info.value.status_code == 404

# 6. Test parsing and controlled repair retries
def test_controlled_repair_retry_success(db_session):
    # Setup LLM mock returns invalid first output, valid second output
    invalid_json = "This is NOT json block"
    valid_json = (
        "{\n"
        "  \"title\": \"Virtualization Map\",\n"
        "  \"diagram_type\": \"CONCEPT_MAP\",\n"
        "  \"nodes\": [\n"
        "    { \"id\": \"v1\", \"label\": \"Type 1\", \"type\": \"concept\", \"description\": \"Bare metal\" }\n"
        "  ],\n"
        "  \"edges\": []\n"
        "}"
    )

    mock_llm = MagicMock()
    # Mocking generator side effects
    async def mock_generate(prompt, sys_instruction):
        if "previous JSON output failed" in prompt:
            return valid_json
        return invalid_json

    mock_llm.generate_response.side_effect = mock_generate

    with patch("app.services.diagram.LLMProviderFactory.get_provider", return_value=mock_llm):
        import asyncio
        diagram = asyncio.run(DiagramGenerationService.generate_diagram(
            db_session, "nb-ada", None, "CONCEPT_MAP", "Virtualization", "user-ada"
        ))
        assert diagram["title"] == "Virtualization Map"
        assert len(diagram["nodes"]) == 1
        assert len(diagram["citations"]) == 1
