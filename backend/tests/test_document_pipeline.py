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

from app.services.storage import LocalStorageProvider
from app.services.chunking import ChunkingService
from app.services.document import DocumentProcessorFactory, PDFProcessor, DOCXProcessor, PPTXProcessor

# Setup a test SQLite database session
DATABASE_URL = "sqlite:///./test_studysnap.db"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

@pytest.fixture(scope="module")
def db_session():
    Base.metadata.create_all(bind=engine)
    db = TestingSessionLocal()
    try:
        # Seed test user and notebook
        user = User(id="test-user", email="test@student.com", hashed_password="pw")
        nb = Notebook(id="test-notebook", user_id="test-user", title="Test Notebook")
        db.add_all([user, nb])
        db.commit()
        yield db
    finally:
        db.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()
        if os.path.exists("./test_studysnap.db"):
            os.remove("./test_studysnap.db")

# 1. Test Storage Provider
def test_local_storage_provider():
    provider = LocalStorageProvider(base_dir="test_storage")
    content = b"test document content bytes"
    saved_path = provider.save_file(content, "sample.pdf")
    
    assert os.path.exists(saved_path)
    assert saved_path.endswith(".pdf")
    
    # Clean up
    provider.delete_file(saved_path)
    if os.path.exists("test_storage"):
        os.rmdir("test_storage")

# 2. Test Chunking Service
def test_chunking_service():
    blocks = [
        {"page_number": 1, "text": "This is a short sentence.", "location_metadata": {"page": 1}},
        {"page_number": 2, "text": "A" * 1200, "location_metadata": {"page": 2}} # Longer than chunk size (800)
    ]
    
    chunks = ChunkingService.chunk_document(blocks, chunk_size=800, chunk_overlap=100)
    
    assert len(chunks) == 3 # Page 1 = 1 chunk, Page 2 = 2 chunks due to size
    assert chunks[0]["chunk_index"] == 0
    assert chunks[0]["page_number"] == 1
    assert chunks[1]["chunk_index"] == 1
    assert chunks[1]["page_number"] == 2
    assert chunks[2]["chunk_index"] == 2
    assert chunks[2]["page_number"] == 2
    assert len(chunks[1]["text"]) == 800

# 3. Test Document Processor Factory selection
def test_processor_factory():
    proc_pdf = DocumentProcessorFactory.get_processor("book.pdf")
    assert isinstance(proc_pdf, PDFProcessor)

    proc_docx = DocumentProcessorFactory.get_processor("doc.docx")
    assert isinstance(proc_docx, DOCXProcessor)

    proc_pptx = DocumentProcessorFactory.get_processor("slides.pptx")
    assert isinstance(proc_pptx, PPTXProcessor)

    with pytest.raises(ValueError):
        DocumentProcessorFactory.get_processor("image.png")

# 4. Test PDF Extraction logic (mocking PyMuPDF)
@patch("fitz.open")
def test_pdf_processor_extraction(mock_open):
    # Mock doc and page
    mock_doc = MagicMock()
    mock_page_1 = MagicMock()
    mock_page_1.get_text.return_value = "Page 1 extracted content"
    mock_page_2 = MagicMock()
    mock_page_2.get_text.return_value = "Page 2 extracted content"
    
    mock_doc.__len__.return_value = 2
    mock_doc.__getitem__.side_effect = [mock_page_1, mock_page_2]
    mock_open.return_value = mock_doc
    
    processor = PDFProcessor()
    results = processor.extract_text_with_metadata("dummy.pdf")
    
    assert len(results) == 2
    assert results[0]["page_number"] == 1
    assert results[0]["text"] == "Page 1 extracted content"
    assert results[1]["page_number"] == 2
    assert results[1]["text"] == "Page 2 extracted content"

# 5. Test Word Extraction logic (mocking docx)
@patch("docx.Document")
def test_docx_processor_extraction(mock_doc_class):
    mock_doc = MagicMock()
    mock_p1 = MagicMock()
    mock_p1.text = "Paragraph 1 content"
    mock_p2 = MagicMock()
    mock_p2.text = "  " # Empty space paragraph
    mock_p3 = MagicMock()
    mock_p3.text = "Paragraph 3 content"
    
    mock_doc.paragraphs = [mock_p1, mock_p2, mock_p3]
    mock_doc_class.return_value = mock_doc
    
    processor = DOCXProcessor()
    results = processor.extract_text_with_metadata("dummy.docx")
    
    assert len(results) == 2 # Empty paragraph ignored
    assert results[0]["page_number"] == 1
    assert results[0]["text"] == "Paragraph 1 content"
    assert results[0]["location_metadata"]["paragraph_index"] == 0
    assert results[1]["page_number"] == 3
    assert results[1]["text"] == "Paragraph 3 content"
    assert results[1]["location_metadata"]["paragraph_index"] == 2

# 6. Test PowerPoint Slide Extraction logic (mocking pptx)
@patch("app.services.document.Presentation")
def test_pptx_processor_extraction(mock_prs_class):
    mock_prs = MagicMock()
    mock_slide = MagicMock()
    mock_shape_1 = MagicMock()
    mock_shape_1.text = "Slide Header Title"
    mock_shape_2 = MagicMock()
    mock_shape_2.text = "Slide bullet item details."
    
    mock_slide.shapes = [mock_shape_1, mock_shape_2]
    mock_prs.slides = [mock_slide]
    mock_prs_class.return_value = mock_prs
    
    processor = PPTXProcessor()
    results = processor.extract_text_with_metadata("dummy.pptx")
    
    assert len(results) == 1
    assert results[0]["page_number"] == 1
    assert "Slide Header Title" in results[0]["text"]
    assert "Slide bullet item details." in results[0]["text"]
    assert results[0]["location_metadata"]["slide_index"] == 0

# 7. Test Chunk and Source relationships in Database
def test_chunk_db_relationships(db_session):
    # 1. Write Source record
    source = Source(
        id="test-src-uuid",
        notebook_id="test-notebook",
        name="test_textbook.pdf",
        source_type="PDF",
        status="READY"
    )
    db_session.add(source)
    db_session.commit()
    
    # 2. Write associated chunks
    chunk_1 = Chunk(
        id="chunk-1",
        source_id="test-src-uuid",
        text="Sample chunk content 1",
        chunk_index=0,
        page_number=1
    )
    chunk_2 = Chunk(
        id="chunk-2",
        source_id="test-src-uuid",
        text="Sample chunk content 2",
        chunk_index=1,
        page_number=2
    )
    db_session.add_all([chunk_1, chunk_2])
    db_session.commit()
    
    # 3. Retrieve and verify relationships
    retrieved_source = db_session.query(Source).filter(Source.id == "test-src-uuid").first()
    assert retrieved_source is not None
    assert len(retrieved_source.chunks) == 2
    assert retrieved_source.chunks[0].id == "chunk-1"
    assert retrieved_source.chunks[1].chunk_index == 1
    
    # 4. Test cascade deletes (removing source drops chunks)
    db_session.delete(retrieved_source)
    db_session.commit()
    
    remaining_chunks = db_session.query(Chunk).filter(Chunk.source_id == "test-src-uuid").all()
    assert len(remaining_chunks) == 0
